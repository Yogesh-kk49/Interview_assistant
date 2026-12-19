# Copyright (c) 2026 YK Product. All rights reserved.
"""WASAPI loopback audio capture for LocalCoach.

Captures system output audio in real-time on Windows 11 using PyAudioWPatch,
resamples to 16kHz mono float32, handles silent intervals via wall-clock zero-filling,
and gracefully manages device disconnects and profile switches.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np
import pyaudiowpatch as pyaudio

from .device_manager import DeviceInfo
from .resampler import AudioResampler

logger = logging.getLogger(__name__)


class AudioCaptureError(Exception):
    """Exception raised for errors during audio capture initialization or streaming."""


class AudioCapture:
    """Captures system output audio using Windows WASAPI loopback.

    Emits 16kHz mono float32 chunks to the supplied callback along with real-time timestamps.
    Automatically generates zero-filled silence packets when Windows WASAPI halts packet
    delivery during system silence (>200ms).
    """

    def __init__(
        self,
        device_index: int | None = None,
        callback: Callable[[np.ndarray, float], None] | None = None,
        sample_rate: int = 16000,
        error_callback: Callable[[Exception], None] | None = None,
    ) -> None:
        """Initialize AudioCapture.

        Args:
            device_index: WASAPI device index or None for default loopback device.
            callback: Function called with (audio_chunk: np.ndarray, timestamp: float).
                      audio_chunk is guaranteed to be 16kHz mono float32.
            sample_rate: Target output sample rate in Hz (default: 16000).
            error_callback: Optional callback for asynchronous capture or disconnect errors.
        """
        if sample_rate <= 0:
            raise ValueError(f"Invalid target sample rate: {sample_rate}")

        self.device_index = device_index
        self.callback = callback or (lambda chunk, ts: None)
        self.sample_rate = sample_rate
        self.error_callback = error_callback

        self._lock = threading.RLock()
        self._is_capturing = False
        self._is_paused = False

        self._p: pyaudio.PyAudio | None = None
        self._stream: pyaudio.Stream | None = None
        self._resampler: AudioResampler | None = None
        self._device_info: DeviceInfo | None = None

        # Silence generation state
        self._silence_thread: threading.Thread | None = None
        self._silence_stop_event = threading.Event()
        self._last_packet_time = 0.0
        self._packet_time_lock = threading.Lock()
        # 30ms silence frame count at target sample rate (e.g. 480 samples at 16kHz)
        self._silence_frame_count = max(1, int(self.sample_rate * 0.03))

    @property
    def is_capturing(self) -> bool:
        """Return True if capture is active and not paused."""
        with self._lock:
            return self._is_capturing and not self._is_paused

    @property
    def is_paused(self) -> bool:
        """Return True if capture has been paused."""
        with self._lock:
            return self._is_capturing and self._is_paused

    @property
    def device_info(self) -> DeviceInfo | None:
        """Return DeviceInfo of the active capture device, or None if not capturing."""
        with self._lock:
            return self._device_info

    def set_callback(self, callback: Callable[[np.ndarray, float], None]) -> None:
        """Update the audio chunk callback."""
        with self._lock:
            self.callback = callback

    def set_error_callback(self, error_callback: Callable[[Exception], None] | None) -> None:
        """Update the error handler callback."""
        with self._lock:
            self.error_callback = error_callback

    def start(self) -> None:
        """Start audio capture from the configured WASAPI loopback device.

        Raises:
            AudioCaptureError: If audio device initialization or stream opening fails.
        """
        with self._lock:
            if self._is_capturing:
                logger.warning("AudioCapture is already running.")
                return

            p = pyaudio.PyAudio()
            try:
                target_dev = self._resolve_target_device(p, self.device_index)
                native_rate = int(target_dev.get("defaultSampleRate", 48000))
                native_channels = int(target_dev.get("maxInputChannels", 0))
                if native_channels <= 0:
                    native_channels = int(target_dev.get("maxOutputChannels", 2)) or 2

                dev_index = int(target_dev["index"])
                dev_name = str(target_dev.get("name", f"Device #{dev_index}"))

                self._device_info = DeviceInfo(
                    index=dev_index,
                    name=dev_name,
                    sample_rate=native_rate,
                    channels=native_channels,
                    is_default=bool(target_dev.get("is_default", False)),
                    is_loopback=bool(target_dev.get("isLoopbackDevice", True)),
                    is_input=False,
                )

                # Initialize internal resampler for native_rate -> target sample_rate
                self._resampler = AudioResampler(
                    source_rate=native_rate,
                    channels=native_channels,
                    target_rate=self.sample_rate,
                )

                # 30ms native frames per buffer (e.g. 1440 samples at 48kHz)
                native_frames_per_buffer = max(1, int(native_rate * 0.03))
                self._silence_frame_count = max(1, int(self.sample_rate * 0.03))

                self._stream = p.open(
                    format=pyaudio.paFloat32,
                    channels=native_channels,
                    rate=native_rate,
                    input=True,
                    input_device_index=dev_index,
                    frames_per_buffer=native_frames_per_buffer,
                    stream_callback=self._audio_stream_callback,
                )

                self._p = p
                self._is_capturing = True
                self._is_paused = False

                with self._packet_time_lock:
                    self._last_packet_time = time.monotonic()

                # Start wall-clock silence watchdog only for loopback devices (WASAPI halts packet delivery during silence)
                self._silence_stop_event.clear()
                if self._device_info is None or self._device_info.is_loopback:
                    self._silence_thread = threading.Thread(
                        target=self._silence_watchdog_loop,
                        name="AudioSilenceWatchdog",
                        daemon=True,
                    )
                    self._silence_thread.start()

                self._stream.start_stream()
                logger.info(
                    "AudioCapture started on '%s' (index %d, %dHz, %dch) -> %dHz mono",
                    dev_name,
                    dev_index,
                    native_rate,
                    native_channels,
                    self.sample_rate,
                )

            except Exception as e:
                p.terminate()
                self._stream = None
                self._p = None
                self._is_capturing = False
                self._is_paused = False
                logger.error("Failed to start AudioCapture: %s", e, exc_info=True)
                raise AudioCaptureError(f"Could not start audio capture: {e}") from e

    def stop(self) -> None:
        """Stop audio capture and cleanly release all hardware/stream resources."""
        with self._lock:
            if not self._is_capturing:
                return

            self._is_capturing = False
            self._is_paused = False

            # Stop silence watchdog thread first
            self._silence_stop_event.set()
            if self._silence_thread and self._silence_thread.is_alive():
                self._silence_thread.join(timeout=1.0)
            self._silence_thread = None

            # Stop and close audio stream
            if self._stream is not None:
                try:
                    if self._stream.is_active():
                        self._stream.stop_stream()
                    self._stream.close()
                except Exception as e:
                    logger.debug("Exception closing audio stream: %s", e)
                finally:
                    self._stream = None

            # Terminate PyAudio instance
            if self._p is not None:
                try:
                    self._p.terminate()
                except Exception as e:
                    logger.debug("Exception terminating PyAudio: %s", e)
                finally:
                    self._p = None

            logger.info("AudioCapture stopped.")

    def pause(self) -> None:
        """Pause audio capture. Incoming chunks and silence generation are paused."""
        with self._lock:
            if self._is_capturing and not self._is_paused:
                self._is_paused = True
                logger.info("AudioCapture paused.")

    def resume(self) -> None:
        """Resume paused audio capture."""
        with self._lock:
            if self._is_capturing and self._is_paused:
                with self._packet_time_lock:
                    self._last_packet_time = time.monotonic()
                self._is_paused = False
                logger.info("AudioCapture resumed.")

    def _audio_stream_callback(
        self,
        in_data: bytes | None,
        frame_count: int,
        time_info: dict,
        status_flags: int,
    ) -> tuple[None, int]:
        """PyAudioWPatch stream callback called from PortAudio audio thread."""
        if not self._is_capturing or self._is_paused:
            return (None, pyaudio.paContinue)

        if not in_data:
            return (None, pyaudio.paContinue)

        # Update wall-clock timestamp of received packet
        now = time.monotonic()
        with self._packet_time_lock:
            self._last_packet_time = now

        try:
            if self._resampler is not None:
                chunk_16k = self._resampler.process_bytes(in_data, dtype=np.float32)
                if len(chunk_16k) > 0:
                    timestamp = time.monotonic()
                    self.callback(chunk_16k, timestamp)
        except Exception as e:
            logger.error("Exception in audio stream callback: %s", e, exc_info=True)
            self._handle_error(e)

        return (None, pyaudio.paContinue)

    def _silence_watchdog_loop(self) -> None:
        """Background watchdog generating zero-filled chunks when WASAPI halts on silence.

        Windows WASAPI loopback halts packet delivery during system silence. If no packets
        arrive for >200ms, this loop generates 30ms zero-filled chunks to keep VAD and
        speech-to-text models processing without starvation.
        """
        silence_chunk = np.zeros(self._silence_frame_count, dtype=np.float32)
        check_interval = 0.03  # 30 ms
        silence_threshold = 0.20  # 200 ms

        while not self._silence_stop_event.is_set():
            if self._silence_stop_event.wait(check_interval):
                break

            if not self._is_capturing or self._is_paused:
                continue

            # Verify stream status and device availability
            if self._stream is not None:
                try:
                    if not self._stream.is_active():
                        logger.warning("WASAPI loopback stream became inactive (device disconnected)")
                        self._handle_error(RuntimeError("Audio stream inactive (device disconnected)"))
                        break
                except Exception as e:
                    logger.warning("Error checking stream active status: %s", e)
                    self._handle_error(e)
                    break

            now = time.monotonic()
            with self._packet_time_lock:
                elapsed = now - self._last_packet_time

            if elapsed >= silence_threshold:
                try:
                    timestamp = time.monotonic()
                    self.callback(silence_chunk.copy(), timestamp)
                except Exception as e:
                    logger.error("Exception in silence emission callback: %s", e)

    def _handle_error(self, error: Exception) -> None:
        """Handle stream or device errors gracefully."""
        logger.warning("AudioCapture encountered error: %s", error)
        if self.error_callback:
            try:
                self.error_callback(error)
            except Exception as e:
                logger.error("Exception in error_callback: %s", e)

    @staticmethod
    def _resolve_target_device(p: pyaudio.PyAudio, device_index: int | None) -> dict:
        """Resolve the target WASAPI loopback device dictionary."""
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        except Exception as e:
            raise AudioCaptureError(f"WASAPI host API unavailable: {e}") from e

        wasapi_index = wasapi_info["index"]

        # If device_index is not provided, look for default WASAPI loopback
        if device_index is None:
            # 1. Built-in PyAudioWPatch default loopback lookup
            try:
                def_lb = p.get_default_wasapi_loopback()
                if def_lb is not None:
                    def_lb_copy = dict(def_lb)
                    def_lb_copy["is_default"] = True
                    return def_lb_copy
            except Exception as e:
                logger.debug("p.get_default_wasapi_loopback() failed: %s", e)

            # 2. Match default output device counterpart
            default_out_idx = wasapi_info.get("defaultOutputDevice")
            if default_out_idx is not None and default_out_idx >= 0:
                try:
                    default_out_dev = p.get_device_info_by_index(default_out_idx)
                    out_name = default_out_dev.get("name", "")
                    prefix = out_name[:20] if len(out_name) >= 20 else out_name
                    for i in range(p.get_device_count()):
                        dev = p.get_device_info_by_index(i)
                        if (
                            dev.get("hostApi") == wasapi_index
                            and dev.get("isLoopbackDevice", False)
                            and dev.get("name", "").startswith(prefix)
                        ):
                            dev_copy = dict(dev)
                            dev_copy["is_default"] = True
                            return dev_copy
                except Exception as e:
                    logger.debug("Failed matching default loopback counterpart: %s", e)

            # 3. First available loopback device
            for i in range(p.get_device_count()):
                dev = p.get_device_info_by_index(i)
                if dev.get("hostApi") == wasapi_index and dev.get("isLoopbackDevice", False):
                    dev_copy = dict(dev)
                    dev_copy["is_default"] = True
                    return dev_copy

            raise AudioCaptureError("No WASAPI loopback audio devices found on the system.")

        # Specific device index requested
        try:
            dev = p.get_device_info_by_index(device_index)
        except Exception as e:
            raise AudioCaptureError(f"Invalid device index {device_index}: {e}") from e

        if dev.get("isLoopbackDevice", False):
            return dict(dev)

        # If it has input channels, it can be used directly (e.g. microphone)
        if dev.get("maxInputChannels", 0) > 0:
            return dict(dev)

        # Output device without loopback flag: search for its loopback counterpart
        dev_name = dev.get("name", "")
        prefix = dev_name[:20] if len(dev_name) >= 20 else dev_name
        for i in range(p.get_device_count()):
            cand = p.get_device_info_by_index(i)
            if (
                cand.get("hostApi") == wasapi_index
                and cand.get("isLoopbackDevice", False)
                and cand.get("name", "").startswith(prefix)
            ):
                return dict(cand)

        raise AudioCaptureError(
            f"Device '{dev_name}' (index {device_index}) is not loopback-capable and has no input channels."
        )
