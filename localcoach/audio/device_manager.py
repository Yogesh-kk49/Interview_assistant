# Copyright (c) 2026 YK Product. All rights reserved.
"""Device enumeration, selection, and health monitoring for LocalCoach audio.

Supports WASAPI loopback capture from any Windows output device (Bluetooth headsets,
USB headphones, HDMI outputs, laptop speakers) and microphone input selection.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import logging
import threading
import time
from typing import Any, Callable

import numpy as np
import pyaudiowpatch as pyaudio

logger = logging.getLogger(__name__)


@dataclass
class DeviceInfo:
    """Represents an audio endpoint device discovered via WASAPI."""

    index: int
    name: str
    sample_rate: int
    channels: int
    is_default: bool
    is_loopback: bool = False
    is_input: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert device info to dictionary representation."""
        return {
            "index": self.index,
            "name": self.name,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "is_default": self.is_default,
            "is_loopback": self.is_loopback,
            "is_input": self.is_input,
        }


class DeviceManager:
    """Manages audio device enumeration, monitoring, and testing."""

    def __init__(self) -> None:
        self._monitoring_thread: threading.Thread | None = None
        self._stop_monitoring_event: threading.Event = threading.Event()
        self._monitor_lock: threading.Lock = threading.Lock()

    def list_loopback_devices(self) -> list[DeviceInfo]:
        """List all WASAPI loopback-capable audio output devices.

        Returns:
            List of DeviceInfo objects for all loopback devices.
        """
        p = pyaudio.PyAudio()
        try:
            try:
                wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            except Exception as e:
                logger.error("WASAPI host API not found or unsupported: %s", e)
                return []

            wasapi_index = wasapi_info["index"]
            default_loopback_index: int | None = None

            # Attempt 1: PyAudioWPatch built-in default loopback lookup
            try:
                def_lb = p.get_default_wasapi_loopback()
                if def_lb is not None:
                    default_loopback_index = def_lb.get("index")
            except Exception as e:
                logger.debug("p.get_default_wasapi_loopback() lookup failed: %s", e)

            # Attempt 2: Match loopback device by defaultOutputDevice name prefix
            if default_loopback_index is None:
                try:
                    default_out_idx = wasapi_info.get("defaultOutputDevice")
                    if default_out_idx is not None and default_out_idx >= 0:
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
                                default_loopback_index = dev["index"]
                                break
                except Exception as e:
                    logger.debug("Fallback default loopback matching failed: %s", e)

            devices: list[DeviceInfo] = []
            for i in range(p.get_device_count()):
                try:
                    dev = p.get_device_info_by_index(i)
                except Exception:
                    continue

                if dev.get("hostApi") == wasapi_index and dev.get("isLoopbackDevice", False):
                    channels = int(dev.get("maxInputChannels", 0))
                    if channels <= 0:
                        channels = int(dev.get("maxOutputChannels", 2)) or 2

                    sample_rate = int(dev.get("defaultSampleRate", 48000))
                    is_def = (default_loopback_index is not None and dev["index"] == default_loopback_index)

                    devices.append(
                        DeviceInfo(
                            index=dev["index"],
                            name=dev["name"],
                            sample_rate=sample_rate,
                            channels=channels,
                            is_default=is_def,
                            is_loopback=True,
                            is_input=False,
                        )
                    )

            # If no device was explicitly matched as default, mark the first one as default
            if devices and not any(d.is_default for d in devices):
                devices[0].is_default = True

            return devices
        finally:
            p.terminate()

    def list_input_devices(self) -> list[DeviceInfo]:
        """List all WASAPI microphone/input audio devices.

        Returns:
            List of DeviceInfo objects for all standard input devices.
        """
        p = pyaudio.PyAudio()
        try:
            try:
                wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            except Exception as e:
                logger.error("WASAPI host API not found or unsupported: %s", e)
                return []

            wasapi_index = wasapi_info["index"]
            default_input_index = wasapi_info.get("defaultInputDevice")

            devices: list[DeviceInfo] = []
            for i in range(p.get_device_count()):
                try:
                    dev = p.get_device_info_by_index(i)
                except Exception:
                    continue

                if (
                    dev.get("hostApi") == wasapi_index
                    and not dev.get("isLoopbackDevice", False)
                    and dev.get("maxInputChannels", 0) > 0
                ):
                    sample_rate = int(dev.get("defaultSampleRate", 48000))
                    channels = int(dev.get("maxInputChannels", 1))
                    is_def = (dev["index"] == default_input_index)

                    devices.append(
                        DeviceInfo(
                            index=dev["index"],
                            name=dev["name"],
                            sample_rate=sample_rate,
                            channels=channels,
                            is_default=is_def,
                            is_loopback=False,
                            is_input=True,
                        )
                    )

            if devices and not any(d.is_default for d in devices):
                devices[0].is_default = True

            return devices
        finally:
            p.terminate()

    def get_default_loopback(self) -> DeviceInfo:
        """Get the current default WASAPI loopback device.

        Returns:
            DeviceInfo for the default loopback device.

        Raises:
            RuntimeError: If no loopback devices are available on the system.
        """
        loopbacks = self.list_loopback_devices()
        for dev in loopbacks:
            if dev.is_default:
                return dev

        if loopbacks:
            return loopbacks[0]

        raise RuntimeError("No WASAPI loopback audio devices found on the system.")

    def get_default_input(self) -> DeviceInfo | None:
        """Get the current default WASAPI microphone/input device.

        Returns:
            DeviceInfo for the default input device, or None if no input devices available.
        """
        inputs = self.list_input_devices()
        for dev in inputs:
            if dev.is_default:
                return dev
        return inputs[0] if inputs else None

    def get_device_by_name(self, name: str) -> DeviceInfo | None:
        """Find a device by name using exact, case-insensitive, or substring matching.

        Args:
            name: Device name or substring to search for.

        Returns:
            DeviceInfo if found, otherwise None.
        """
        if not name or not name.strip():
            return None

        clean_name = name.strip()
        all_devices = self.list_loopback_devices() + self.list_input_devices()

        # 1. Exact match
        for dev in all_devices:
            if dev.name == clean_name:
                return dev

        # 2. Case-insensitive exact match
        clean_lower = clean_name.lower()
        for dev in all_devices:
            if dev.name.lower() == clean_lower:
                return dev

        # 3. Substring match
        for dev in all_devices:
            dev_lower = dev.name.lower()
            if clean_lower in dev_lower or dev_lower in clean_lower:
                return dev

        return None

    def monitor_device_changes(self, callback: Callable[..., None]) -> None:
        """Start background monitoring for audio device changes.

        Polls every 1.0 second for changes in devices (plugged/unplugged, default changes,
        Bluetooth profile transitions between Stereo and Hands-Free). When a change is
        detected, invokes callback with (new_device_list, changed_device).

        Args:
            callback: Function called when device configuration changes.
        """
        with self._monitor_lock:
            if self._monitoring_thread and self._monitoring_thread.is_alive():
                logger.warning("Device monitoring is already active.")
                return

            self._stop_monitoring_event.clear()
            self._monitoring_thread = threading.Thread(
                target=self._monitor_loop,
                args=(callback,),
                name="AudioDeviceMonitor",
                daemon=True,
            )
            self._monitoring_thread.start()

    def stop_monitoring(self) -> None:
        """Stop background device change monitoring."""
        with self._monitor_lock:
            self._stop_monitoring_event.set()
            if self._monitoring_thread and self._monitoring_thread.is_alive():
                self._monitoring_thread.join(timeout=2.0)
            self._monitoring_thread = None

    @property
    def is_monitoring(self) -> bool:
        """Check if device monitoring is currently active."""
        with self._monitor_lock:
            return self._monitoring_thread is not None and self._monitoring_thread.is_alive()

    def _monitor_loop(self, callback: Callable[..., None]) -> None:
        """Internal polling loop checking device states every 1.0 second."""
        prev_devices: dict[str, DeviceInfo] = {d.name: d for d in self.list_loopback_devices()}

        while not self._stop_monitoring_event.is_set():
            if self._stop_monitoring_event.wait(1.0):
                break

            try:
                curr_list = self.list_loopback_devices()
                curr_devices = {d.name: d for d in curr_list}

                changed_device: DeviceInfo | None = None

                # Detect newly added devices (e.g. Bluetooth connected, USB plugged in)
                added = [curr_devices[name] for name in curr_devices if name not in prev_devices]
                # Detect removed devices (e.g. Bluetooth disconnected, USB unplugged)
                removed = [prev_devices[name] for name in prev_devices if name not in curr_devices]

                # Detect modified properties (e.g. default change, Bluetooth profile switch)
                modified: list[DeviceInfo] = []
                for name, curr_d in curr_devices.items():
                    if name in prev_devices:
                        prev_d = prev_devices[name]
                        if (
                            prev_d.is_default != curr_d.is_default
                            or prev_d.sample_rate != curr_d.sample_rate
                            or prev_d.channels != curr_d.channels
                        ):
                            modified.append(curr_d)

                if added or removed or modified:
                    if added:
                        changed_device = added[0]
                        logger.info("Audio device added: %s", changed_device.name)
                    elif removed:
                        changed_device = removed[0]
                        logger.info("Audio device removed: %s", changed_device.name)
                    elif modified:
                        changed_device = modified[0]
                        logger.info(
                            "Audio device modified: %s (default=%s, rate=%d, channels=%d)",
                            changed_device.name,
                            changed_device.is_default,
                            changed_device.sample_rate,
                            changed_device.channels,
                        )

                    prev_devices = curr_devices
                    self._dispatch_callback(callback, curr_list, changed_device)

            except Exception as e:
                logger.error("Error during audio device monitoring cycle: %s", e)

    @staticmethod
    def _dispatch_callback(
        callback: Callable[..., None],
        device_list: list[DeviceInfo],
        changed_device: DeviceInfo | None,
    ) -> None:
        """Safely invoke device change callback with signature inspection."""
        try:
            sig = inspect.signature(callback)
            param_count = len(sig.parameters)
            if param_count >= 2:
                callback(device_list, changed_device)
            elif param_count == 1:
                callback(device_list)
            else:
                callback()
        except TypeError:
            try:
                callback(device_list, changed_device)
            except Exception as e:
                logger.error("Failed to invoke device change callback: %s", e)
        except Exception as e:
            logger.error("Unhandled exception in device change callback: %s", e)

    def test_device(self, device_index: int, duration: float = 2.0) -> dict[str, Any]:
        """Test audio capture on a device for a given duration.

        Records audio from the specified device for duration seconds and computes
        signal metrics (peak level, RMS level). Handles silent loopbacks non-blockingly.

        Args:
            device_index: Device index to test.
            duration: Test recording duration in seconds (default: 2.0).

        Returns:
            Dictionary with keys:
            - 'peak_level': float in [0.0, 1.0]
            - 'rms_level': float in [0.0, 1.0]
            - 'sample_rate': int
            - 'channels': int
            - 'success': bool
            - 'error': str | None
        """
        p = pyaudio.PyAudio()
        sample_rate = 0
        channels = 0
        try:
            device_info = p.get_device_info_by_index(device_index)
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)

            # If device is not a loopback device and has 0 input channels,
            # attempt to resolve its loopback counterpart
            actual_index = device_index
            if not device_info.get("isLoopbackDevice", False) and device_info.get("maxInputChannels", 0) <= 0:
                dev_name = device_info.get("name", "")
                prefix = dev_name[:20] if len(dev_name) >= 20 else dev_name
                found_counterpart = False
                for i in range(p.get_device_count()):
                    cand = p.get_device_info_by_index(i)
                    if (
                        cand.get("hostApi") == wasapi_info["index"]
                        and cand.get("isLoopbackDevice", False)
                        and cand.get("name", "").startswith(prefix)
                    ):
                        actual_index = cand["index"]
                        device_info = cand
                        found_counterpart = True
                        break

                if not found_counterpart and device_info.get("maxInputChannels", 0) <= 0:
                    return {
                        "peak_level": 0.0,
                        "rms_level": 0.0,
                        "sample_rate": int(device_info.get("defaultSampleRate", 0)),
                        "channels": 0,
                        "success": False,
                        "error": f"Device '{device_info.get('name')}' has 0 input channels and no loopback counterpart.",
                    }

            sample_rate = int(device_info.get("defaultSampleRate", 48000))
            channels = int(device_info.get("maxInputChannels", 0))
            if channels <= 0:
                channels = int(device_info.get("maxOutputChannels", 2)) or 2

            frames_per_buffer = max(1, int(sample_rate * 0.03))
            chunks: list[np.ndarray] = []
            chunk_lock = threading.Lock()

            def stream_callback(
                in_data: bytes | None,
                frame_count: int,
                time_info: dict,
                status: int,
            ) -> tuple[None, int]:
                if in_data:
                    arr = np.frombuffer(in_data, dtype=np.float32)
                    with chunk_lock:
                        chunks.append(arr.copy())
                return (None, pyaudio.paContinue)

            stream = p.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=sample_rate,
                input=True,
                input_device_index=actual_index,
                frames_per_buffer=frames_per_buffer,
                stream_callback=stream_callback,
            )

            try:
                stream.start_stream()
                time.sleep(max(0.1, duration))
            finally:
                if stream.is_active():
                    stream.stop_stream()
                stream.close()

            with chunk_lock:
                if chunks:
                    data = np.concatenate(chunks)
                    data = np.nan_to_num(data, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
                    peak = float(np.max(np.abs(data)))
                    rms = float(np.sqrt(np.mean(np.square(data))))
                else:
                    # Silence in loopback capture produces no packets; device works normally
                    peak = 0.0
                    rms = 0.0

            return {
                "peak_level": peak,
                "rms_level": rms,
                "sample_rate": sample_rate,
                "channels": channels,
                "success": True,
                "error": None,
            }

        except Exception as e:
            logger.warning("Error testing audio device index %d: %s", device_index, e)
            return {
                "peak_level": 0.0,
                "rms_level": 0.0,
                "sample_rate": sample_rate,
                "channels": channels,
                "success": False,
                "error": str(e),
            }
        finally:
            p.terminate()
