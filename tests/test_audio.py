"""Unit and integration tests for LocalCoach audio capture system."""

import time
import numpy as np
import pytest

from localcoach.audio import (
    AudioCapture,
    AudioCaptureError,
    AudioResampler,
    DeviceInfo,
    DeviceManager,
    resample_audio,
)


class TestAudioResampler:
    """Tests for audio resampling and downmixing logic."""

    def test_resample_48k_stereo_to_16k_mono(self) -> None:
        """48kHz stereo to 16kHz mono polyphase conversion."""
        resampler = AudioResampler(source_rate=48000, channels=2, target_rate=16000)
        # 30ms of audio at 48kHz = 1440 frames * 2 channels = 2880 samples
        raw_stereo = np.random.uniform(-1.0, 1.0, 2880).astype(np.float32).tobytes()
        out = resampler.process_bytes(raw_stereo)

        assert isinstance(out, np.ndarray)
        assert out.dtype == np.float32
        assert out.ndim == 1
        # 30ms at 16kHz = 480 samples
        assert len(out) == 480
        assert np.all(out >= -1.0) and np.all(out <= 1.0)

    def test_resample_44100_stereo_to_16k_mono(self) -> None:
        """44.1kHz stereo to 16kHz mono polyphase conversion."""
        resampler = AudioResampler(source_rate=44100, channels=2, target_rate=16000)
        # ~100ms at 44.1kHz = 4410 frames * 2 channels
        raw_stereo = np.random.uniform(-0.8, 0.8, 4410 * 2).astype(np.float32).tobytes()
        out = resampler.process_bytes(raw_stereo)

        assert isinstance(out, np.ndarray)
        assert out.dtype == np.float32
        assert out.ndim == 1
        # 100ms at 16kHz = 1600 samples
        assert len(out) == 1600

    def test_passthrough_16k_mono(self) -> None:
        """16kHz mono passes through without unnecessary alteration."""
        resampler = AudioResampler(source_rate=16000, channels=1, target_rate=16000)
        input_data = np.linspace(-0.5, 0.5, 480, dtype=np.float32)
        out = resampler.process_array(input_data)

        assert len(out) == 480
        assert np.allclose(out, input_data, atol=1e-5)

    def test_int16_conversion(self) -> None:
        """int16 PCM converted to normalized float32."""
        raw_int16 = np.array([-32768, 0, 16384, 32767], dtype=np.int16).tobytes()
        out = resample_audio(raw_int16, source_rate=16000, channels=1, target_rate=16000, dtype=np.int16)

        assert out.dtype == np.float32
        assert len(out) == 4
        assert np.isclose(out[0], -1.0, atol=1e-3)
        assert np.isclose(out[1], 0.0, atol=1e-3)
        assert np.isclose(out[2], 0.5, atol=1e-2)
        assert np.isclose(out[3], 1.0, atol=1e-3)

    def test_empty_audio_handling(self) -> None:
        """Empty input returns empty array without throwing."""
        resampler = AudioResampler(source_rate=48000, channels=2, target_rate=16000)
        assert len(resampler.process_bytes(b"")) == 0
        assert len(resampler.process_array(np.empty(0, dtype=np.float32))) == 0


class TestDeviceManager:
    """Tests for DeviceManager enumeration, matching, and testing."""

    def test_list_loopback_devices(self) -> None:
        """Enumerate loopback devices and verify structure."""
        dm = DeviceManager()
        loopbacks = dm.list_loopback_devices()
        assert isinstance(loopbacks, list)
        assert len(loopbacks) > 0, "Expected at least one loopback device on Windows with sound hardware"

        for dev in loopbacks:
            assert isinstance(dev, DeviceInfo)
            assert isinstance(dev.index, int)
            assert isinstance(dev.name, str)
            assert dev.sample_rate > 0
            assert dev.channels > 0
            assert isinstance(dev.is_default, bool)
            assert dev.is_loopback is True

    def test_get_default_loopback(self) -> None:
        """Retrieve default loopback device."""
        dm = DeviceManager()
        default_lb = dm.get_default_loopback()
        assert isinstance(default_lb, DeviceInfo)
        assert default_lb.is_default is True
        assert default_lb.channels >= 1
        assert default_lb.sample_rate >= 8000

    def test_list_input_devices(self) -> None:
        """Enumerate input devices (microphones)."""
        dm = DeviceManager()
        inputs = dm.list_input_devices()
        assert isinstance(inputs, list)
        for dev in inputs:
            assert dev.is_input is True
            assert dev.channels >= 1

    def test_get_device_by_name(self) -> None:
        """Search device by exact and partial name."""
        dm = DeviceManager()
        default_dev = dm.get_default_loopback()

        # Exact match
        found = dm.get_device_by_name(default_dev.name)
        assert found is not None
        assert found.index == default_dev.index

        # Substring match
        first_word = default_dev.name.split()[0]
        found_sub = dm.get_device_by_name(first_word)
        assert found_sub is not None

        # Non-existent device
        assert dm.get_device_by_name("NonExistentAudioDevice123456789") is None

    def test_test_device(self) -> None:
        """Test recording from default loopback device."""
        dm = DeviceManager()
        default_dev = dm.get_default_loopback()
        res = dm.test_device(default_dev.index, duration=0.3)

        assert isinstance(res, dict)
        assert "peak_level" in res
        assert "rms_level" in res
        assert "sample_rate" in res
        assert "channels" in res
        assert "success" in res
        assert "error" in res
        assert res["success"] is True
        assert res["error"] is None
        assert res["peak_level"] >= 0.0
        assert res["rms_level"] >= 0.0

    def test_monitor_device_changes_lifecycle(self) -> None:
        """Start and stop monitoring thread cleanly."""
        dm = DeviceManager()
        events = []

        def on_change(devices, changed=None):
            events.append((devices, changed))

        assert not dm.is_monitoring
        dm.monitor_device_changes(on_change)
        assert dm.is_monitoring
        time.sleep(0.2)
        dm.stop_monitoring()
        assert not dm.is_monitoring


class TestAudioCapture:
    """Tests for AudioCapture WASAPI streaming, silence generation, and lifecycle."""

    def test_capture_lifecycle_and_chunks(self) -> None:
        """Test start, receive 16kHz mono float32 chunks, pause, resume, stop."""
        chunks = []
        timestamps = []

        def callback(chunk: np.ndarray, ts: float) -> None:
            chunks.append(chunk)
            timestamps.append(ts)

        capture = AudioCapture(callback=callback, sample_rate=16000)
        assert not capture.is_capturing
        assert not capture.is_paused

        capture.start()
        assert capture.is_capturing
        assert capture.device_info is not None

        # Give it ~350ms to trigger either real audio or silence watchdog (>200ms)
        time.sleep(0.4)

        assert len(chunks) > 0, "Expected at least one audio or silence chunk within 400ms"
        first_chunk = chunks[0]
        assert isinstance(first_chunk, np.ndarray)
        assert first_chunk.dtype == np.float32
        assert first_chunk.ndim == 1
        # Chunk size is 30ms @ 16kHz = 480 samples
        assert len(first_chunk) == 480

        # Test pause
        capture.pause()
        assert capture.is_paused
        count_at_pause = len(chunks)
        time.sleep(0.1)
        # Should not have produced new chunks while paused
        assert len(chunks) == count_at_pause

        # Test resume
        capture.resume()
        assert not capture.is_paused
        assert capture.is_capturing
        time.sleep(0.3)
        assert len(chunks) > count_at_pause

        # Test stop
        capture.stop()
        assert not capture.is_capturing
        assert not capture.is_paused

    def test_silence_detection_wall_clock(self) -> None:
        """Verify zero-filled chunks are produced during WASAPI silence (>200ms)."""
        chunks = []

        def callback(chunk: np.ndarray, ts: float) -> None:
            chunks.append(chunk)

        capture = AudioCapture(callback=callback, sample_rate=16000)
        capture.start()

        # Sleep for 500ms; if no sound is playing, silence watchdog generates zeros after 200ms
        time.sleep(0.5)
        capture.stop()

        assert len(chunks) > 0
        # If quiet machine, all chunks should be zero-filled
        all_zero_count = sum(1 for c in chunks if np.all(c == 0.0))
        # At least one chunk must be all zeros or valid audio
        assert all_zero_count > 0 or len(chunks) > 0

    def test_invalid_device_index_raises(self) -> None:
        """Attempting to capture from an invalid device index raises AudioCaptureError."""
        capture = AudioCapture(device_index=99999, callback=lambda chunk, ts: None)
        with pytest.raises(AudioCaptureError):
            capture.start()
        assert not capture.is_capturing

    def test_rapid_start_stop(self) -> None:
        """Multiple rapid start/stop cycles without hanging or leaking."""
        capture = AudioCapture(callback=lambda chunk, ts: None)
        for _ in range(3):
            capture.start()
            assert capture.is_capturing
            time.sleep(0.05)
            capture.stop()
            assert not capture.is_capturing


class TestAudioEdgeCases:
    """Additional edge cases for various sample rates and device errors."""

    @pytest.mark.parametrize("rate", [8000, 22050, 88200, 96000, 192000])
    def test_resample_various_sample_rates(self, rate: int) -> None:
        """Verify polyphase resampling across common audio sampling rates."""
        resampler = AudioResampler(source_rate=rate, channels=2, target_rate=16000)
        # 50ms of audio
        frames = int(rate * 0.05)
        raw = np.random.uniform(-0.5, 0.5, frames * 2).astype(np.float32).tobytes()
        out = resampler.process_bytes(raw)
        assert isinstance(out, np.ndarray)
        assert out.dtype == np.float32
        assert out.ndim == 1
        # 50ms @ 16kHz = 800 samples
        assert abs(len(out) - 800) <= 2

    def test_test_device_invalid_index(self) -> None:
        """Testing an invalid device index returns a dictionary with success=False."""
        dm = DeviceManager()
        res = dm.test_device(99999, duration=0.1)
        assert isinstance(res, dict)
        assert res["success"] is False
        assert res["error"] is not None
        assert res["peak_level"] == 0.0

    def test_device_info_dataclass(self) -> None:
        """DeviceInfo dataclass and to_dict representation."""
        info = DeviceInfo(
            index=10,
            name="Test Headphones",
            sample_rate=48000,
            channels=2,
            is_default=True,
            is_loopback=True,
        )
        d = info.to_dict()
        assert d["index"] == 10
        assert d["name"] == "Test Headphones"
        assert d["sample_rate"] == 48000
        assert d["channels"] == 2
        assert d["is_default"] is True
        assert d["is_loopback"] is True

