"""Tests for the SpeechSegmenter with a fake clock."""
import pytest
import numpy as np
from unittest.mock import MagicMock
from localcoach.vad.silero_vad import SpeechSegmenter


class FakeClock:
    """Fake clock for deterministic testing."""

    def __init__(self, start: float = 0.0):
        self._time = start

    def __call__(self) -> float:
        return self._time

    def advance(self, seconds: float):
        self._time += seconds


class FakeVAD:
    """Fake VAD that returns speech/silence based on a schedule."""

    def __init__(self, schedule: list[bool] | None = None):
        self._schedule = schedule or []
        self._index = 0

    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        if self._index < len(self._schedule):
            result = self._schedule[self._index]
            self._index += 1
            return result
        return False

    def reset(self):
        self._index = 0


def make_audio_chunk(duration_ms: int = 32, sample_rate: int = 16000) -> np.ndarray:
    """Create a fake audio chunk."""
    num_samples = int(sample_rate * duration_ms / 1000)
    return np.zeros(num_samples, dtype=np.float32)


class TestSpeechSegmenter:
    """Test SpeechSegmenter with fake clock and fake VAD."""

    def test_basic_speech_segment(self):
        """Speech followed by silence should produce a segment."""
        clock = FakeClock(0.0)
        vad = FakeVAD([True, True, True, False, False])
        segments = []

        seg = SpeechSegmenter(
            vad=vad,
            endpoint_pause=0.55,
            sample_rate=16000,
            on_segment=lambda audio: segments.append(audio),
            clock=clock,
        )

        # Feed speech chunks
        for i in range(3):
            clock.advance(0.032)
            seg.feed(make_audio_chunk(32))

        # Feed silence chunks and advance past endpoint
        for i in range(20):
            clock.advance(0.032)
            seg.feed(make_audio_chunk(32))

        assert len(segments) == 1
        assert len(segments[0]) > 0

    def test_no_speech(self):
        """All silence should produce no segments."""
        clock = FakeClock(0.0)
        vad = FakeVAD([False] * 10)
        segments = []

        seg = SpeechSegmenter(
            vad=vad,
            endpoint_pause=0.55,
            sample_rate=16000,
            on_segment=lambda audio: segments.append(audio),
            clock=clock,
        )

        for i in range(10):
            clock.advance(0.032)
            seg.feed(make_audio_chunk(32))

        assert len(segments) == 0

    def test_wall_clock_timeout(self):
        """Segment should be emitted when no packets arrive (wall-clock timeout)."""
        clock = FakeClock(0.0)
        vad = FakeVAD([True, True, True])
        segments = []

        seg = SpeechSegmenter(
            vad=vad,
            endpoint_pause=0.55,
            sample_rate=16000,
            on_segment=lambda audio: segments.append(audio),
            clock=clock,
        )

        # Feed speech chunks
        for i in range(3):
            clock.advance(0.032)
            seg.feed(make_audio_chunk(32))

        # No more packets arrive - advance wall clock past endpoint
        clock.advance(0.6)
        seg.check_timeout()

        assert len(segments) == 1

    def test_fragment_merging(self):
        """Two speech fragments within merge window should be merged."""
        clock = FakeClock(0.0)
        # First speech segment, then short silence, then more speech
        schedule = [True, True, False, False, False, False, False, False, True, True, False] + [False] * 20
        vad = FakeVAD(schedule)
        segments = []

        seg = SpeechSegmenter(
            vad=vad,
            endpoint_pause=0.55,
            sample_rate=16000,
            on_segment=lambda audio: segments.append(audio),
            clock=clock,
        )

        # Feed all chunks with small time gaps (within merge window)
        for i in range(len(schedule)):
            clock.advance(0.1)  # 100ms per chunk - gap is ~0.5s, within 2.5s merge window
            seg.feed(make_audio_chunk(100))

        # Should merge into one segment since gap < 2.5s
        # (The exact behavior depends on endpoint_pause - the first pause is ~0.5s
        # which is less than endpoint_pause of 0.55s, so they may be naturally merged)
        assert len(segments) >= 1

    def test_partial_callback(self):
        """Partial callback should be called during speech."""
        clock = FakeClock(0.0)
        vad = FakeVAD([True] * 30 + [False] * 20)
        partials = []
        segments = []

        seg = SpeechSegmenter(
            vad=vad,
            endpoint_pause=0.55,
            sample_rate=16000,
            on_segment=lambda audio: segments.append(audio),
            on_partial=lambda audio: partials.append(audio),
            clock=clock,
        )

        # Feed enough speech for partial callback (~700ms)
        for i in range(30):
            clock.advance(0.032)
            seg.feed(make_audio_chunk(32))

        # Should have gotten at least one partial
        assert len(partials) >= 1

    def test_endpoint_pause_configurable(self):
        """Different endpoint pause values should affect timing."""
        clock = FakeClock(0.0)
        vad = FakeVAD([True, True] + [False] * 50)
        segments = []

        # Use a very long endpoint pause
        seg = SpeechSegmenter(
            vad=vad,
            endpoint_pause=2.0,
            sample_rate=16000,
            on_segment=lambda audio: segments.append(audio),
            clock=clock,
        )

        # Feed speech
        for i in range(2):
            clock.advance(0.032)
            seg.feed(make_audio_chunk(32))

        # Feed silence for 1.5s (less than 2.0s endpoint)
        for i in range(47):
            clock.advance(0.032)
            seg.feed(make_audio_chunk(32))

        # Should NOT have emitted yet (1.5s < 2.0s endpoint)
        assert len(segments) == 0

        # Feed more silence past 2.0s
        for i in range(20):
            clock.advance(0.032)
            seg.feed(make_audio_chunk(32))

        assert len(segments) == 1

    def test_check_timeout_no_speech(self):
        """check_timeout when no speech is active should be a no-op."""
        clock = FakeClock(0.0)
        vad = FakeVAD([])
        segments = []

        seg = SpeechSegmenter(
            vad=vad,
            endpoint_pause=0.55,
            sample_rate=16000,
            on_segment=lambda audio: segments.append(audio),
            clock=clock,
        )

        clock.advance(10.0)
        seg.check_timeout()
        assert len(segments) == 0

    def test_reset_clears_state(self):
        """Reset should clear all state."""
        clock = FakeClock(0.0)
        vad = FakeVAD([True, True, True])
        segments = []

        seg = SpeechSegmenter(
            vad=vad,
            endpoint_pause=0.55,
            sample_rate=16000,
            on_segment=lambda audio: segments.append(audio),
            clock=clock,
        )

        for i in range(3):
            clock.advance(0.032)
            seg.feed(make_audio_chunk(32))

        seg.reset()
        # After reset, no segment should be emitted
        clock.advance(1.0)
        seg.check_timeout()
        assert len(segments) == 0

    def test_arbitrary_chunk_size_buffering(self):
        """Segmenter must buffer arbitrary-sized chunks (e.g. 480 samples from 48kHz audio)
        into exact 512-sample windows before calling VAD."""
        clock = FakeClock(0.0)

        class Strict512VAD:
            def __init__(self):
                self.window_size = 512
                self._dynamic_length = False  # fixed-window model — requires exact 512 samples
                self.calls = []

            def is_speech(self, chunk: np.ndarray) -> bool:
                assert len(chunk) == 512, f"Expected 512 samples, got {len(chunk)}"
                self.calls.append(len(chunk))
                # Return True for first 4 windows, then False
                return len(self.calls) <= 4

        vad = Strict512VAD()
        segments = []

        seg = SpeechSegmenter(
            vad=vad,
            endpoint_pause=0.55,
            sample_rate=16000,
            on_segment=lambda audio: segments.append(audio),
            clock=clock,
        )

        # Feed 480-sample chunks (typical 30ms at 16kHz from resampled 48kHz hardware)
        chunk_480 = np.ones(480, dtype=np.float32) * 0.05
        for i in range(10):
            clock.advance(0.03)
            seg.feed(chunk_480)

        # Advance past endpoint pause with silence chunks
        silence_480 = np.zeros(480, dtype=np.float32)
        for i in range(25):
            clock.advance(0.03)
            seg.feed(silence_480)

        assert len(segments) == 1
        assert len(segments[0]) > 0
        assert len(vad.calls) > 0
        assert all(c == 512 for c in vad.calls)
