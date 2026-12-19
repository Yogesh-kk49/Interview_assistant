# Copyright (c) 2026 YK Product. All rights reserved.
"""Real-time audio stream mixer for combining loopback and microphone audio."""

from __future__ import annotations

import collections
import logging
import threading
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)


class AudioStreamMixer:
    """Synchronizes and mixes two 16kHz float32 audio streams (e.g. loopback + mic).

    When both streams are active, samples are summed and clipped to [-1.0, 1.0].
    If one stream has a gap or is silent, the active stream is forwarded smoothly
    without stalling or starving the VAD.
    """

    def __init__(self, callback: Callable[[np.ndarray, float], None]) -> None:
        self.callback = callback
        self._lock = threading.Lock()
        self._q1: collections.deque[tuple[np.ndarray, float]] = collections.deque(maxlen=10)
        self._q2: collections.deque[tuple[np.ndarray, float]] = collections.deque(maxlen=10)

    def feed_source1(self, chunk: np.ndarray, timestamp: float) -> None:
        """Feed a chunk from source 1 (e.g. loopback)."""
        with self._lock:
            self._q1.append((chunk, timestamp))
            self._mix_and_emit()

    def feed_source2(self, chunk: np.ndarray, timestamp: float) -> None:
        """Feed a chunk from source 2 (e.g. microphone)."""
        with self._lock:
            self._q2.append((chunk, timestamp))
            self._mix_and_emit()

    def reset(self) -> None:
        """Clear both queues."""
        with self._lock:
            self._q1.clear()
            self._q2.clear()

    def _mix_and_emit(self) -> None:
        # If both queues have chunks, mix them
        while self._q1 and self._q2:
            c1, ts1 = self._q1.popleft()
            c2, ts2 = self._q2.popleft()
            n = min(len(c1), len(c2))
            mixed = np.clip(c1[:n] + c2[:n], -1.0, 1.0)
            self.callback(mixed, max(ts1, ts2))

        # If one queue is accumulating while the other is idle (> 2 chunks lag):
        # emit from the accumulating queue to avoid starving VAD / STT
        if len(self._q1) >= 2 and not self._q2:
            while self._q1:
                c1, ts1 = self._q1.popleft()
                self.callback(c1, ts1)
        elif len(self._q2) >= 2 and not self._q1:
            while self._q2:
                c2, ts2 = self._q2.popleft()
                self.callback(c2, ts2)
