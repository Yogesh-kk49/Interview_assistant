# Copyright (c) 2026 YK Product. All rights reserved.
"""Audio resampling and channel downmixing utilities for LocalCoach.

Converts multi-channel, arbitrary sample-rate audio to 16kHz mono float32
PCM required by downstream speech-to-text (faster-whisper) and VAD (silero-vad).
"""

from __future__ import annotations

import logging
import math
from typing import Union

import numpy as np
import scipy.signal as sps

logger = logging.getLogger(__name__)


def resample_audio(
    data: Union[np.ndarray, bytes],
    source_rate: int,
    channels: int,
    target_rate: int = 16000,
    dtype: type = np.float32,
) -> np.ndarray:
    """Resample and downmix audio data to target rate mono float32.

    Args:
        data: Audio buffer as raw bytes or numpy array.
        source_rate: Native sampling rate in Hz (e.g., 44100, 48000, 96000).
        channels: Number of audio channels in source (1 for mono, 2 for stereo, etc.).
        target_rate: Target sampling rate in Hz (default: 16000).
        dtype: Data type if data is bytes (default: np.float32).

    Returns:
        1D numpy array of 16kHz mono audio with dtype float32, normalized to [-1.0, 1.0].
    """
    if isinstance(data, bytes):
        if len(data) == 0:
            return np.empty(0, dtype=np.float32)
        arr = np.frombuffer(data, dtype=dtype)
    elif isinstance(data, np.ndarray):
        arr = data
    else:
        raise TypeError(f"Unsupported data type for audio: {type(data)}")

    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    # Convert integer types to float32 normalized [-1.0, 1.0]
    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.int16:
            arr = arr.astype(np.float32) / 32768.0
        elif arr.dtype == np.int32:
            arr = arr.astype(np.float32) / 2147483648.0
        elif arr.dtype == np.uint8:
            arr = (arr.astype(np.float32) - 128.0) / 128.0
        else:
            arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    elif arr.dtype != np.float32:
        arr = arr.astype(np.float32)

    # Sanitize NaN/Inf
    arr = np.nan_to_num(arr, copy=True, nan=0.0, posinf=1.0, neginf=-1.0)

    # Channel downmixing to mono
    if channels > 1:
        if arr.ndim == 1:
            # Reshape interleaved samples into (frames, channels)
            frames = len(arr) // channels
            if frames * channels != len(arr):
                arr = arr[: frames * channels]
            arr = arr.reshape((frames, channels))
        # Average across channel axis
        mono = np.mean(arr, axis=1, dtype=np.float32)
    else:
        mono = arr.ravel()

    # Resample if source and target rates differ
    if source_rate == target_rate:
        resampled = mono
    else:
        # Use polyphase filtering for high quality and speed
        gcd = math.gcd(source_rate, target_rate)
        up = target_rate // gcd
        down = source_rate // gcd
        try:
            resampled = sps.resample_poly(mono, up, down).astype(np.float32)
        except Exception as e:
            logger.warning(
                "resample_poly failed (up=%d, down=%d): %s; falling back to linear interpolation",
                up,
                down,
                e,
            )
            # Fallback linear interpolation
            source_len = len(mono)
            target_len = int(round(source_len * (target_rate / source_rate)))
            if target_len == 0:
                return np.empty(0, dtype=np.float32)
            orig_x = np.linspace(0.0, 1.0, source_len, endpoint=False)
            target_x = np.linspace(0.0, 1.0, target_len, endpoint=False)
            resampled = np.interp(target_x, orig_x, mono).astype(np.float32)

    # Ensure float32 and clip to valid range
    resampled = np.clip(resampled, -1.0, 1.0)
    return np.ascontiguousarray(resampled, dtype=np.float32)


class AudioResampler:
    """Stateful audio resampler for converting streaming audio frames to 16kHz mono float32."""

    def __init__(
        self,
        source_rate: int,
        channels: int,
        target_rate: int = 16000,
    ) -> None:
        """Initialize the resampler.

        Args:
            source_rate: Native sampling rate in Hz.
            channels: Channel count (1 for mono, 2 for stereo, etc.).
            target_rate: Target sampling rate in Hz (default: 16000).
        """
        if source_rate <= 0:
            raise ValueError(f"Invalid source_rate: {source_rate}")
        if channels <= 0:
            raise ValueError(f"Invalid channels: {channels}")
        if target_rate <= 0:
            raise ValueError(f"Invalid target_rate: {target_rate}")

        self.source_rate = source_rate
        self.channels = channels
        self.target_rate = target_rate

        self._gcd = math.gcd(self.source_rate, self.target_rate)
        self._up = self.target_rate // self._gcd
        self._down = self.source_rate // self._gcd
        self._is_passthrough = (self.source_rate == self.target_rate) and (self.channels == 1)

    def process_bytes(self, in_bytes: bytes, dtype: type = np.float32) -> np.ndarray:
        """Process raw audio bytes and return 16kHz mono float32 array.

        Args:
            in_bytes: Interleaved PCM bytes.
            dtype: Data type of bytes (default: np.float32).

        Returns:
            1D numpy array with dtype=np.float32 at target_rate.
        """
        if not in_bytes:
            return np.empty(0, dtype=np.float32)

        if self._is_passthrough and dtype == np.float32:
            arr = np.frombuffer(in_bytes, dtype=np.float32)
            arr = np.nan_to_num(arr, copy=True, nan=0.0, posinf=1.0, neginf=-1.0)
            return np.clip(arr, -1.0, 1.0)

        return resample_audio(
            data=in_bytes,
            source_rate=self.source_rate,
            channels=self.channels,
            target_rate=self.target_rate,
            dtype=dtype,
        )

    def process_array(self, in_array: np.ndarray) -> np.ndarray:
        """Process a numpy array and return 16kHz mono float32 array.

        Args:
            in_array: Numpy array of audio samples.

        Returns:
            1D numpy array with dtype=np.float32 at target_rate.
        """
        if in_array.size == 0:
            return np.empty(0, dtype=np.float32)

        if self._is_passthrough and in_array.dtype == np.float32 and in_array.ndim == 1:
            arr = np.nan_to_num(in_array, copy=True, nan=0.0, posinf=1.0, neginf=-1.0)
            return np.clip(arr, -1.0, 1.0)

        return resample_audio(
            data=in_array,
            source_rate=self.source_rate,
            channels=self.channels,
            target_rate=self.target_rate,
        )
