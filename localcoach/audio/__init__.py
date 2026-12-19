# Copyright (c) 2026 YK Product. All rights reserved.
"""Audio capture and device management for LocalCoach.

Provides real-time WASAPI loopback audio capture, automatic resampling to
16kHz mono float32, audio silence detection, and dynamic device enumeration.
"""

from .capture import AudioCapture, AudioCaptureError
from .device_manager import DeviceInfo, DeviceManager
from .mixer import AudioStreamMixer
from .resampler import AudioResampler, resample_audio

__all__ = [
    "AudioCapture",
    "AudioCaptureError",
    "AudioStreamMixer",
    "DeviceManager",
    "DeviceInfo",
    "AudioResampler",
    "resample_audio",
]
