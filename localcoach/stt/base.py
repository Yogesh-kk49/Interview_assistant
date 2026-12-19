# Copyright (c) 2026 YK Product. All rights reserved.
"""Base classes and interfaces for Speech-to-Text backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class TranscriptionResult:
    """Result of an STT transcription."""

    text: str
    language: str
    duration: float  # audio duration in seconds
    processing_time: float  # wall clock time for transcription
    is_partial: bool = False


class STTBackend(ABC):
    """Abstract base class for speech-to-text backends."""

    @abstractmethod
    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        initial_prompt: str = "",
        language: str = "en",
        is_partial: bool = False,
    ) -> TranscriptionResult:
        """Transcribe an audio buffer into text.

        Args:
            audio: 1D or 2D numpy array of audio samples (float32 [-1, 1] or int16).
            sample_rate: Audio sampling rate in Hz.
            initial_prompt: Optional prompt text to guide transcription style/vocabulary.
            language: Target language code ('en', 'auto', etc.).
            is_partial: True if this is an intermediate partial transcript (beam_size=1).

        Returns:
            TranscriptionResult containing text, language, and performance metrics.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if backend dependencies and hardware support are available."""
        ...

    @abstractmethod
    def name(self) -> str:
        """Return the unique name of this STT backend."""
        ...

    @abstractmethod
    def unload(self) -> None:
        """Unload models and release GPU/system memory."""
        ...
