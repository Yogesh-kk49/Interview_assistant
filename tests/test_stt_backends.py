"""Unit tests for STT backends and CUDA DLL setup."""

from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from localcoach.stt.base import TranscriptionResult, STTBackend
from localcoach.stt.cuda_setup import setup_cuda_dlls
from localcoach.stt.faster_whisper_backend import (
    FasterWhisperBackend,
    FasterWhisperCPUBackend,
    _resample_audio,
)
from localcoach.stt.parakeet_backend import ParakeetBackend


class TestSTTBase:
    """Test STT base classes and data structures."""

    def test_transcription_result_creation(self):
        result = TranscriptionResult(
            text="Hello world",
            language="en",
            duration=2.5,
            processing_time=0.15,
            is_partial=False,
        )
        assert result.text == "Hello world"
        assert result.language == "en"
        assert result.duration == 2.5
        assert result.processing_time == 0.15
        assert result.is_partial is False


class TestCUDASetup:
    """Test CUDA DLL setup helper."""

    def test_setup_cuda_dlls_structure(self):
        info = setup_cuda_dlls()
        assert isinstance(info, dict)
        assert "cublas_found" in info
        assert "cudnn_found" in info
        assert "cublas_path" in info
        assert "cudnn_path" in info
        assert "cuda_available" in info
        assert isinstance(info["cublas_found"], bool)
        assert isinstance(info["cudnn_found"], bool)
        assert isinstance(info["cuda_available"], bool)


class TestFasterWhisperBackends:
    """Test FasterWhisperBackend and FasterWhisperCPUBackend."""

    def test_faster_whisper_naming(self):
        gpu_backend = FasterWhisperBackend(model_name="distil-large-v3", device="cuda")
        assert gpu_backend.name() == "faster-whisper-distil-large-v3"
        assert gpu_backend.device == "cuda"

        cpu_backend = FasterWhisperCPUBackend()
        assert cpu_backend.name() == "faster-whisper-small.en"
        assert cpu_backend.device == "cpu"
        assert cpu_backend.compute_type == "int8"
        assert cpu_backend.beam_size == 3

    def test_faster_whisper_cpu_availability(self):
        cpu_backend = FasterWhisperCPUBackend()
        # Should return boolean indicating if faster_whisper is importable
        avail = cpu_backend.is_available()
        assert isinstance(avail, bool)

    def test_faster_whisper_transcribe_mocked(self):
        backend = FasterWhisperBackend(model_name="tiny.en", device="cpu", compute_type="int8")

        mock_model = MagicMock()
        mock_seg1 = MagicMock(text="Tell me about yourself")
        mock_info = MagicMock(language="en")
        mock_model.transcribe.return_value = ([mock_seg1], mock_info)

        backend._model = mock_model

        audio = np.zeros(16000, dtype=np.float32)  # 1 second of audio
        result = backend.transcribe(audio, sample_rate=16000, language="en")

        assert result.text == "Tell me about yourself"
        assert result.language == "en"
        assert result.duration == 1.0
        assert result.processing_time >= 0.0
        assert result.is_partial is False
        mock_model.transcribe.assert_called_once()
        assert mock_model.transcribe.call_args[1]["beam_size"] == 5

    def test_faster_whisper_partial_transcribe(self):
        backend = FasterWhisperBackend(model_name="tiny.en", device="cpu", compute_type="int8")
        mock_model = MagicMock()
        mock_seg = MagicMock(text="Tell me")
        mock_info = MagicMock(language="en")
        mock_model.transcribe.return_value = ([mock_seg], mock_info)
        backend._model = mock_model

        audio = np.zeros(8000, dtype=np.float32)
        result = backend.transcribe(audio, sample_rate=16000, is_partial=True)
        assert result.text == "Tell me"
        assert result.is_partial is True
        # Partial transcripts must use beam_size=1
        assert mock_model.transcribe.call_args[1]["beam_size"] == 1

    def test_faster_whisper_unload(self):
        backend = FasterWhisperBackend(model_name="tiny.en", device="cpu")
        backend._model = MagicMock()
        backend.unload()
        assert backend._model is None

    def test_audio_resampling(self):
        orig_audio = np.ones(48000, dtype=np.float32)  # 48kHz
        resampled = _resample_audio(orig_audio, 48000, 16000)
        assert len(resampled) == 16000
        assert resampled.dtype == np.float32


class TestParakeetBackend:
    """Test ParakeetBackend."""

    def test_parakeet_naming(self):
        backend = ParakeetBackend(use_gpu=True)
        assert backend.name() == "parakeet-tdt-0.6b"
        assert backend.use_gpu is True

    def test_parakeet_availability_without_files(self, tmp_path: Path):
        backend = ParakeetBackend(model_dir=tmp_path / "nonexistent")
        assert backend.is_available() is False

    def test_parakeet_unload(self):
        backend = ParakeetBackend()
        backend._recognizer = MagicMock()
        backend.unload()
        assert backend._recognizer is None
