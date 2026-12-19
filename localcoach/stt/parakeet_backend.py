# Copyright (c) 2026 YK Product. All rights reserved.
"""NVIDIA Parakeet TDT 0.6B backend via sherpa-onnx."""

import gc
import logging
import os
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from localcoach.stt.base import STTBackend, TranscriptionResult
from localcoach.stt.cuda_setup import setup_cuda_dlls
from localcoach.stt.faster_whisper_backend import _resample_audio

logger = logging.getLogger(__name__)


class ParakeetBackend(STTBackend):
    """Parakeet TDT 0.6B STT backend via sherpa-onnx."""

    def __init__(
        self,
        use_gpu: bool = True,
        model_dir: Optional[str | Path] = None,
    ) -> None:
        self.use_gpu: bool = use_gpu
        self.model_dir: Path = Path(model_dir) if model_dir else self.get_default_model_dir()
        self._recognizer = None

    @staticmethod
    def get_default_model_dir() -> Path:
        """Returns the default directory for Parakeet TDT models."""
        app_data = os.environ.get("APPDATA")
        if not app_data:
            app_data = str(Path.home() / "AppData" / "Roaming")
        return Path(app_data) / "LocalCoach" / "models" / "parakeet-tdt-0.6b"

    def _find_model_files(self) -> Tuple[Optional[Path], Optional[Path], Optional[Path], Optional[Path]]:
        """Search for encoder, decoder, joiner, and tokens files in model_dir and subdirectories."""
        search_dirs = [self.model_dir]
        if self.model_dir.parent.is_dir():
            try:
                for sub in self.model_dir.parent.iterdir():
                    if sub.is_dir() and "parakeet" in sub.name.lower() and sub not in search_dirs:
                        search_dirs.append(sub)
            except OSError:
                pass

        for directory in search_dirs:
            if not directory.is_dir():
                continue

            encoder = None
            decoder = None
            joiner = None
            tokens = None

            try:
                for file_path in directory.rglob("*"):
                    if not file_path.is_file():
                        continue
                    name_lower = file_path.name.lower()
                    if "encoder" in name_lower and file_path.suffix == ".onnx":
                        encoder = file_path
                    elif "decoder" in name_lower and file_path.suffix == ".onnx":
                        decoder = file_path
                    elif "joiner" in name_lower and file_path.suffix == ".onnx":
                        joiner = file_path
                    elif name_lower.startswith("tokens") and file_path.suffix == ".txt":
                        tokens = file_path
            except OSError:
                continue

            if encoder and decoder and joiner and tokens:
                return encoder, decoder, joiner, tokens

        return None, None, None, None

    def is_available(self) -> bool:
        """Check if sherpa-onnx is importable and model files exist."""
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError:
            return False

        encoder, decoder, joiner, tokens = self._find_model_files()
        return all(p is not None and p.is_file() for p in [encoder, decoder, joiner, tokens])

    def _load_model(self) -> None:
        """Lazy load sherpa-onnx OfflineRecognizer."""
        if self._recognizer is not None:
            return

        try:
            import sherpa_onnx
        except ImportError as e:
            raise RuntimeError(
                "sherpa-onnx is not installed. Install it with: pip install sherpa-onnx"
            ) from e

        encoder, decoder, joiner, tokens = self._find_model_files()
        if not (encoder and decoder and joiner and tokens):
            raise FileNotFoundError(
                f"Parakeet TDT model files (encoder, decoder, joiner, tokens) not found in {self.model_dir}"
            )

        if self.use_gpu:
            setup_cuda_dlls()

        provider = "cuda" if self.use_gpu else "cpu"
        logger.info(
            "Loading Parakeet TDT from %s (provider=%s)...",
            self.model_dir,
            provider,
        )

        try:
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                tokens=str(tokens),
                num_threads=4,
                sample_rate=16000,
                feature_dim=80,
                provider=provider,
                model_type="nemo_transducer",
            )
            logger.info("Parakeet TDT recognizer loaded successfully.")
        except Exception as e:
            logger.error("Failed to load Parakeet TDT recognizer: %s", e)
            if self.use_gpu:
                logger.info("Retrying Parakeet TDT on CPU...")
                self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=str(encoder),
                    decoder=str(decoder),
                    joiner=str(joiner),
                    tokens=str(tokens),
                    num_threads=4,
                    sample_rate=16000,
                    feature_dim=80,
                    provider="cpu",
                    model_type="nemo_transducer",
                )
            else:
                raise

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        initial_prompt: str = "",
        language: str = "en",
        is_partial: bool = False,
    ) -> TranscriptionResult:
        """Transcribe an audio buffer into text using Parakeet TDT."""
        if len(audio) == 0:
            return TranscriptionResult(
                text="",
                language=language,
                duration=0.0,
                processing_time=0.0,
                is_partial=is_partial,
            )

        # Convert to float32 mono [-1.0, 1.0]
        proc_audio = audio
        if proc_audio.ndim > 1:
            proc_audio = np.mean(proc_audio, axis=-1)

        if np.issubdtype(proc_audio.dtype, np.integer):
            proc_audio = proc_audio.astype(np.float32) / 32768.0
        elif proc_audio.dtype != np.float32:
            proc_audio = proc_audio.astype(np.float32)

        if sample_rate != 16000:
            proc_audio = _resample_audio(proc_audio, sample_rate, 16000)

        duration = float(len(proc_audio)) / 16000.0

        self._load_model()

        start_time = time.perf_counter()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, proc_audio)
        self._recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        proc_time = time.perf_counter() - start_time

        return TranscriptionResult(
            text=text,
            language="en",
            duration=duration,
            processing_time=proc_time,
            is_partial=is_partial,
        )

    def name(self) -> str:
        """Return backend identifier."""
        return "parakeet-tdt-0.6b"

    def unload(self) -> None:
        """Release recognizer and memory."""
        if self._recognizer is not None:
            del self._recognizer
            self._recognizer = None
            gc.collect()
            logger.info("Unloaded Parakeet TDT recognizer")
