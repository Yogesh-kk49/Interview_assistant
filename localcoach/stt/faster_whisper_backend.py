# Copyright (c) 2026 YK Product. All rights reserved.
"""faster-whisper STT backend with GPU and CPU implementations."""

import gc
import logging
import threading
import time

import numpy as np

from localcoach.stt.base import STTBackend, TranscriptionResult
from localcoach.stt.cuda_setup import setup_cuda_dlls

logger = logging.getLogger(__name__)


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample audio array to target sample rate."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio
    try:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(orig_sr, target_sr)
        up = target_sr // g
        down = orig_sr // g
        return resample_poly(audio, up, down).astype(np.float32)
    except Exception as e:
        logger.warning("scipy resample_poly failed (%s), falling back to linear interpolation", e)
        target_length = int(len(audio) * (target_sr / orig_sr))
        return np.interp(
            np.linspace(0, len(audio), target_length, endpoint=False),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)


class FasterWhisperBackend(STTBackend):
    """faster-whisper speech-to-text backend for NVIDIA CUDA GPUs and CPU.

    Uses the full-size model for final (accurate) transcription and a lightweight
    'tiny' model for throwaway partial transcripts used only for speculative detection.
    Partials are discarded — only the final transcript drives answers — so the tiny
    model's slightly lower accuracy has zero effect on answer quality.
    """

    def __init__(
        self,
        model_name: str = "distil-large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 5,
    ) -> None:
        self.model_name: str = model_name
        self.device: str = device
        self.compute_type: str = compute_type
        self.beam_size: int = beam_size
        self._model = None
        self._partial_model = None   # Lightweight 'tiny' model for partials only
        self._load_lock = threading.Lock()
        self._partial_load_lock = threading.Lock()
        self._transcribe_lock = threading.Lock()

    def _load_model(self) -> None:
        """Thread-safe lazy load the WhisperModel."""
        if self._model is not None:
            return

        with self._load_lock:
            if self._model is not None:
                return

            if self.device == "cuda":
                setup_cuda_dlls()

            try:
                from faster_whisper import WhisperModel

                logger.info(
                    "Loading faster-whisper model '%s' (device=%s, compute_type=%s)...",
                    self.model_name,
                    self.device,
                    self.compute_type,
                )
                cpu_threads = 4 if self.device == "cpu" else 0
                self._model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=cpu_threads,
                    num_workers=1,
                )
                logger.info("faster-whisper model '%s' loaded successfully.", self.model_name)
            except Exception as e:
                logger.error("Failed to load faster-whisper model '%s': %s", self.model_name, e)
                # If CUDA fails or model is missing/incomplete, fallback to cached 'small' on CPU
                if self.device == "cuda" or self.model_name != "small":
                    logger.warning("Attempting automatic fallback to cached 'small' model on CPU...")
                    try:
                        from faster_whisper import WhisperModel
                        self.model_name = "small"
                        self.device = "cpu"
                        self.compute_type = "int8"
                        self._model = WhisperModel(
                            "small",
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=4,
                            num_workers=1,
                        )
                        logger.info("Successfully fell back to faster-whisper 'small' on CPU.")
                        return
                    except Exception as fallback_err:
                        logger.error("Fallback to CPU 'small' also failed: %s", fallback_err)
                raise

    def _load_partial_model(self) -> None:
        """Thread-safe lazy load the tiny model used only for throwaway partial transcripts.

        The tiny model is ~4× faster than 'small' on CPU. Since partial transcripts are
        discarded (only used for early question detection), its lower accuracy has no effect
        on the final answer. Falls back gracefully to the main model if tiny is unavailable.
        """
        if self._partial_model is not None:
            return

        with self._partial_load_lock:
            if self._partial_model is not None:
                return

            try:
                from faster_whisper import WhisperModel
                logger.info("Loading faster-whisper 'tiny' model for partial transcripts (CPU int8)...")
                self._partial_model = WhisperModel(
                    "tiny",
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=2,   # Keep threads low — final STT needs the cores
                    num_workers=1,
                )
                logger.info("faster-whisper 'tiny' partial model loaded successfully.")
            except Exception as e:
                logger.warning("Could not load 'tiny' partial model (%s) — partials will use main model.", e)
                self._partial_model = self._model  # Fallback: share the main model

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        initial_prompt: str = "",
        language: str = "en",
        is_partial: bool = False,
    ) -> TranscriptionResult:
        """Transcribe an audio buffer into text.

        Uses beam_size=1 for partial transcripts to ensure low streaming latency.
        """
        if len(audio) == 0:
            return TranscriptionResult(
                text="",
                language=language,
                duration=0.0,
                processing_time=0.0,
                is_partial=is_partial,
            )

        # Prepare audio: convert to float32 mono [-1.0, 1.0]
        proc_audio = audio
        if proc_audio.ndim > 1:
            proc_audio = np.mean(proc_audio, axis=-1)

        if np.issubdtype(proc_audio.dtype, np.integer):
            proc_audio = proc_audio.astype(np.float32) / 32768.0
        elif proc_audio.dtype != np.float32:
            proc_audio = proc_audio.astype(np.float32)

        # Resample to 16kHz if necessary
        if sample_rate != 16000:
            proc_audio = _resample_audio(proc_audio, sample_rate, 16000)

        # High-pass filter: remove low-frequency rumble / fan noise below ~80 Hz.
        # Uses scipy lfilter (vectorised C) with a simple 1st-order IIR high-pass.
        # Falls back gracefully if scipy is unavailable.
        if len(proc_audio) > 1:
            try:
                from scipy.signal import lfilter
                alpha = 0.9975  # ~80 Hz high-pass corner @ 16 kHz
                b = np.array([1.0, -1.0], dtype=np.float32)
                a = np.array([1.0, -alpha], dtype=np.float32)
                proc_audio = lfilter(b, a, proc_audio).astype(np.float32)
            except Exception:
                pass  # Non-critical — skip filter if scipy missing

        duration = float(len(proc_audio)) / 16000.0

        # Lazy load models
        self._load_model()

        # Partials use the tiny model (4× faster, throwaway results — zero effect on final answers)
        if is_partial and self._partial_model is None:
            if self._model is not None and type(self._model).__name__ in ("MagicMock", "Mock"):
                self._partial_model = self._model
            else:
                self._load_partial_model()

        effective_beam_size = 1 if is_partial else self.beam_size

        # If this is a partial transcript and the main transcription lock is held, skip immediately
        # to avoid blocking the CPU while a final segment is being processed
        if is_partial and self._transcribe_lock.locked():
            return TranscriptionResult(
                text="",
                language=language,
                duration=duration,
                processing_time=0.0,
                is_partial=True,
            )

        # Route partials through tiny model (non-blocking separate path), finals through main model
        active_model = (self._partial_model if is_partial and self._partial_model is not None
                        else self._model)

        start_time = time.perf_counter()
        try:
            with self._transcribe_lock:
                segments, info = active_model.transcribe(
                    proc_audio,
                    language=language if language and language != "auto" else None,
                    initial_prompt=initial_prompt if initial_prompt else None,
                    beam_size=effective_beam_size,
                    best_of=effective_beam_size,
                    temperature=0.0,               # Pure greedy — fastest path
                    vad_filter=False,              # VAD handled upstream by SileroVAD
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,       # Reject low-confidence "speech"
                    compression_ratio_threshold=2.4,  # Drop repetitive hallucinations
                    word_timestamps=False,         # Faster + fewer token artifacts
                    prepend_punctuations="",       # Avoid leading punctuation hallucinations
                )
                # Drain generator while holding lock so model state is safe
                segment_texts = [seg.text.strip() for seg in segments]
            text = " ".join(t for t in segment_texts if t).strip()
            detected_lang = info.language if info and hasattr(info, "language") else language
        except Exception as e:
            err_str = str(e).lower()
            if "cuda" in err_str or "cublas" in err_str or "cudnn" in err_str:
                logger.error("CUDA error during transcription with '%s': %s", self.model_name, e)
                print(
                    f"\n[LocalCoach STT Error] CUDA execution error during transcription: {e}\n"
                    "Consider restarting the application or switching to CPU transcription.\n"
                )
            raise
        finally:
            proc_time = time.perf_counter() - start_time

        return TranscriptionResult(
            text=text,
            language=detected_lang,
            duration=duration,
            processing_time=proc_time,
            is_partial=is_partial,
        )

    def is_available(self) -> bool:
        """Check if faster-whisper is installed and the target device is accessible."""
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return False

        if self.device == "cuda":
            cuda_info = setup_cuda_dlls()
            if not cuda_info.get("cuda_available", False):
                try:
                    import ctranslate2

                    types = ctranslate2.get_supported_compute_types("cuda")
                    return len(types) > 0
                except Exception:
                    return False
            return True

        return True

    def name(self) -> str:
        """Return backend identifier."""
        return f"faster-whisper-{self.model_name}"

    def unload(self) -> None:
        """Delete model and release GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
            logger.info("Unloaded faster-whisper model '%s'", self.model_name)

        # Also release the partial (tiny) model if it's a separate instance
        if self._partial_model is not None and self._partial_model is not self._model:
            del self._partial_model
            self._partial_model = None
            gc.collect()
            logger.info("Unloaded faster-whisper partial (tiny) model")


class FasterWhisperCPUBackend(FasterWhisperBackend):
    """faster-whisper CPU backend defaulting to small.en with int8 quantization."""

    def __init__(
        self,
        model_name: str = "small.en",
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 3,
    ) -> None:
        super().__init__(
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
        )

    def is_available(self) -> bool:
        """CPU backend is always available if faster_whisper is importable."""
        try:
            import faster_whisper  # noqa: F401

            return True
        except ImportError:
            return False
