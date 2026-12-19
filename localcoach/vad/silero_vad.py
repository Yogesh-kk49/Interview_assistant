# Copyright (c) 2026 YK Product. All rights reserved.
"""Silero VAD wrapper and speech segmenter for LocalCoach."""

import logging
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Constants
DEFAULT_SAMPLE_RATE: int = 16000
DEFAULT_WINDOW_SIZE: int = 512
DEFAULT_THRESHOLD: float = 0.50   # Raised from 0.35: filters noise/background, only real speech
DEFAULT_ENDPOINT_PAUSE: float = 0.85
FRAGMENT_MERGE_WINDOW: float = 2.5
PARTIAL_INTERVAL_SECONDS: float = 0.7
SILERO_VAD_URL: str = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"


class SileroVAD:
    """Silero VAD ONNX wrapper for real-time voice activity detection."""

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        window_size: int = DEFAULT_WINDOW_SIZE,
        model_path: Optional[str | Path] = None,
    ) -> None:
        self.threshold: float = float(threshold)
        self.sample_rate: int = int(sample_rate)
        self.window_size: int = int(window_size)
        self.model_path: Path = Path(model_path) if model_path else self.get_default_model_path()

        # Model format detection (updated in _get_session once model loads)
        self._model_format: str = "v5"       # "v5" (joint state), "v4" (h+c), "legacy"
        self._dynamic_length: bool = False   # Silero VAD requires exact window_size (512 samples)
        self._state_dim: int = 128           # full state dimension (128 for v5, 64 for v4)

        # State tensors
        self._state: np.ndarray = np.zeros((2, 1, 128), dtype=np.float32)
        self._context: np.ndarray = np.zeros((1, 64), dtype=np.float32)
        self._h: np.ndarray = np.zeros((2, 1, 64), dtype=np.float32)
        self._c: np.ndarray = np.zeros((2, 1, 64), dtype=np.float32)
        self._session = None

    @staticmethod
    def get_default_model_path() -> Path:
        """Returns the default path for the Silero VAD model, checking local packages first."""
        # 1. Check workspace local models
        ws_model = Path.cwd() / ".localcoach" / "models" / "silero_vad.onnx"
        if ws_model.is_file() and ws_model.stat().st_size > 0:
            return ws_model

        # 2. Check installed silero_vad package
        try:
            import silero_vad
            pkg_model = Path(silero_vad.__file__).parent / "data" / "silero_vad.onnx"
            if pkg_model.is_file() and pkg_model.stat().st_size > 0:
                return pkg_model
        except Exception:
            pass

        # 3. Check AppData models
        from localcoach.constants import get_app_data_dir
        app_model = get_app_data_dir() / "models" / "silero_vad.onnx"
        if app_model.is_file() and app_model.stat().st_size > 0:
            return app_model

        return ws_model

    def _ensure_model_exists(self) -> Path:
        """Ensures the Silero VAD ONNX model exists, copying from package or downloading if needed."""
        if self.model_path.is_file() and self.model_path.stat().st_size > 0:
            return self.model_path

        # Check installed silero_vad package first before downloading
        try:
            import silero_vad
            pkg_model = Path(silero_vad.__file__).parent / "data" / "silero_vad.onnx"
            if pkg_model.is_file() and pkg_model.stat().st_size > 0:
                self.model_path = pkg_model
                return self.model_path
        except Exception:
            pass

        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            self.model_path = Path.cwd() / ".localcoach" / "models" / "silero_vad.onnx"
            self.model_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Downloading Silero VAD ONNX model to %s...", self.model_path)
        temp_path = self.model_path.with_suffix(".tmp")
        try:
            req = urllib.request.Request(
                SILERO_VAD_URL,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LocalCoach/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as response, open(temp_path, "wb") as out_file:
                chunk_size = 64 * 1024
                while True:
                    data = response.read(chunk_size)
                    if not data:
                        break
                    out_file.write(data)
            temp_path.replace(self.model_path)
            logger.info("Silero VAD model downloaded successfully to %s", self.model_path)
        except Exception as e:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            logger.error("Failed to download Silero VAD ONNX model: %s", e)
            raise RuntimeError(
                f"Failed to download Silero VAD ONNX model from {SILERO_VAD_URL}: {e}"
            ) from e

        return self.model_path

    def _get_session(self):
        """Initializes and returns the onnxruntime InferenceSession and detects model format."""
        if self._session is None:
            import onnxruntime as ort

            model_file = self._ensure_model_exists()
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.log_severity_level = 3  # Warnings and errors only
            providers = ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(model_file), sess_options=opts, providers=providers)

            # Auto-detect model format
            input_names = [i.name for i in self._session.get_inputs()]
            output_names = [o.name for o in self._session.get_outputs()]

            if "state" in input_names:
                # Silero v5+: single joint state tensor [2, batch, 128]
                self._model_format = "v5"
                state_meta = next(i for i in self._session.get_inputs() if i.name == "state")
                raw_dim = state_meta.shape[2] if len(state_meta.shape) >= 3 else 128
                state_dim = int(raw_dim) if isinstance(raw_dim, int) else 128
                self._state_dim = state_dim
                self._state = np.zeros((2, 1, state_dim), dtype=np.float32)
                self._context = np.zeros((1, 64), dtype=np.float32)
                self._h = self._state[:, :, :64]
                self._c = self._state[:, :, 64:]
                self._state_out_name = output_names[1] if len(output_names) > 1 else "stateN"
            elif "h" in input_names and "c" in input_names:
                # Silero v4: separate h, c tensors [2, 1, 64]
                self._model_format = "v4"
                self._state_dim = 64
                self._state = None
            else:
                self._model_format = "legacy"
                self._state_dim = 64
                self._state = None

            # Silero VAD strictly requires window_size samples (512 @ 16kHz)
            self._dynamic_length = False
            self.window_size = DEFAULT_WINDOW_SIZE

            logger.debug("Silero VAD model loaded: format=%s, window_size=%d, state_dim=%d",
                         self._model_format, self.window_size, self._state_dim)
        return self._session

    def reset(self) -> None:
        """Reset internal LSTM state."""
        if getattr(self, "_model_format", "v5") == "v5":
            self._state = np.zeros((2, 1, getattr(self, "_state_dim", 128)), dtype=np.float32)
            self._context = np.zeros((1, 64), dtype=np.float32)
            self._h = self._state[:, :, :64]
            self._c = self._state[:, :, 64:]
        else:
            dim = getattr(self, "_state_dim", 64)
            self._h = np.zeros((2, 1, dim), dtype=np.float32)
            self._c = np.zeros((2, 1, dim), dtype=np.float32)

    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        """Returns True if speech is detected. Chunk must be window_size samples."""
        prob = self.get_speech_probability(audio_chunk)
        return prob >= self.threshold

    def get_speech_probability(self, audio_chunk: np.ndarray) -> float:
        """Calculates the probability that the audio chunk contains speech."""
        chunk = audio_chunk
        if chunk.dtype != np.float32:
            if np.issubdtype(chunk.dtype, np.integer):
                chunk = chunk.astype(np.float32) / 32768.0
            else:
                chunk = chunk.astype(np.float32)

        if chunk.ndim == 1:
            session = self._get_session()
            if len(chunk) != self.window_size:
                raise ValueError(
                    f"audio_chunk must have exactly {self.window_size} samples, got {len(chunk)}"
                )
            chunk = np.expand_dims(chunk, axis=0)
        elif chunk.ndim == 2:
            session = self._get_session()
            if chunk.shape[1] != self.window_size:
                raise ValueError(
                    f"audio_chunk shape must be (1, {self.window_size}), got {chunk.shape}"
                )
        else:
            raise ValueError(f"Unsupported audio_chunk ndim: {chunk.ndim}")

        session = self._get_session()
        input_names = [inp.name for inp in session.get_inputs()]

        # Prepare sample rate parameter
        sr_meta = next((inp for inp in session.get_inputs() if inp.name == "sr"), None)
        if sr_meta is not None and len(sr_meta.shape) == 0:
            sr_tensor = np.array(self.sample_rate, dtype=np.int64)
        else:
            sr_tensor = np.array([self.sample_rate], dtype=np.int64)

        if self._model_format == "v5":
            # Silero v5 requires prepending 64-sample context -> input shape is (1, 576)
            context_size = 64 if self.sample_rate == 16000 else 32
            if not hasattr(self, "_context") or self._context.shape[-1] != context_size:
                self._context = np.zeros((1, context_size), dtype=np.float32)

            x = np.concatenate([self._context, chunk], axis=-1)
            ort_inputs = {"input": x, "state": self._state, "sr": sr_tensor}
            if "sr" not in input_names:
                ort_inputs.pop("sr")
            outputs = session.run(None, ort_inputs)
            prob_raw = outputs[0]
            new_state = np.ascontiguousarray(outputs[1], dtype=np.float32)
            if new_state.shape != (2, 1, self._state_dim):
                new_state = new_state.reshape(2, 1, self._state_dim)
            self._state = new_state
            self._context = x[:, -context_size:]
            self._h = self._state[:, :, :64]
            self._c = self._state[:, :, 64:]
        elif self._model_format == "v4":
            ort_inputs = {"input": chunk, "h": self._h, "c": self._c}
            if "sr" in input_names:
                ort_inputs["sr"] = sr_tensor
            outputs = session.run(None, ort_inputs)
            prob_raw = outputs[0]
            self._h = outputs[1]
            self._c = outputs[2]
        else:
            ort_inputs = {"input": chunk}
            if "sr" in input_names:
                ort_inputs["sr"] = sr_tensor
            outputs = session.run(None, ort_inputs)
            prob_raw = outputs[0]

        if prob_raw.ndim >= 2:
            prob = float(prob_raw[0][0])
        elif prob_raw.ndim == 1:
            prob = float(prob_raw[0])
        else:
            prob = float(prob_raw)

        return prob


class SpeechSegmenter:
    """Segments continuous audio into speech segments using SileroVAD."""

    def __init__(
        self,
        vad: SileroVAD,
        endpoint_pause: float = DEFAULT_ENDPOINT_PAUSE,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        on_segment: Optional[Callable[[np.ndarray], None]] = None,
        on_partial: Optional[Callable[[np.ndarray], None]] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.vad = vad
        self._endpoint_pause: float = float(endpoint_pause)
        self.sample_rate: int = int(sample_rate)
        self.on_segment: Optional[Callable[[np.ndarray], None]] = on_segment
        self.on_partial: Optional[Callable[[np.ndarray], None]] = on_partial
        self.clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self.fragment_merge_window: float = FRAGMENT_MERGE_WINDOW
        self.partial_interval: float = PARTIAL_INTERVAL_SECONDS

        # Input buffer to handle arbitrary incoming chunk sizes (e.g. 480 vs 512 samples)
        self._input_buffer: np.ndarray = np.empty(0, dtype=np.float32)

        # State tracking
        self._is_speech_active: bool = False
        self._speech_chunks: list[np.ndarray] = []
        self._speech_start_time: Optional[float] = None
        self._last_speech_time: Optional[float] = None
        self._silence_start_time: Optional[float] = None
        self._last_partial_time: Optional[float] = None
        self._last_segment: Optional[np.ndarray] = None
        self._last_segment_end_time: Optional[float] = None

    @property
    def endpoint_pause(self) -> float:
        return self._endpoint_pause

    @endpoint_pause.setter
    def endpoint_pause(self, value: float) -> None:
        self._endpoint_pause = float(value)

    def feed(self, audio_chunk: np.ndarray, timestamp: Optional[float] = None) -> None:
        """Feed an audio chunk to the segmenter."""
        if len(audio_chunk) == 0:
            return

        chunk = audio_chunk
        if chunk.ndim > 1:
            chunk = chunk.flatten()
        if chunk.dtype != np.float32:
            if np.issubdtype(chunk.dtype, np.integer):
                chunk = chunk.astype(np.float32) / 32768.0
            else:
                chunk = chunk.astype(np.float32)

        now = timestamp if timestamp is not None else self.clock()

        # Accumulate incoming audio and process in fixed window_size frames (512 samples)
        if len(self._input_buffer) == 0:
            self._input_buffer = chunk
        else:
            self._input_buffer = np.concatenate([self._input_buffer, chunk])

        window_size = getattr(self.vad, "window_size", 512) or 512

        while len(self._input_buffer) >= window_size:
            window = self._input_buffer[:window_size]
            self._input_buffer = self._input_buffer[window_size:]
            self._process_vad_window(window, now)

    def _process_vad_window(self, window: np.ndarray, now: float) -> None:
        """Process a single VAD window (called per-frame or per-chunk)."""
        is_speech = bool(self.vad.is_speech(window))

        if is_speech:
            if not self._is_speech_active:
                # Transition from silence to speech
                self._is_speech_active = True
                self._speech_start_time = now
                self._last_partial_time = now
                self._silence_start_time = None

                # Always start a fresh segment for new speech
                self._speech_chunks = []
                self._last_segment = None
                self._last_segment_end_time = None
            else:
                self._silence_start_time = None

            self._speech_chunks.append(window)
            self._last_speech_time = now

            # Partial callback: emit current buffer every ~700ms during speech
            if self.on_partial is not None and self._last_partial_time is not None:
                if (now - self._last_partial_time) >= self.partial_interval:
                    current_audio = np.concatenate(self._speech_chunks)
                    self.on_partial(current_audio)
                    self._last_partial_time = now

        else:
            if self._is_speech_active:
                self._speech_chunks.append(window)
                if self._silence_start_time is None:
                    self._silence_start_time = now

                silence_duration = now - self._silence_start_time
                if silence_duration >= self.endpoint_pause:
                    self._finalize_segment(now)

    def check_timeout(self) -> None:
        """Check wall-clock silence timeout to handle packet gaps / silence."""
        if not self._is_speech_active:
            return

        now = self.clock()
        silence_start = (
            self._silence_start_time
            if self._silence_start_time is not None
            else self._last_speech_time
        )
        if silence_start is not None:
            if (now - silence_start) >= self.endpoint_pause:
                self._finalize_segment(now)

    def _finalize_segment(self, now: float) -> None:
        """Emit a completed speech segment and update state."""
        if not self._is_speech_active or not self._speech_chunks:
            return

        if len(self._input_buffer) > 0:
            self._speech_chunks.append(self._input_buffer)
            self._input_buffer = np.empty(0, dtype=np.float32)

        segment_audio = np.concatenate(self._speech_chunks)
        self._is_speech_active = False
        self._speech_chunks = []
        self._silence_start_time = None
        self._speech_start_time = None
        self._last_speech_time = None
        self._last_partial_time = None

        self._last_segment = segment_audio
        self._last_segment_end_time = now

        if self.on_segment is not None:
            self.on_segment(segment_audio)

    def reset(self) -> None:
        """Reset all segmenter state, buffers, and the underlying VAD."""
        self._is_speech_active = False
        self._speech_chunks.clear()
        self._input_buffer = np.empty(0, dtype=np.float32)
        self._speech_start_time = None
        self._last_speech_time = None
        self._silence_start_time = None
        self._last_partial_time = None
        self._last_segment = None
        self._last_segment_end_time = None
        if hasattr(self.vad, "reset"):
            self.vad.reset()
