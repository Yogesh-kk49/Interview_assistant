# Copyright (c) 2026 YK Product. All rights reserved.
"""Main pipeline orchestrator for LocalCoach."""
import logging
import sys
import threading
import time
import uuid
import numpy as np
from typing import Optional

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QObject, Signal, QTimer

from localcoach.config import Config
from localcoach.constants import (
    DEFAULT_OLLAMA_URL, DEFAULT_MODEL, FALLBACK_MODEL,
    DEFAULT_ENDPOINT_PAUSE, SAMPLE_RATE,
    LLM_TEMPERATURE, UI_BATCH_INTERVAL_MS,
    MAX_CONTEXT_TOKENS, HISTORY_PAIRS, LLM_NUM_PREDICT_BY_LENGTH,
)
from localcoach.llm.prompt_templates import build_question_prompt
from localcoach.stt.cleaner import clean_technical_speech

logger = logging.getLogger(__name__)


class PipelineSignals(QObject):
    """Qt signals for pipeline to UI communication."""
    question_detected = Signal(str, str)     # text, type
    answer_token = Signal(str)               # token
    answer_complete = Signal(str)            # full answer
    answer_cleared = Signal()
    status_changed = Signal(str)
    latency_update = Signal(str)
    recording_changed = Signal(bool)
    device_changed = Signal(str)             # notice text
    error = Signal(str)


class Pipeline:
    """Main application pipeline orchestrating audio -> STT -> detection -> LLM.

    Pipeline flow:
    1. Audio capture (WASAPI loopback) -> raw audio chunks
    2. Silero VAD -> speech segments
    3. STT (faster-whisper) -> text
    4. Question detection (rule-based + LLM classifier)
    5. RAG retrieval -> relevant context
    6. Ollama streaming -> answer tokens
    7. UI overlay display
    """

    def __init__(self, config: Config):
        self._config = config
        self._session_id = str(uuid.uuid4())[:8]
        self._is_capturing = False
        self._recording_visible = False
        self._is_paused = False
        self._current_cancel = threading.Event()

        # Signals for UI thread
        self.signals = PipelineSignals()

        # Components (initialized lazily)
        self._audio_capture = None
        self._mic_capture = None
        self._mixer = None
        self._device_manager = None
        self._vad = None
        self._segmenter = None
        self._stt_backend = None
        self._ollama_client = None
        self._question_detector = None
        self._question_segmenter = None
        self._rag = None
        self._db = None
        self._is_initialized = False
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = False

        # State
        self._last_questions: list[tuple[str, str]] = []  # (question, answer) history
        self._last_question_text = ""
        self._last_answer_text = ""
        self._current_answer = ""
        self._answer_length = config.answer_length if hasattr(config, 'answer_length') else 'medium'
        self._speculative_cancel = threading.Event()
        self._speculative_cancel.set()  # Start in "cancelled" state so first set() is a no-op
        self._speculative_result: Optional[str] = None   # Pre-generated answer (if ready)
        self._speculative_question: str = ""             # Question that was pre-generated
        self._speculative_lock = threading.Lock()        # Protects speculative result state
        self._speculative_done_event = threading.Event()
        self._speculative_done_event.set()
        self._generation_lock = threading.Lock()
        self._segmenter_lock = threading.Lock()  # protects segmenter.feed() from concurrent audio sources

        # STT semaphore: only ONE final transcription runs at a time on CPU.
        # Partial STT uses a separate tiny model so it doesn't block this semaphore.
        self._stt_semaphore = threading.Semaphore(1)
        # Throttle partials: track last partial launch time to avoid flooding
        self._last_partial_launch = 0.0
        self._PARTIAL_MIN_GAP = 1.5  # seconds minimum between partial STT calls

        # Timing
        self._speech_end_time = 0.0
        self._stt_start_time = 0.0
        self._detection_start_time = 0.0
        self._llm_start_time = 0.0
        self._first_token_time = 0.0

        # Token batching for UI
        self._pending_tokens: list[str] = []
        self._token_lock = threading.Lock()

        # System message (stable prefix for cache reuse)
        self._system_message = ""
        self._initial_prompt = ""
        self._last_loaded_resume_path = None
        self._last_loaded_jd_path = None
        self._last_loaded_projects_path = None
        self._last_loaded_projects_text = None

        # Dynamic display hotkey
        init_hk = getattr(self._config, 'hotkeys', {}).get('toggle_listening', 'ctrl+shift+space')
        self._toggle_hotkey_str = "Ctrl+Shift+Space"
        self.set_toggle_hotkey(init_hk)

    def set_toggle_hotkey(self, combo: str):
        """Set the active toggle hotkey label for UI status updates."""
        if combo:
            from localcoach.ui.hotkeys import HotkeyManager
            self._toggle_hotkey_str = HotkeyManager.format_hotkey_label(combo)

    def initialize(self):
        """Initialize all pipeline components."""
        logger.info("Initializing pipeline...")
        self.signals.status_changed.emit("Initializing...")

        try:
            self._init_database()
            self._init_device_manager()
            self._init_vad()
            self._init_stt()
            self._init_ollama()
            self._init_detection()
            self._init_rag()
            self._prime_model()
            self._is_initialized = True

            self.signals.status_changed.emit(f"Ready - Press {self._toggle_hotkey_str} to start")
            logger.info("Pipeline initialized successfully")
        except Exception as e:
            logger.error(f"Pipeline initialization failed: {e}", exc_info=True)
            self.signals.error.emit("Initialization failed — check localcoach.log for details.")
            self.signals.status_changed.emit("Init error — check logs")

    def _init_database(self):
        """Initialize session database."""
        from localcoach.history.database import SessionDB
        self._db = SessionDB()
        logger.info("Session database initialized")

    def _init_device_manager(self):
        """Initialize audio device manager."""
        from localcoach.audio.device_manager import DeviceManager
        self._device_manager = DeviceManager()

        # Start device change monitoring
        self._device_manager.monitor_device_changes(self._on_device_changed)
        logger.info("Device manager initialized")

    def _init_vad(self):
        """Initialize Silero VAD and speech segmenter."""
        from localcoach.vad.silero_vad import SileroVAD, SpeechSegmenter

        self._vad = SileroVAD()
        self._segmenter = SpeechSegmenter(
            vad=self._vad,
            endpoint_pause=getattr(self._config, 'endpoint_pause', DEFAULT_ENDPOINT_PAUSE),
            sample_rate=SAMPLE_RATE,
            on_segment=self._on_speech_segment,
            on_partial=self._on_speech_partial,
        )
        logger.info("Silero VAD initialized")

    def _init_stt(self):
        """Initialize STT backend based on config."""
        stt_backend = getattr(self._config, 'stt_backend', 'faster-whisper-distil-large-v3')
        logger.info(f"Initializing STT backend: {stt_backend}")

        # Setup CUDA DLLs first
        from localcoach.stt.cuda_setup import setup_cuda_dlls
        cuda_info = setup_cuda_dlls()

        if 'parakeet' in stt_backend:
            from localcoach.stt.parakeet_backend import ParakeetBackend
            self._stt_backend = ParakeetBackend(use_gpu=cuda_info.get('cuda_available', False))
            if not self._stt_backend.is_available():
                logger.warning("Parakeet not available, falling back to faster-whisper")
                stt_backend = 'faster-whisper-distil-large-v3'

        if 'faster-whisper' in stt_backend or self._stt_backend is None or not self._stt_backend.is_available():
            from localcoach.stt.faster_whisper_backend import FasterWhisperBackend, FasterWhisperCPUBackend

            cuda_usable = bool(cuda_info.get('cuda_available') and cuda_info.get('cublas_found'))
            if 'small' in stt_backend or not cuda_usable:
                self._stt_backend = FasterWhisperCPUBackend(model_name='small', beam_size=1)
                self.signals.status_changed.emit("⚠ Using CPU STT (small int8)")
                logger.warning("Using CPU STT backend ('small' int8) — CUDA DLLs missing or CPU selected")
            elif 'turbo' in stt_backend:
                self._stt_backend = FasterWhisperBackend(
                    model_name='large-v3-turbo', device='cuda',
                    compute_type='float16', beam_size=5
                )
                self.signals.status_changed.emit("⚡ GPU STT (large-v3-turbo float16)")
                logger.info("Using GPU STT backend ('large-v3-turbo' float16) — CUDA available")
            else:
                self._stt_backend = FasterWhisperBackend(
                    model_name='distil-large-v3', device='cuda',
                    compute_type='float16', beam_size=5
                )
                self.signals.status_changed.emit("⚡ GPU STT (distil-large-v3 float16)")
                logger.info("Using GPU STT backend ('distil-large-v3' float16) — CUDA available")

            # Preload the STT model at startup so first speech is responsive
            try:
                self._stt_backend._load_model()
            except Exception as e:
                logger.warning(f"STT preload failed, will lazy load: {e}")

        logger.info(f"STT backend ready: {self._stt_backend.name()}")

    def _init_ollama(self):
        """Initialize Ollama client, auto-starting server and pulling model if needed."""
        from localcoach.llm.ollama_client import OllamaClient

        self._ollama_client = OllamaClient(
            base_url=getattr(self._config, 'ollama_url', DEFAULT_OLLAMA_URL),
            model=getattr(self._config, 'model', DEFAULT_MODEL),
            fallback_model=getattr(self._config, 'fallback_model', FALLBACK_MODEL),
        )

        # 1. Ensure Ollama server is running (auto-launch if closed)
        if hasattr(self._ollama_client, "ensure_server_running"):
            server_ready = self._ollama_client.ensure_server_running(timeout=15.0)
            if not server_ready:
                msg = "Could not start Ollama automatically. Please open the Ollama app."
                logger.warning(msg)
                self.signals.error.emit(msg)
                self.signals.status_changed.emit("⚠ Ollama offline - start Ollama")
                return

        # 2. Ensure model is available (auto-pull if missing)
        model = getattr(self._config, 'model', DEFAULT_MODEL)
        if hasattr(self._ollama_client, "ensure_model_available"):
            def _on_model_status(status_msg: str):
                self.signals.status_changed.emit(status_msg)

            model_ready = self._ollama_client.ensure_model_available(
                model=model,
                on_status=_on_model_status,
            )
            if not model_ready:
                self.signals.error.emit(
                    f"Model '{model}' not found in Ollama. "
                    f"Run: ollama pull {model}"
                )
        elif not self._ollama_client.check_model(model):
            self.signals.error.emit(
                f"Model '{model}' not found in Ollama. "
                f"Run: ollama pull {model}"
            )

        logger.info("Ollama client initialized")

    def _rebuild_system_message(self):
        """Rebuild the byte-stable system prompt using candidate documents, projects, and answer length."""
        from localcoach.llm.prompt_templates import build_system_message

        resume_path = getattr(self._config, 'resume_path', None)
        jd_path = getattr(self._config, 'jd_path', None)
        projects_path = getattr(self._config, 'projects_path', None)
        projects_paths = getattr(self._config, 'projects_paths', []) or []
        projects_text = getattr(self._config, 'projects_text', "")

        resume_context = ""
        jd_context = ""
        projects_context = ""

        if self._rag and self._rag.resume_text:
            resume_context = self._rag.resume_text[:4500]
        elif resume_path:
            try:
                from localcoach.documents.loaders import load_document
                resume_context = load_document(resume_path)[:4500]
            except Exception as e:
                logger.debug(f"Could not load resume for system prompt: {e}")

        if self._rag and self._rag.jd_text:
            jd_context = self._rag.jd_text[:2000]
        elif jd_path:
            try:
                from localcoach.documents.loaders import load_document
                jd_context = load_document(jd_path)[:2000]
            except Exception as e:
                logger.debug(f"Could not load JD for system prompt: {e}")

        if self._rag and self._rag.projects_text:
            projects_context = self._rag.projects_text[:4500]
        else:
            # Load from all project paths (legacy single + multi-list)
            all_proj_paths = []
            if projects_path and projects_path not in all_proj_paths:
                all_proj_paths.append(projects_path)
            for p in projects_paths:
                if p and p not in all_proj_paths:
                    all_proj_paths.append(p)

            for p in all_proj_paths:
                try:
                    from localcoach.documents.loaders import load_document
                    text = load_document(p)[:4500]
                    projects_context = (projects_context + "\n\n" + text).strip() if projects_context else text
                except Exception as e:
                    logger.debug(f"Could not load projects file '{p}' for system prompt: {e}")

            if projects_text and projects_text.strip():
                if projects_context:
                    projects_context += "\n\n" + projects_text.strip()
                else:
                    projects_context = projects_text.strip()

        self._system_message = build_system_message(
            resume_context=resume_context,
            jd_context=jd_context,
            answer_length=self._answer_length,
            projects_context=projects_context,
        )
        logger.info(
            f"System message rebuilt (length={self._answer_length}, "
            f"has_resume={bool(resume_context)} ({len(resume_context)} chars), "
            f"has_projects={bool(projects_context)} ({len(projects_context)} chars))"
        )

    def _init_rag(self):
        """Initialize RAG system and load documents."""
        from localcoach.llm.rag import DocumentRAG

        self._rag = DocumentRAG(ollama_client=self._ollama_client)

        resume_path = getattr(self._config, 'resume_path', None)
        jd_path = getattr(self._config, 'jd_path', None)
        projects_path = getattr(self._config, 'projects_path', None)
        projects_paths = getattr(self._config, 'projects_paths', []) or []
        projects_text = getattr(self._config, 'projects_text', "")

        self._last_loaded_resume_path = resume_path
        self._last_loaded_jd_path = jd_path
        self._last_loaded_projects_path = projects_path
        self._last_loaded_projects_text = projects_text

        if resume_path or jd_path or projects_path or projects_paths or projects_text:
            try:
                self._rag.load_documents(
                    resume_path=resume_path,
                    jd_path=jd_path,
                    projects_path=projects_path,
                    projects_paths=projects_paths,
                    projects_text=projects_text,
                )
                self._rag.build_index()
                logger.info("Documents and projects loaded and indexed")
            except Exception as e:
                logger.warning(f"Failed to load documents: {e}", exc_info=True)
                self.signals.error.emit("Could not load selected documents — check Settings paths.")

        # Build stable system message with candidate background & target length
        self._rebuild_system_message()

        # Build initial prompt for STT with technical programming vocabulary
        from localcoach.stt.cleaner import BASE_TECH_INITIAL_PROMPT
        terms = self._rag.get_technical_terms()
        custom_terms = getattr(self._config, 'initial_prompt_terms', [])
        all_terms = [t for t in (terms + custom_terms) if t]
        if all_terms:
            top_kw = ", ".join(all_terms[:12])
            self._initial_prompt = f"{BASE_TECH_INITIAL_PROMPT} Additional candidate focus: {top_kw}."
        else:
            self._initial_prompt = BASE_TECH_INITIAL_PROMPT
        logger.info(f"Initial prompt: {self._initial_prompt}")

    def _init_detection(self):
        """Initialize question detection."""
        from localcoach.detection.question_detector import QuestionDetector
        from localcoach.detection.segmenter import QuestionSegmenter

        self._question_detector = QuestionDetector(ollama_client=self._ollama_client)
        self._question_segmenter = QuestionSegmenter()
        logger.info("Question detection initialized")

    def _prime_model(self):
        """Prime the LLM model at startup for faster first response."""
        try:
            messages = [{"role": "system", "content": self._system_message}]
            self._ollama_client.prime_model(messages)
            logger.info("Model primed and cached")
        except Exception as e:
            logger.warning(f"Model priming failed: {e}")

    # --- Audio callbacks ---

    # Software gain applied to mic input to compensate for quiet microphones.
    MIC_GAIN: float = 4.0

    def _on_audio_chunk(self, audio_chunk: np.ndarray, timestamp: float):
        """Called for each audio chunk from loopback capture."""
        if self._is_paused:
            return
        try:
            with self._segmenter_lock:
                self._segmenter.feed(audio_chunk, timestamp)
        except Exception as e:
            logger.error(f"Error feeding audio to segmenter: {e}")

    def _on_mic_chunk(self, audio_chunk: np.ndarray, timestamp: float):
        """Called for each mic chunk — applies gain and feeds to segmenter."""
        if self._is_paused:
            return
        try:
            boosted = np.clip(audio_chunk * self.MIC_GAIN, -1.0, 1.0)
            with self._segmenter_lock:
                self._segmenter.feed(boosted, timestamp)
        except Exception as e:
            logger.error(f"Error feeding mic audio to segmenter: {e}")

    def _on_speech_segment(self, audio: np.ndarray):
        """Called when a complete speech segment is detected."""
        self._speech_end_time = time.monotonic()
        self.signals.status_changed.emit("Transcribing...")

        # Run STT in background thread — semaphore ensures only one runs at a time
        threading.Thread(
            target=self._process_segment,
            args=(audio,),
            daemon=True,
            name="STT-Worker",
        ).start()

    def _on_speech_partial(self, audio: np.ndarray):
        """Called during speech for speculative processing.

        Uses a lightweight 'tiny' Whisper model for fast partial transcription,
        then immediately starts LLM generation if a question is detected.
        The speculative result is cached and re-used by _handle_detected_text
        if the final STT question matches, eliminating the LLM wait entirely.
        """
        now = time.monotonic()
        if now - self._last_partial_launch < self._PARTIAL_MIN_GAP:
            return
        # Don't launch a partial if the main STT semaphore is unavailable
        # (a final segment is being processed — no point starting speculative)
        if not self._stt_semaphore._value:
            return
        self._last_partial_launch = now
        self.signals.status_changed.emit("Hearing speech...")
        threading.Thread(
            target=self._process_partial,
            args=(audio,),
            daemon=True,
            name="Partial-Worker",
        ).start()

    def _process_segment(self, audio: np.ndarray):
        """Process a complete speech segment (STT -> detection -> answer)."""
        if not self._stt_semaphore.acquire(blocking=False):
            logger.info("STT already in progress, dropping concurrent segment")
            return

        endpoint_wait_ms = 0.0
        stt_time_ms = 0.0

        try:
            # STT
            self._stt_start_time = time.monotonic()
            endpoint_wait_ms = (self._stt_start_time - self._speech_end_time) * 1000

            # Guard: skip audio that is too short or too quiet — Whisper will hallucinate
            duration_s = len(audio) / SAMPLE_RATE
            peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
            if duration_s < 0.4 or peak < 1e-4:
                self.signals.status_changed.emit("Listening...")
                return

            # Peak normalize segment so STT receives clean, full dynamic range without distortion
            norm_audio = audio / peak * 0.95

            result = self._stt_backend.transcribe(
                norm_audio, sample_rate=SAMPLE_RATE,
                initial_prompt=self._initial_prompt,
                language='en'
            )
            stt_time_ms = result.processing_time * 1000

            raw_text = result.text.strip()
            text = clean_technical_speech(raw_text)
            if not text:
                self.signals.status_changed.emit("Listening...")
                return

            logger.info(f"STT: {text}")

            if self._question_detector is None or self._question_segmenter is None:
                logger.warning("Question detector/segmenter not ready, skipping segment")
                self.signals.status_changed.emit("Listening (initializing)...")
                return

            # Check if this text is already a complete question or feed to segmenter
            quick_detect = self._question_detector.detect(text, speaker="interviewer")
            if quick_detect and (text.endswith("?") or quick_detect.get('confidence', 0) >= 0.75):
                # Detected a clear question: flush old non-question buffer and use this clean question immediately
                self._question_segmenter.flush()
                merged = text
            else:
                merged = self._question_segmenter.feed(text, time.monotonic())

            if merged is None:
                # Still accumulating fragments
                self.signals.status_changed.emit("Listening...")
                return

            self._handle_detected_text(merged, endpoint_wait_ms, stt_time_ms)

        except Exception as e:
            logger.error(f"Segment processing error: {e}", exc_info=True)
            self.signals.status_changed.emit("Listening...")
        finally:
            self._stt_semaphore.release()

    def _handle_detected_text(self, text: str, endpoint_wait_ms: float = 0.0, stt_time_ms: float = 0.0):
        """Process assembled text through question detection and trigger answering."""
        try:
            if self._question_detector is None:
                logger.warning("Question detector not ready, cannot handle detected text.")
                return

            self._detection_start_time = time.monotonic()
            detection = self._question_detector.detect(text, speaker="interviewer")
            detection_time_ms = (time.monotonic() - self._detection_start_time) * 1000

            if detection is None:
                self.signals.status_changed.emit("Listening...")
                return

            question_text = detection['text']
            question_type = detection['type']

            logger.info(f"Question detected [{question_type}]: {question_text}")

            # Cancel any in-flight answer
            self._current_cancel.set()
            self._current_cancel = threading.Event()

            # Update UI
            self.signals.question_detected.emit(question_text, question_type)
            self.signals.answer_cleared.emit()
            self.signals.status_changed.emit(f"Answering [{question_type}]...")

            # Generate answer
            self._generate_answer(
                question_text, question_type,
                endpoint_wait_ms, stt_time_ms, detection_time_ms
            )
        except Exception as e:
            logger.error(f"Error handling detected text: {e}", exc_info=True)
            self.signals.status_changed.emit("Listening...")

    @staticmethod
    def _is_question_match(q1: str, q2: str) -> bool:
        """Check if two question strings refer to the same question.

        Requires strong parity: both must be substantially similar in length
        and content. Prefix fragments (e.g. 'tell me about' vs 'tell me about yourself')
        are strictly rejected.
        """
        if not q1 or not q2:
            return False
        # Normalize hyphens/underscores to spaces so e.g. object-oriented == object oriented
        c1 = q1.lower().replace("-", " ").replace("_", " ")
        c2 = q2.lower().replace("-", " ").replace("_", " ")
        s1 = " ".join("".join(ch for ch in c1 if ch.isalnum() or ch.isspace()).split())
        s2 = " ".join("".join(ch for ch in c2 if ch.isalnum() or ch.isspace()).split())
        if s1 == s2:
            return True
        # Both must have substantial length
        if len(s1) < 12 or len(s2) < 12:
            return False
        # Lengths must be close (never match an incomplete prefix)
        if abs(len(s1) - len(s2)) > 8:
            return False
        w1 = s1.split()
        w2 = s2.split()
        if abs(len(w1) - len(w2)) > 1:
            return False
        set1, set2 = set(w1), set(w2)
        overlap = len(set1 & set2)
        return overlap >= max(len(set1), len(set2)) * 0.80

    def _process_partial(self, audio: np.ndarray):
        """Process a partial speech segment for speculative answering.

        Uses the tiny model for low-latency partial transcription. If a complete
        question is detected with high confidence, starts LLM generation in the
        background while the speaker is still finishing their sentence.
        """
        try:
            peak = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
            if peak < 1e-4:
                return
            norm_audio = audio / peak * 0.95

            result = self._stt_backend.transcribe(
                norm_audio, sample_rate=SAMPLE_RATE,
                initial_prompt=self._initial_prompt,
                language='en',
                is_partial=True,
            )
            text = clean_technical_speech(result.text.strip())
            if not text or len(text) < 12:
                return

            # Must have at least 4 words
            words = text.split()
            if len(words) < 4:
                return

            # Never speculate on fragments ending in ellipsis, dashes, or dangling prepositions/conjunctions
            trailing = words[-1].lower().rstrip(".?!,")
            dangling_words = {
                "about", "your", "a", "an", "the", "to", "of", "in", "on", "for",
                "with", "and", "or", "is", "are", "do", "does", "what", "how", "why",
            }
            if text.endswith("...") or text.endswith("..") or text.endswith("-") or trailing in dangling_words:
                return

            detection = self._question_detector.detect(text, speaker="interviewer")
            if not detection or detection.get('confidence', 0) < 0.75:
                return

            question_text = detection['text']
            question_type = detection['type']

            # Cancel any previous speculative generation
            self._speculative_cancel.set()
            spec_cancel = threading.Event()
            self._speculative_cancel = spec_cancel
            self._speculative_done_event.clear()

            with self._speculative_lock:
                self._speculative_result = None
                self._speculative_question = question_text

            logger.info(f"Speculative pre-generation started for: {question_text[:50]}...")

            threading.Thread(
                target=self._run_speculative_generation,
                args=(question_text, question_type, spec_cancel),
                daemon=True,
                name="Speculative-LLM",
            ).start()
        except Exception:
            pass  # Partials are best-effort

    def _run_speculative_generation(self, question: str, question_type: str,
                                    cancel_event: threading.Event) -> None:
        """Run an LLM generation speculatively in background."""
        try:
            retrieved_chunks = []
            if self._rag:
                try:
                    context = self._rag.get_relevant_context(
                        question, max_tokens=MAX_CONTEXT_TOKENS
                    )
                    if context:
                        retrieved_chunks = [context]
                except Exception:
                    pass

            messages = [{"role": "system", "content": self._system_message}]
            for q, a in self._last_questions[-HISTORY_PAIRS:]:
                messages.append({"role": "user", "content": q})
                messages.append({"role": "assistant", "content": a})

            question_messages = build_question_prompt(
                question=question,
                question_type=question_type,
                history=[],
                retrieved_chunks=retrieved_chunks,
                answer_length=self._answer_length,
            )
            messages.extend(question_messages)

            num_predict = LLM_NUM_PREDICT_BY_LENGTH.get(self._answer_length, 320)

            result = self._ollama_client.chat_stream(
                messages=messages,
                num_predict=num_predict,
                temperature=LLM_TEMPERATURE,
                on_token=None,
                cancel_event=cancel_event,
            )

            if cancel_event.is_set():
                return

            # An interview answer must be substantive (at least 30 chars, >= 6 words)
            # Fragmented / cut-off single tokens like 'init' or 'ok' are discarded
            clean_res = result.strip()
            if len(clean_res) < 30 or len(clean_res.split()) < 6:
                logger.info(f"Discarding incomplete speculative response ({len(clean_res)} chars): '{clean_res[:20]}'")
                return

            with self._speculative_lock:
                if self._speculative_question == question:
                    self._speculative_result = clean_res
                    logger.info(f"Speculative answer ready ({len(clean_res)} chars)")
        except Exception as e:
            logger.debug(f"Speculative generation error: {e}")
        finally:
            self._speculative_done_event.set()

    def _generate_answer(self, question: str, question_type: str,
                         endpoint_wait_ms: float, stt_time_ms: float,
                         detection_time_ms: float):
        """Generate an answer using Ollama."""
        cancel_event = self._current_cancel

        try:
            self._llm_start_time = time.monotonic()
            self._first_token_time = 0.0
            self._current_answer = ""
            first_word_emitted = False
            first_visible_word_ms = 0.0

            # Retrieve relevant context
            retrieved_chunks = []
            if self._rag:
                try:
                    context = self._rag.get_relevant_context(
                        question, max_tokens=MAX_CONTEXT_TOKENS
                    )
                    if context:
                        retrieved_chunks = [context]
                except Exception as e:
                    logger.warning(f"RAG retrieval failed: {e}")

            # Build messages with stable prefix
            messages = [{"role": "system", "content": self._system_message}]

            # Add history (last N Q&A pairs)
            for q, a in self._last_questions[-HISTORY_PAIRS:]:
                messages.append({"role": "user", "content": q})
                messages.append({"role": "assistant", "content": a})

            # Build question prompt (with retrieved chunks AFTER stable prefix)
            question_messages = build_question_prompt(
                question=question,
                question_type=question_type,
                history=[],  # History already added above
                retrieved_chunks=retrieved_chunks,
                answer_length=self._answer_length,
            )
            messages.extend(question_messages)

            # Determine num_predict based on answer length
            num_predict = LLM_NUM_PREDICT_BY_LENGTH.get(self._answer_length, 320)

            def on_token(token: str):
                nonlocal first_word_emitted, first_visible_word_ms

                if cancel_event.is_set():
                    return

                self._current_answer += token

                if not first_word_emitted and token.strip():
                    first_word_emitted = True
                    self._first_token_time = time.monotonic()
                    first_visible_word_ms = (self._first_token_time - self._speech_end_time) * 1000
                    # Emit first visible token immediately to eliminate UI timer delay
                    self.signals.answer_token.emit(token)
                else:
                    # Batch subsequent token updates
                    with self._token_lock:
                        self._pending_tokens.append(token)

            # Check if speculative answer is available or currently completing
            spec_matched = False
            with self._speculative_lock:
                spec_q = self._speculative_question
                spec_res = self._speculative_result

            if self._is_question_match(spec_q, question):
                if spec_res is None and not self._speculative_cancel.is_set():
                    # In-flight generation — wait briefly (up to 750ms)
                    self._speculative_done_event.wait(timeout=0.75)
                    with self._speculative_lock:
                        spec_res = self._speculative_result

                # Reject any short/degenerate speculative artifact (e.g. 'init', 'ok', cut-off tokens)
                if spec_res and len(spec_res.strip()) >= 30 and len(spec_res.strip().split()) >= 6:
                    spec_matched = True
                    result = spec_res
                    self._current_answer = spec_res
                    self._first_token_time = time.monotonic()
                    first_visible_word_ms = (self._first_token_time - self._speech_end_time) * 1000
                    llm_first_token_ms = 0.0
                    self.signals.answer_token.emit(spec_res)
                    logger.info("Answer served from speculative pre-generation (LLM FT=0ms)!")

            if not spec_matched:
                self._speculative_cancel.set()
                self._speculative_done_event.set()

                # Stream answer normally
                result = self._ollama_client.chat_stream(
                    messages=messages,
                    num_predict=num_predict,
                    temperature=LLM_TEMPERATURE,
                    on_token=on_token,
                    cancel_event=cancel_event,
                )

                if cancel_event.is_set():
                    return

                # Flush remaining tokens
                self._flush_tokens()

                llm_first_token_ms = (
                    (self._first_token_time - self._llm_start_time) * 1000
                    if self._first_token_time > 0 else 0
                )

            full_answer_time_ms = (time.monotonic() - self._speech_end_time) * 1000

            self._last_answer_text = result
            self._last_question_text = question

            # Update history
            self._last_questions.append((question, result))
            if len(self._last_questions) > HISTORY_PAIRS:
                self._last_questions.pop(0)

            # Save to database
            if getattr(self._config, 'save_history', True) and self._db:
                self._db.add_entry(
                    question=question,
                    answer=result,
                    question_type=question_type,
                    session_id=self._session_id,
                    endpoint_wait_ms=endpoint_wait_ms,
                    stt_time_ms=stt_time_ms,
                    detection_time_ms=detection_time_ms,
                    llm_first_token_ms=llm_first_token_ms,
                    first_visible_word_ms=first_visible_word_ms,
                    full_answer_time_ms=full_answer_time_ms,
                )

            # Update latency display
            if getattr(self._config, 'show_latency', True):
                self.signals.latency_update.emit(
                    f"EP:{endpoint_wait_ms:.0f} STT:{stt_time_ms:.0f} "
                    f"Det:{detection_time_ms:.0f} FT:{llm_first_token_ms:.0f} "
                    f"FW:{first_visible_word_ms:.0f} Tot:{full_answer_time_ms:.0f}ms"
                )

            self.signals.answer_complete.emit(result)
            self.signals.status_changed.emit("Ready")

            logger.info(
                f"Answer complete: EP={endpoint_wait_ms:.0f}ms STT={stt_time_ms:.0f}ms "
                f"Det={detection_time_ms:.0f}ms FT={llm_first_token_ms:.0f}ms "
                f"FW={first_visible_word_ms:.0f}ms Total={full_answer_time_ms:.0f}ms"
            )

        except Exception as e:
            if not cancel_event.is_set():
                logger.error(f"Answer generation error: {e}", exc_info=True)
                self.signals.error.emit("Answer generation failed — check Ollama status and logs.")
                self.signals.status_changed.emit("Ready")

    def _flush_tokens(self):
        """Flush pending tokens to the UI."""
        with self._token_lock:
            if self._pending_tokens:
                batch = "".join(self._pending_tokens)
                self._pending_tokens.clear()
                self.signals.answer_token.emit(batch)

    def _on_device_changed(self, new_devices, changed_device):
        """Handle audio device changes."""
        device_name = getattr(changed_device, 'name', 'unknown') if changed_device else 'unknown'
        notice = f"Audio device changed: {device_name}"
        logger.info(notice)
        self.signals.device_changed.emit(notice)

        # Restart capture if active
        if self._is_capturing:
            self._restart_capture()

    def _restart_capture(self):
        """Restart audio capture on the current/new default device."""
        try:
            if self._audio_capture:
                self._audio_capture.stop()
                self._audio_capture = None
            if self._mic_capture:
                self._mic_capture.stop()
                self._mic_capture = None

            self._start_capture_internal()
            self.signals.status_changed.emit("Listening (device reconnected)")
        except Exception as e:
            logger.error(f"Failed to restart capture: {e}")
            self.signals.error.emit(f"Device error: {e}")
            self.signals.status_changed.emit("⚠ Audio device lost")

    def _start_capture_internal(self):
        """Start audio capture on configured device(s)."""
        from localcoach.audio.capture import AudioCapture

        device_setting = getattr(self._config, 'audio_device', 'default')
        mic_setting = getattr(self._config, 'mic_device', 'default')

        # Determine if microphone should be captured
        mic_dev = None
        if mic_setting and str(mic_setting).lower() not in ('none', '', 'disabled', 'null') and self._device_manager:
            if mic_setting != 'default':
                mic_dev = self._device_manager.get_device_by_name(mic_setting)
            if mic_dev is None:
                mic_dev = self._device_manager.get_default_input()

        # Both loopback and mic feed the VAD independently — no mixer needed.
        # Mixing causes stalls when one source is silent (e.g. loopback during quiet periods).
        # The segmenter handles concurrent feeds safely (VAD runs per-chunk, state is sequential).
        self._mixer = None
        cb_loopback = self._on_audio_chunk
        cb_mic = self._on_mic_chunk if mic_dev is not None else None  # mic gets software gain boost

        # Start loopback capture
        device_index = None
        if device_setting != 'default' and self._device_manager:
            dev = self._device_manager.get_device_by_name(device_setting)
            if dev:
                device_index = dev.index
            else:
                self.signals.error.emit(
                    f"Device '{device_setting}' not found. Using default."
                )

        self._audio_capture = AudioCapture(
            device_index=device_index,
            callback=cb_loopback,
            sample_rate=SAMPLE_RATE,
        )
        self._audio_capture.start()

        # Start microphone capture
        if mic_dev is not None and cb_mic is not None:
            try:
                self._mic_capture = AudioCapture(
                    device_index=mic_dev.index,
                    callback=cb_mic,
                    sample_rate=SAMPLE_RATE,
                )
                self._mic_capture.start()
                logger.info(f"Microphone capture started on '{mic_dev.name}' (index {mic_dev.index})")
            except Exception as e:
                logger.warning(f"Failed to start mic capture: {e}")

    # --- Public API ---

    def start_listening(self):
        """Start audio capture and processing."""
        if self._is_capturing:
            return

        try:
            self._start_capture_internal()
            self._is_capturing = True
            self._recording_visible = True
            self._is_paused = False
            self.signals.recording_changed.emit(True)
            self.signals.status_changed.emit("Listening...")
            logger.info("Started listening")

            # Start timeout checker
            self._timeout_thread = threading.Thread(
                target=self._timeout_loop, daemon=True, name="TimeoutChecker"
            )
            self._timeout_thread.start()

        except Exception as e:
            logger.error(f"Failed to start listening: {e}", exc_info=True)
            self.signals.error.emit("Audio capture could not start — check audio device in Settings.")

    def stop_listening(self):
        """Stop audio capture."""
        if not self._is_capturing:
            return

        try:
            if self._audio_capture:
                self._audio_capture.stop()
                self._audio_capture = None

            if self._mic_capture:
                self._mic_capture.stop()
                self._mic_capture = None

            self._is_capturing = False
            self._recording_visible = False
            self._current_cancel.set()
            self.signals.recording_changed.emit(False)
            self.signals.status_changed.emit(f"Ready - Press {self._toggle_hotkey_str} to start")
            logger.info("Stopped listening")

        except Exception as e:
            logger.error(f"Failed to stop listening: {e}")

    def toggle_listening(self):
        """Toggle audio capture on/off."""
        if self._is_capturing:
            self.stop_listening()
        else:
            self.start_listening()

    def reanswer_last(self):
        """Re-answer the last detected question."""
        if self._last_question_text:
            self._current_cancel.set()
            self._current_cancel = threading.Event()
            self.signals.answer_cleared.emit()

            threading.Thread(
                target=self._generate_answer,
                args=(self._last_question_text, 'other', 0, 0, 0),
                daemon=True,
            ).start()

    def set_answer_length(self, length: str):
        """Set answer length mode."""
        if length in ('short', 'medium', 'long'):
            self._answer_length = length
            self._config.answer_length = length
            self._config.save()
            self._rebuild_system_message()
            self.signals.status_changed.emit(f"Answer length: {length.capitalize()}")

    def make_shorter(self):
        """Switch to shorter answers."""
        lengths = ['short', 'medium', 'long']
        idx = lengths.index(self._answer_length) if self._answer_length in lengths else 1
        if idx > 0:
            self.set_answer_length(lengths[idx - 1])

    def make_longer(self):
        """Switch to longer answers."""
        lengths = ['short', 'medium', 'long']
        idx = lengths.index(self._answer_length) if self._answer_length in lengths else 1
        if idx < 2:
            self.set_answer_length(lengths[idx + 1])

    def clear_display(self):
        """Clear the overlay display."""
        self._current_cancel.set()
        self._current_cancel = threading.Event()
        self._current_answer = ""
        self.signals.answer_cleared.emit()
        self.signals.status_changed.emit("Ready")

    def reload_documents(self):
        """Reload documents and rebuild index."""
        threading.Thread(target=self._init_rag, daemon=True).start()

    def apply_settings(self, settings: dict):
        """Apply changed settings."""
        try:
            # Check if we need to restart STT
            old_stt = getattr(self._config, 'stt_backend', '')
            new_stt = settings.get('stt_backend', old_stt)
            if new_stt != old_stt:
                if self._stt_backend:
                    self._stt_backend.unload()
                self._init_stt()

            # Check if documents or projects changed
            new_resume = settings.get('resume_path', getattr(self._config, 'resume_path', None))
            new_jd = settings.get('jd_path', getattr(self._config, 'jd_path', None))
            new_proj_path = settings.get('projects_path', getattr(self._config, 'projects_path', None))
            new_proj_paths = settings.get('projects_paths', getattr(self._config, 'projects_paths', []) or [])
            new_proj_text = settings.get('projects_text', getattr(self._config, 'projects_text', ""))

            self._config.resume_path = new_resume
            self._config.jd_path = new_jd
            self._config.projects_path = new_proj_path
            self._config.projects_paths = new_proj_paths
            self._config.projects_text = new_proj_text

            docs_changed = (
                new_resume != self._last_loaded_resume_path
                or new_jd != self._last_loaded_jd_path
                or new_proj_path != self._last_loaded_projects_path
                or new_proj_text != self._last_loaded_projects_text
                or 'resume_path' in settings
                or 'projects_path' in settings
                or 'projects_paths' in settings
                or 'projects_text' in settings
            )
            if docs_changed:
                self._init_rag()
                self._prime_model()

            # Update answer length
            old_length = self._answer_length
            self._answer_length = settings.get('answer_length', self._answer_length)
            if self._answer_length != old_length or docs_changed:
                self._rebuild_system_message()

            # Check if hotkeys changed
            hotkeys = settings.get('hotkeys', {})
            if 'toggle_listening' in hotkeys:
                self.set_toggle_hotkey(hotkeys['toggle_listening'])

            # Update endpoint pause
            new_pause = settings.get('endpoint_pause', DEFAULT_ENDPOINT_PAUSE)
            if self._segmenter:
                self._segmenter.endpoint_pause = new_pause

            # Check if audio device or mic device changed
            old_dev = getattr(self._config, 'audio_device', 'default')
            new_dev = settings.get('audio_device', old_dev)
            old_mic = getattr(self._config, 'mic_device', None)
            new_mic = settings.get('mic_device', old_mic)
            if new_dev != old_dev or new_mic != old_mic:
                if self._is_capturing:
                    self._restart_capture()

            logger.info("Settings applied")
        except Exception as e:
            logger.error(f"Failed to apply settings: {e}")

    def _timeout_loop(self):
        """Periodically check for speech endpoint timeouts and question timeouts."""
        while self._is_capturing:
            try:
                if self._segmenter:
                    with self._segmenter_lock:
                        self._segmenter.check_timeout()
                if self._question_segmenter:
                    timed_out_question = self._question_segmenter.check_timeout(time.monotonic())
                    if timed_out_question:
                        self._handle_detected_text(timed_out_question)
                # Also flush pending tokens
                self._flush_tokens()
            except Exception as e:
                logger.debug(f"Error in timeout loop: {e}")
            time.sleep(0.05)

    def shutdown(self):
        """Clean, idempotent shutdown of all components."""
        with self._shutdown_lock:
            if getattr(self, "_shutdown_done", False):
                return
            self._shutdown_done = True

        logger.info("Shutting down pipeline...")
        self._current_cancel.set()
        self._speculative_cancel.set()
        self.stop_listening()

        if self._stt_backend:
            try:
                self._stt_backend.unload()
            except Exception:
                pass

        if self._device_manager:
            try:
                if hasattr(self._device_manager, "stop_monitoring"):
                    self._device_manager.stop_monitoring()
            except Exception:
                pass

        if self._ollama_client:
            try:
                self._ollama_client.close()
            except Exception:
                pass

        logger.info("Pipeline shutdown complete")

    @property
    def device_manager(self):
        return self._device_manager


def run_app(config=None):
    """Launch the LocalCoach application."""
    import sys

    # Load config
    if config is None:
        config = Config.load()

    # Create Qt application
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("LocalCoach")

    # Show consent dialog on first run
    from localcoach.ui.consent_dialog import ConsentDialog
    if not ConsentDialog.show_if_needed(config):
        sys.exit(0)

    # Create pipeline
    pipeline = Pipeline(config)

    # Create UI components
    from localcoach.ui.overlay import OverlayWidget
    from localcoach.ui.tray import SystemTray
    from localcoach.ui.hotkeys import HotkeyManager
    from localcoach.ui.settings_dialog import SettingsDialog
    from localcoach.ui.history_dialog import HistoryDialog

    overlay = OverlayWidget()
    overlay.restore_geometry_from_config(config)
    overlay.show()

    tray = SystemTray()
    tray.show()

    hotkey_manager = HotkeyManager()

    # Token batch timer
    token_timer = QTimer()
    token_timer.setInterval(UI_BATCH_INTERVAL_MS)
    token_timer.timeout.connect(pipeline._flush_tokens)
    token_timer.start()

    # Connect signals
    pipeline.signals.question_detected.connect(
        lambda text, qtype: overlay.set_question(text)
    )
    pipeline.signals.answer_token.connect(overlay.append_answer)
    pipeline.signals.answer_complete.connect(
        lambda text: overlay.set_answer(text)
    )
    pipeline.signals.answer_cleared.connect(overlay.clear_answer)
    pipeline.signals.status_changed.connect(overlay.set_status)
    pipeline.signals.latency_update.connect(overlay.set_latency)
    pipeline.signals.recording_changed.connect(overlay.set_recording)
    pipeline.signals.recording_changed.connect(tray.set_recording)
    pipeline.signals.device_changed.connect(
        lambda msg: overlay.show_notice(msg, 5000)
    )
    pipeline.signals.error.connect(
        lambda msg: overlay.show_notice(f"⚠ {msg}", 5000)
    )

    def on_settings_applied(settings: dict):
        pipeline.apply_settings(settings)
        overlay.apply_settings(settings)
        overlay.show_notice("Candidate background & settings updated", 3500)

    def show_settings():
        try:
            dlg = SettingsDialog(config, device_manager=pipeline.device_manager, parent=overlay)
            dlg.settings_changed.connect(on_settings_applied)
            dlg.exec()
        except Exception as e:
            logger.exception("Error opening settings dialog: %s", e)
            overlay.show_notice("Could not open Settings — check logs.", 4000)

    def show_history():
        try:
            dlg = HistoryDialog(parent=overlay)
            dlg.exec()
        except Exception as e:
            logger.exception("Error opening history dialog: %s", e)
            overlay.show_notice("Could not open History — check logs.", 4000)

    class _HotkeyBridge(QObject):
        """Marshal UI hotkey actions safely onto the Qt main thread."""
        toggle_overlay = Signal()
        toggle_click_through = Signal()

    hotkey_bridge = _HotkeyBridge()
    hotkey_bridge.toggle_overlay.connect(
        lambda: overlay.hide() if overlay.isVisible() else overlay.show()
    )
    hotkey_bridge.toggle_click_through.connect(
        lambda: overlay.set_click_through(not overlay._click_through)
    )

    cleanup_lock = threading.Lock()
    cleanup_done = False

    def _cleanup():
        nonlocal cleanup_done
        with cleanup_lock:
            if cleanup_done:
                return
            cleanup_done = True
        try:
            token_timer.stop()
        except Exception:
            pass
        try:
            if hasattr(overlay, "_blink_timer"):
                overlay._blink_timer.stop()
        except Exception:
            pass
        try:
            hotkey_manager.stop()
        except Exception:
            pass
        try:
            pipeline.shutdown()
        except Exception:
            pass
        try:
            overlay.save_geometry_to_config(config)
            config.save()
        except Exception:
            pass
        try:
            tray.hide()
        except Exception:
            pass

    def _request_quit():
        _cleanup()
        app.quit()

    # Tray & Overlay close connections
    tray.toggle_listening_requested.connect(pipeline.toggle_listening)
    tray.show_overlay_requested.connect(overlay.show)
    tray.hide_overlay_requested.connect(overlay.hide)
    tray.quit_requested.connect(_request_quit)
    overlay.close_requested.connect(overlay.hide)
    overlay.quit_requested.connect(_request_quit)
    overlay.settings_requested.connect(show_settings)
    tray.settings_requested.connect(show_settings)
    tray.history_requested.connect(show_history)

    # Register hotkeys
    hotkeys_config = getattr(config, 'hotkeys', {})
    from localcoach.constants import DEFAULT_HOTKEYS
    effective_hotkeys = {**DEFAULT_HOTKEYS, **hotkeys_config}

    hotkey_actions = {
        "toggle_listening": (effective_hotkeys["toggle_listening"], pipeline.toggle_listening),
        "answer_last": (effective_hotkeys["answer_last"], pipeline.reanswer_last),
        "shorter": (effective_hotkeys["shorter"], pipeline.make_shorter),
        "longer": (effective_hotkeys["longer"], pipeline.make_longer),
        "clear": (effective_hotkeys["clear"], pipeline.clear_display),
        "show_hide_overlay": (effective_hotkeys["show_hide_overlay"], hotkey_bridge.toggle_overlay.emit),
        "click_through": (effective_hotkeys["click_through"], hotkey_bridge.toggle_click_through.emit),
    }
    hotkey_manager.register_all(hotkey_actions)
    hotkey_manager.start()

    actual_toggle = hotkey_manager.get_action_hotkey("toggle_listening") or effective_hotkeys["toggle_listening"]
    pipeline.set_toggle_hotkey(actual_toggle)

    # Initialize pipeline in background
    threading.Thread(target=pipeline.initialize, daemon=True, name="PipelineInit").start()

    # Run
    exit_code = app.exec()

    # Cleanup (no-op if _request_quit already ran it)
    _cleanup()

    sys.exit(exit_code)


def _quit(app, pipeline, overlay, config, hotkey_manager):
    """Clean application exit."""
    hotkey_manager.stop()
    pipeline.shutdown()
    overlay.save_geometry_to_config(config)
    config.save()
    app.quit()
