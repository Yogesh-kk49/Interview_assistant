# Copyright (c) 2026 YK Product. All rights reserved.
"""Application-wide constants for LocalCoach.

Central repository of configuration constants, default hotkeys, model names,
audio specifications, latency thresholds, and legal/privacy notices.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

try:
    from dotenv import load_dotenv

    load_dotenv(override=False)
except ImportError:
    pass

# Application Identity
APP_NAME: str = "LocalCoach"
APP_DESCRIPTION: str = "Local real-time interview practice assistant"
APP_VERSION: str = "1.0.0"

# Default Hotkeys mapping action names to key combinations
DEFAULT_HOTKEYS: dict[str, str] = {
    "toggle_listening": "ctrl+shift+space",
    "answer_last": "ctrl+alt+a",
    "shorter": "ctrl+alt+s",
    "longer": "ctrl+alt+l",
    "clear": "ctrl+alt+c",
    "show_hide_overlay": "ctrl+alt+h",
    "click_through": "ctrl+alt+t",
}

# Localhost addresses permitted by default for Ollama communication
_LOCALHOST_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_ollama_url(url: str, allow_remote: bool | None = None) -> str:
    """Validate and normalize an Ollama server URL.

    Enforces http/https scheme and localhost-only hosts by default to prevent
    accidental exfiltration of transcripts, resumes, or codebase context.
    Remote hosts require explicit opt-in via ``allow_remote=True`` or
    ``LOCALCOACH_ALLOW_REMOTE_OLLAMA=1``.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Ollama URL must not be empty.")

    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported Ollama URL scheme '{parsed.scheme}'; expected http or https.")
    if not parsed.hostname:
        raise ValueError("Ollama URL is missing a valid hostname.")

    if allow_remote is None:
        allow_remote = os.getenv("LOCALCOACH_ALLOW_REMOTE_OLLAMA", "0").strip().lower() in (
            "1", "true", "yes", "on",
        )

    host = parsed.hostname.lower()
    if not allow_remote and host not in _LOCALHOST_HOSTS:
        raise ValueError(
            f"External Ollama host '{host}' is blocked by localhost-only policy. "
            "Use http://localhost:11434 or set LOCALCOACH_ALLOW_REMOTE_OLLAMA=1."
        )

    return raw.rstrip("/")


# LLM & Embedding Settings
DEFAULT_OLLAMA_URL: str = os.getenv("LOCALCOACH_OLLAMA_URL", "http://localhost:11434").strip() or "http://localhost:11434"
DEFAULT_MODEL: str = os.getenv("LOCALCOACH_MODEL", "qwen3.5:4b").strip() or "qwen3.5:4b"
FALLBACK_MODEL: str = os.getenv("LOCALCOACH_FALLBACK_MODEL", "gemma3:4b").strip() or "gemma3:4b"
EMBEDDING_MODEL: str = os.getenv("LOCALCOACH_EMBEDDING_MODEL", "nomic-embed-text").strip() or "nomic-embed-text"

LLM_NUM_CTX: int = 2048
LLM_NUM_PREDICT_ANSWER: int = 180
LLM_NUM_PREDICT_CLASSIFIER: int = 4
LLM_TEMPERATURE: float = 0.3

# Answer Length Definitions
ANSWER_LENGTH_SHORT: str = "short"
ANSWER_LENGTH_MEDIUM: str = "medium"
ANSWER_LENGTH_LONG: str = "long"
ANSWER_LENGTH_OPTIONS: list[str] = [
    ANSWER_LENGTH_SHORT,
    ANSWER_LENGTH_MEDIUM,
    ANSWER_LENGTH_LONG,
]

_ENV_ANSWER_LENGTH = os.getenv("LOCALCOACH_ANSWER_LENGTH", ANSWER_LENGTH_MEDIUM).strip().lower()
DEFAULT_ANSWER_LENGTH: str = (
    _ENV_ANSWER_LENGTH if _ENV_ANSWER_LENGTH in ANSWER_LENGTH_OPTIONS else ANSWER_LENGTH_MEDIUM
)

LLM_NUM_PREDICT_BY_LENGTH: dict[str, int] = {
    ANSWER_LENGTH_SHORT: 130,
    ANSWER_LENGTH_MEDIUM: 250,
    ANSWER_LENGTH_LONG: 500,
}

# Audio Processing & VAD Settings
SAMPLE_RATE: int = 16000  # Target sample rate (16 kHz)
VAD_SAMPLE_RATE: int = 16000
DEFAULT_ENDPOINT_PAUSE: float = 0.50  # Seconds of silence to mark endpoint (fast interactive response)
FRAGMENT_MERGE_WINDOW: float = 2.5  # Seconds window to merge speech fragments

# STT Configuration
STT_BACKENDS: list[str] = ["faster-whisper", "sherpa-onnx"]
_ENV_STT_BACKEND = os.getenv("LOCALCOACH_STT_BACKEND", "faster-whisper").strip()
DEFAULT_STT_BACKEND: str = _ENV_STT_BACKEND or "faster-whisper"

# Question Categorization
QUESTION_TYPES: list[str] = [
    "behavioural",
    "technical",
    "coding",
    "sql",
    "selenium",
    "api_testing",
    "hr",
    "system_design",
    "other",
]

# Pipeline & Context Windows
MAX_CONTEXT_TOKENS: int = 600
HISTORY_PAIRS: int = 2
UI_BATCH_INTERVAL_MS: int = 30

# UI Overlay Defaults
DEFAULT_OVERLAY_X: int = 100
DEFAULT_OVERLAY_Y: int = 100
DEFAULT_OVERLAY_WIDTH: int = 640
DEFAULT_OVERLAY_HEIGHT: int = 420
DEFAULT_OVERLAY_OPACITY: float = 0.96
DEFAULT_OVERLAY_FONT_SIZE: int = 12

# Storage & Path Resolution
def get_app_data_dir() -> Path:
    """Return the application data directory (LOCALCOACH_DATA_DIR, %APPDATA%/LocalCoach, or fallback)."""
    custom_dir = os.getenv("LOCALCOACH_DATA_DIR", "").strip()
    if custom_dir:
        app_dir = Path(custom_dir).expanduser()
    else:
        base = os.getenv("APPDATA")
        if base:
            app_dir = Path(base) / APP_NAME
        else:
            app_dir = Path.home() / ".config" / APP_NAME

    try:
        app_dir.mkdir(parents=True, exist_ok=True)
        return app_dir
    except Exception:
        fallback = Path.cwd() / ".localcoach"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
        except Exception:
            return app_dir


DEFAULT_CONFIG_DIR: Path = get_app_data_dir()
DEFAULT_CONFIG_FILE: Path = DEFAULT_CONFIG_DIR / "config.yaml"
DEFAULT_LOG_FILE: Path = DEFAULT_CONFIG_DIR / "localcoach.log"
DEFAULT_HISTORY_DB: Path = DEFAULT_CONFIG_DIR / "history.db"

# Transparency, Consent, and Permitted Use Notice
CONSENT_TEXT: str = """LocalCoach Audio Processing & Transparency Notice

LocalCoach is an AI-powered interview practice assistant engineered to run 100% locally
on your personal machine (NVIDIA GPU / CPU).

Key Guarantees:
1. Localhost Only: All speech transcription (Faster-Whisper / ONNX) and LLM inference
   (via local Ollama) run strictly on your machine. No audio streams, transcriptions,
   resumes, or prompts are transmitted over external networks or cloud APIs.
2. Zero Telemetry: LocalCoach contains no analytics, usage tracking, or background telemetry.
3. Active Transparency: Whenever audio capture is active, a persistent red recording
   indicator is visibly rendered on screen. Capture is never initiated silently.
4. Permitted Use & Consent: You are responsible for ensuring compliance with applicable
   wiretapping, privacy, and audio recording laws in your jurisdiction. Where two-party
   or all-party consent is required, you must notify all conversation participants and
   obtain their affirmative permission prior to capturing or transcribing audio.

By launching and using LocalCoach, you acknowledge and agree to these principles.
"""

__all__ = [
    "APP_NAME",
    "APP_DESCRIPTION",
    "APP_VERSION",
    "DEFAULT_HOTKEYS",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_MODEL",
    "FALLBACK_MODEL",
    "EMBEDDING_MODEL",
    "LLM_NUM_CTX",
    "LLM_NUM_PREDICT_ANSWER",
    "LLM_NUM_PREDICT_CLASSIFIER",
    "LLM_TEMPERATURE",
    "ANSWER_LENGTH_SHORT",
    "ANSWER_LENGTH_MEDIUM",
    "ANSWER_LENGTH_LONG",
    "ANSWER_LENGTH_OPTIONS",
    "SAMPLE_RATE",
    "VAD_SAMPLE_RATE",
    "DEFAULT_ENDPOINT_PAUSE",
    "FRAGMENT_MERGE_WINDOW",
    "STT_BACKENDS",
    "DEFAULT_STT_BACKEND",
    "QUESTION_TYPES",
    "MAX_CONTEXT_TOKENS",
    "HISTORY_PAIRS",
    "UI_BATCH_INTERVAL_MS",
    "DEFAULT_OVERLAY_X",
    "DEFAULT_OVERLAY_Y",
    "DEFAULT_OVERLAY_WIDTH",
    "DEFAULT_OVERLAY_HEIGHT",
    "DEFAULT_OVERLAY_OPACITY",
    "DEFAULT_OVERLAY_FONT_SIZE",
    "get_app_data_dir",
    "DEFAULT_CONFIG_DIR",
    "DEFAULT_CONFIG_FILE",
    "DEFAULT_LOG_FILE",
    "DEFAULT_HISTORY_DB",
    "CONSENT_TEXT",
    "validate_ollama_url",
]
