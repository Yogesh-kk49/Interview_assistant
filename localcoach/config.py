# Copyright (c) 2026 YK Product. All rights reserved.
"""Configuration manager for LocalCoach.

Provides a thread-safe, YAML-backed configuration class that manages
runtime options, hardware device preferences, hotkeys, UI overlay geometry,
model settings, and loaded candidate materials.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from localcoach.constants import (
    ANSWER_LENGTH_MEDIUM,
    ANSWER_LENGTH_OPTIONS,
    DEFAULT_ANSWER_LENGTH,
    DEFAULT_CONFIG_FILE,
    DEFAULT_ENDPOINT_PAUSE,
    DEFAULT_HOTKEYS,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OVERLAY_FONT_SIZE,
    DEFAULT_OVERLAY_HEIGHT,
    DEFAULT_OVERLAY_OPACITY,
    DEFAULT_OVERLAY_WIDTH,
    DEFAULT_OVERLAY_X,
    DEFAULT_OVERLAY_Y,
    DEFAULT_STT_BACKEND,
    FALLBACK_MODEL,
    STT_BACKENDS,
    validate_ollama_url,
)

logger = logging.getLogger(__name__)

# Module-level thread lock for safe file operations (must be re-entrant)
_CONFIG_LOCK = threading.RLock()
_ACTIVE_CONFIG: Optional[Config] = None


@dataclass
class Config:
    """Dataclass holding all LocalCoach runtime configuration parameters."""

    # LLM Settings
    ollama_url: str = DEFAULT_OLLAMA_URL
    model: str = DEFAULT_MODEL
    fallback_model: str = FALLBACK_MODEL

    # STT & Audio Preferences
    stt_backend: str = DEFAULT_STT_BACKEND
    audio_device: str = "default"
    mic_device: Optional[str] = None  # Disabled by default — loopback-only capture is more accurate
    endpoint_pause: float = DEFAULT_ENDPOINT_PAUSE

    # Hotkey Mapping
    hotkeys: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_HOTKEYS))

    # Overlay Window Geometry & Appearance
    overlay_x: int = DEFAULT_OVERLAY_X
    overlay_y: int = DEFAULT_OVERLAY_Y
    overlay_width: int = DEFAULT_OVERLAY_WIDTH
    overlay_height: int = DEFAULT_OVERLAY_HEIGHT
    overlay_opacity: float = DEFAULT_OVERLAY_OPACITY
    overlay_font_size: int = DEFAULT_OVERLAY_FONT_SIZE

    # Behavior Flags
    show_latency: bool = True
    click_through: bool = False
    save_history: bool = True
    hide_from_screen_share: bool = True

    # Interview Context Files
    resume_path: Optional[str] = None
    jd_path: Optional[str] = None
    projects_path: Optional[str] = None  # Legacy single-path (kept for back-compat)
    projects_paths: list[str] = field(default_factory=list)  # Multiple project ZIPs/files
    projects_text: str = ""
    answer_length: str = DEFAULT_ANSWER_LENGTH
    initial_prompt_terms: list[str] = field(default_factory=list)

    # Runtime tracking
    _config_path: Path = field(default_factory=lambda: DEFAULT_CONFIG_FILE, repr=False)

    def __post_init__(self) -> None:
        """Validate and normalize configuration values after initialization."""
        if isinstance(self._config_path, str):
            self._config_path = Path(self._config_path)

        try:
            self.ollama_url = validate_ollama_url(self.ollama_url)
        except ValueError as exc:
            logger.warning("Invalid ollama_url (%s); falling back to %s", exc, DEFAULT_OLLAMA_URL)
            try:
                self.ollama_url = validate_ollama_url(DEFAULT_OLLAMA_URL)
            except ValueError:
                self.ollama_url = "http://localhost:11434"

        try:
            self.endpoint_pause = max(0.2, min(3.0, float(self.endpoint_pause)))
        except (TypeError, ValueError):
            self.endpoint_pause = DEFAULT_ENDPOINT_PAUSE

        try:
            self.overlay_opacity = max(0.1, min(1.0, float(self.overlay_opacity)))
        except (TypeError, ValueError):
            self.overlay_opacity = DEFAULT_OVERLAY_OPACITY

        try:
            self.overlay_font_size = max(8, min(48, int(self.overlay_font_size)))
        except (TypeError, ValueError):
            self.overlay_font_size = DEFAULT_OVERLAY_FONT_SIZE

        if self.answer_length not in ANSWER_LENGTH_OPTIONS:
            logger.warning(
                "Invalid answer_length '%s', defaulting to '%s'",
                self.answer_length,
                ANSWER_LENGTH_MEDIUM,
            )
            self.answer_length = ANSWER_LENGTH_MEDIUM

        if self.stt_backend not in STT_BACKENDS:
            logger.warning(
                "STT backend '%s' is not in supported list %s. Keeping as specified.",
                self.stt_backend,
                STT_BACKENDS,
            )

        # Ensure hotkeys contains all default keys
        for key, val in DEFAULT_HOTKEYS.items():
            if key not in self.hotkeys:
                self.hotkeys[key] = val

    @property
    def config_path(self) -> Path:
        """Return the path associated with this configuration instance."""
        return self._config_path

    @config_path.setter
    def config_path(self, path: Path | str) -> None:
        self._config_path = Path(path)

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a plain dictionary suitable for YAML serialization."""
        d = asdict(self)
        d.pop("_config_path", None)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any], config_path: Path | str | None = None) -> Config:
        """Construct a Config instance from a dictionary, preserving defaults for missing keys."""
        valid_keys = {
            "ollama_url",
            "model",
            "fallback_model",
            "stt_backend",
            "audio_device",
            "mic_device",
            "endpoint_pause",
            "hotkeys",
            "overlay_x",
            "overlay_y",
            "overlay_width",
            "overlay_height",
            "overlay_opacity",
            "overlay_font_size",
            "show_latency",
            "click_through",
            "save_history",
            "hide_from_screen_share",
            "resume_path",
            "jd_path",
            "projects_path",
            "projects_paths",
            "projects_text",
            "answer_length",
            "initial_prompt_terms",
        }
        filtered: dict[str, Any] = {k: v for k, v in data.items() if k in valid_keys and v is not None}

        # Merge hotkeys with defaults
        if "hotkeys" in filtered and isinstance(filtered["hotkeys"], dict):
            merged_hotkeys = dict(DEFAULT_HOTKEYS)
            merged_hotkeys.update(filtered["hotkeys"])
            filtered["hotkeys"] = merged_hotkeys

        # Migrate legacy single projects_path into projects_paths list
        if "projects_paths" not in filtered or not filtered.get("projects_paths"):
            legacy = filtered.get("projects_path")
            if legacy and isinstance(legacy, str):
                filtered["projects_paths"] = [legacy]
            else:
                filtered.setdefault("projects_paths", [])

        cfg = cls(**filtered)
        if config_path is not None:
            cfg.config_path = Path(config_path)
        return cfg

    @classmethod
    def load(cls, path: Path | str | None = None) -> Config:
        """Load configuration from a YAML file.

        If the file does not exist or is empty, creates and saves a default configuration.
        Thread-safe.
        """
        target_path = Path(path) if path is not None else DEFAULT_CONFIG_FILE

        with _CONFIG_LOCK:
            if not target_path.exists():
                logger.info("Config file not found at %s. Initializing defaults.", target_path)
                cfg = cls(_config_path=target_path)
                try:
                    cfg._save_internal(target_path)
                except Exception as exc:
                    logger.warning("Could not persist initial default config to %s: %s", target_path, exc)
                return cfg

            try:
                with open(target_path, "r", encoding="utf-8") as f:
                    content = yaml.safe_load(f)

                if not isinstance(content, dict):
                    logger.warning("Config file %s was empty or invalid; using defaults.", target_path)
                    cfg = cls(_config_path=target_path)
                    cfg._save_internal(target_path)
                    return cfg

                cfg = cls.from_dict(content, config_path=target_path)
                logger.debug("Successfully loaded config from %s", target_path)
                return cfg
            except Exception as exc:
                logger.error("Failed to parse config file %s (%s). Reverting to defaults.", target_path, exc)
                return cls(_config_path=target_path)

    def save(self, path: Path | str | None = None) -> None:
        """Save the current configuration to disk safely.

        Creates parent directories if they don't exist and performs an atomic write.
        Thread-safe.
        """
        target_path = Path(path) if path is not None else self._config_path
        with _CONFIG_LOCK:
            self._save_internal(target_path)

    def _save_internal(self, target_path: Path) -> None:
        """Internal helper for saving to disk under an active lock."""
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            data = self.to_dict()

            # Atomic write via temporary file
            temp_file = target_path.with_suffix(".tmp")
            with open(temp_file, "w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)

            os.replace(temp_file, target_path)
            self._config_path = target_path
            logger.debug("Config successfully saved to %s", target_path)
        except Exception as exc:
            logger.error("Failed to save config to %s: %s", target_path, exc)
            raise

    def update_overlay_geometry(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        save_immediately: bool = True,
    ) -> None:
        """Update and optionally persist overlay window geometry."""
        self.overlay_x = int(x)
        self.overlay_y = int(y)
        self.overlay_width = int(width)
        self.overlay_height = int(height)
        if save_immediately:
            self.save()

    def update_overlay_appearance(
        self,
        opacity: Optional[float] = None,
        font_size: Optional[int] = None,
        save_immediately: bool = True,
    ) -> None:
        """Update and optionally persist overlay visual properties."""
        if opacity is not None:
            self.overlay_opacity = max(0.1, min(1.0, float(opacity)))
        if font_size is not None:
            self.overlay_font_size = max(8, min(36, int(font_size)))
        if save_immediately:
            self.save()


def get_config(reload: bool = False, config_path: Path | str | None = None) -> Config:
    """Retrieve the global active Config instance, loading it if not yet initialized."""
    global _ACTIVE_CONFIG
    with _CONFIG_LOCK:
        if _ACTIVE_CONFIG is None or reload or config_path is not None:
            _ACTIVE_CONFIG = Config.load(config_path)
        return _ACTIVE_CONFIG


def set_config(config: Config) -> None:
    """Set the global active Config instance."""
    global _ACTIVE_CONFIG
    with _CONFIG_LOCK:
        _ACTIVE_CONFIG = config


__all__ = [
    "Config",
    "get_config",
    "set_config",
]
