# Copyright (c) 2026 YK Product. All rights reserved.
"""CLI entry point for LocalCoach.

Supports running the main overlay application, environment diagnostics ('doctor'),
STT benchmarking ('benchmark'), and end-to-end latency testing ('latency').
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Sequence

from localcoach import __version__
from localcoach.constants import (
    APP_NAME,
    DEFAULT_CONFIG_FILE,
    DEFAULT_LOG_FILE,
    get_app_data_dir,
)
from localcoach.win_utils import (
    ensure_stdio_streams,
    has_console_window,
    install_silent_subprocess_guard,
)


def setup_logging(
    log_file: Optional[Path] = None,
    verbose: bool = False,
) -> None:
    """Configure console and rotating file logging for LocalCoach."""
    target_log = log_file if log_file is not None else DEFAULT_LOG_FILE
    try:
        target_log.parent.mkdir(parents=True, exist_ok=True)
    except Exception as exc:
        print(f"Warning: Could not create log directory {target_log.parent}: {exc}", file=sys.stderr)

    if verbose:
        log_level = logging.DEBUG
    else:
        env_level = os.getenv("LOCALCOACH_LOG_LEVEL", "INFO").strip().upper()
        log_level = getattr(logging, env_level, logging.INFO)
        if not isinstance(log_level, int):
            log_level = logging.INFO
    log_format = "%(asctime)s [%(levelname)s] [%(name)s:%(lineno)d] %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt=log_format, datefmt=date_format)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Remove existing handlers to avoid duplicates during reinitialization
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    # Console Handler (stdout) — only when running with an active console stream
    if sys.stdout is not None and has_console_window():
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    # Rotating File Handler (max 10MB, up to 3 backups)
    try:
        file_handler = RotatingFileHandler(
            filename=str(target_log),
            maxBytes=10 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)  # Always log debug to file
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except Exception as exc:
        print(f"Warning: Could not initialize file logger at {target_log}: {exc}", file=sys.stderr)

    # Silence excessively noisy third-party loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="localcoach",
        description=f"{APP_NAME} - Local Real-time Interview Practice Assistant",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"{APP_NAME} {__version__}",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable detailed debug logging output",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_FILE),
        help=f"Path to YAML configuration file (default: {DEFAULT_CONFIG_FILE})",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        title="commands",
        description="Valid operational commands for LocalCoach",
    )

    # 'run' command (default when no command is specified)
    run_parser = subparsers.add_parser("run", help="Launch the real-time overlay assistant")
    run_parser.add_argument(
        "--model",
        type=str,
        help="Override LLM model name (e.g. qwen3.5:4b)",
    )
    run_parser.add_argument(
        "--stt-backend",
        type=str,
        help="Override STT backend (faster-whisper or sherpa-onnx)",
    )
    run_parser.add_argument(
        "--device",
        type=str,
        help="Override audio device name or index",
    )
    run_parser.add_argument(
        "--resume",
        type=str,
        help="Path to candidate resume (PDF, DOCX, TXT, MD)",
    )
    run_parser.add_argument(
        "--jd",
        type=str,
        help="Path to job description (PDF, DOCX, TXT, MD)",
    )

    # 'doctor' command
    subparsers.add_parser("doctor", help="Run local hardware, driver, and environment diagnostics")

    # 'benchmark' command
    bench_parser = subparsers.add_parser("benchmark", help="Run STT speed and accuracy benchmarks")
    bench_parser.add_argument(
        "--seconds",
        type=int,
        default=5,
        help="Duration of audio sample in seconds for benchmark (default: 5)",
    )
    bench_parser.add_argument(
        "--backend",
        type=str,
        help="Specific STT backend to benchmark",
    )

    # 'latency' command
    latency_parser = subparsers.add_parser("latency", help="Run end-to-end audio-to-text-to-LLM latency test")
    latency_parser.add_argument(
        "--iterations",
        type=int,
        default=3,
        help="Number of test iterations to measure p50/p90 latency (default: 3)",
    )

    return parser


def _install_exception_hooks(logger: logging.Logger) -> None:
    """Log any uncaught main-thread or background-thread exceptions cleanly."""
    orig_sys_hook = sys.excepthook

    def _sys_hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            orig_sys_hook(exc_type, exc_value, exc_tb)
            return
        logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))
        if has_console_window():
            orig_sys_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _sys_hook

    if hasattr(threading, "excepthook"):
        def _thread_hook(args):
            if issubclass(args.exc_type, SystemExit):
                return
            logger.error(
                "Unhandled exception in thread %s",
                getattr(args.thread, "name", "unknown"),
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )

        threading.excepthook = _thread_hook


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Main execution entry point."""
    ensure_stdio_streams()
    install_silent_subprocess_guard()

    if sys.platform == "win32":
        try:
            if hasattr(sys.stdout, "reconfigure"):
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            if hasattr(sys.stderr, "reconfigure"):
                sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    # Default command is 'run' if no positional command was supplied
    command = args.command or "run"

    # Setup logging
    log_path = get_app_data_dir() / "localcoach.log"
    setup_logging(log_file=log_path, verbose=args.verbose)
    logger = logging.getLogger("localcoach.main")
    _install_exception_hooks(logger)
    logger.info("Starting %s v%s with command '%s'", APP_NAME, __version__, command)

    # Load and optionally override config
    from localcoach.config import get_config

    config_path = Path(args.config) if args.config else DEFAULT_CONFIG_FILE
    cfg = get_config(config_path=config_path)

    if command == "run":
        if getattr(args, "model", None):
            cfg.model = args.model
        if getattr(args, "stt_backend", None):
            cfg.stt_backend = args.stt_backend
        if getattr(args, "device", None):
            cfg.audio_device = args.device
        if getattr(args, "resume", None):
            cfg.resume_path = args.resume
        if getattr(args, "jd", None):
            cfg.jd_path = args.jd

        try:
            from localcoach.pipeline import run_app

            return int(run_app(config=cfg) or 0)
        except ImportError as exc:
            logger.error("Failed to load pipeline application: %s", exc)
            print(f"Error: Application pipeline module not available: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            logger.exception("Fatal runtime error in application run: %s", exc)
            return 1

    elif command == "doctor":
        try:
            from localcoach.doctor import run_doctor

            return int(run_doctor(config=cfg) or 0)
        except ImportError as exc:
            logger.error("Failed to load doctor diagnostic module: %s", exc)
            print(f"Error: Doctor diagnostics module not available: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            logger.exception("Error executing doctor diagnostics: %s", exc)
            return 1

    elif command == "benchmark":
        try:
            from localcoach.benchmark import run_benchmark

            seconds = getattr(args, "seconds", 5)
            backend = getattr(args, "backend", None) or cfg.stt_backend
            return int(run_benchmark(config=cfg, seconds=seconds, backend=backend) or 0)
        except ImportError as exc:
            logger.error("Failed to load benchmark module: %s", exc)
            print(f"Error: Benchmark module not available: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            logger.exception("Error executing benchmark: %s", exc)
            return 1

    elif command == "latency":
        try:
            from localcoach.latency import run_latency

            iterations = getattr(args, "iterations", 3)
            return int(run_latency(config=cfg, iterations=iterations) or 0)
        except ImportError as exc:
            logger.error("Failed to load latency test module: %s", exc)
            print(f"Error: Latency test module not available: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            logger.exception("Error executing latency test: %s", exc)
            return 1

    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
