# Copyright (c) 2026 YK Product. All rights reserved.
"""Windows runtime helpers to prevent hidden child processes from flashing consoles."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from typing import Any

_ORIGINAL_POPEN = subprocess.Popen
_GUARD_INSTALLED = False


def has_console_window() -> bool:
    """Return True if the current process is attached to a visible console window."""
    if sys.platform != "win32":
        return True
    try:
        return bool(ctypes.windll.kernel32.GetConsoleWindow())
    except Exception:
        return True


def ensure_stdio_streams() -> None:
    """Ensure sys.stdout and sys.stderr are writable streams under pythonw.exe.

    When launched with pythonw.exe, sys.stdout and sys.stderr are None on Windows.
    Redirecting None streams to os.devnull prevents third-party libraries
    (logging, tqdm, torch, pymupdf, warnings) from failing on write/reconfigure.
    """
    if sys.platform != "win32":
        return

    for attr in ("stdout", "stderr"):
        if getattr(sys, attr, None) is None:
            try:
                setattr(
                    sys,
                    attr,
                    open(os.devnull, "w", encoding="utf-8", errors="replace"),
                )
            except Exception:
                pass


def hidden_subprocess_kwargs() -> dict[str, Any]:
    """Return Windows subprocess kwargs that suppress console window creation."""
    if sys.platform != "win32":
        return {}

    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = 0  # SW_HIDE
    return {
        "creationflags": create_no_window,
        "startupinfo": startupinfo,
    }


class _SilentPopen(_ORIGINAL_POPEN):
    """subprocess.Popen subclass that hides child console windows under pythonw.exe."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if sys.platform == "win32" and not has_console_window():
            flags = kwargs.get("creationflags", 0) or 0
            create_new_console = getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010)
            detached_process = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

            # Only inject CREATE_NO_WINDOW when the caller didn't explicitly ask
            # for a new/detached console (which conflicts with CREATE_NO_WINDOW).
            if not (flags & (create_new_console | detached_process)):
                kwargs["creationflags"] = flags | create_no_window

            if kwargs.get("startupinfo") is None:
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 0
                kwargs["startupinfo"] = startupinfo

        super().__init__(*args, **kwargs)


def install_silent_subprocess_guard() -> None:
    """Install the _SilentPopen wrapper globally on Windows when running windowless."""
    global _GUARD_INSTALLED
    if sys.platform != "win32" or _GUARD_INSTALLED:
        return

    if not has_console_window():
        subprocess.Popen = _SilentPopen  # type: ignore[misc,assignment]
        _GUARD_INSTALLED = True
