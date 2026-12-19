# Copyright (c) 2026 YK Product. All rights reserved.
"""LocalCoach - Local real-time interview practice assistant for Windows."""

__version__ = "1.0.0"

# Install Windows windowless stdio & silent subprocess protection before
# third-party packages (e.g. numpy/platform/torch) can spawn child consoles.
from localcoach.win_utils import ensure_stdio_streams, install_silent_subprocess_guard

ensure_stdio_streams()
install_silent_subprocess_guard()
