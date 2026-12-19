# Copyright (c) 2026 YK Product. All rights reserved.
"""CUDA DLL discovery and configuration for Windows."""

import logging
import os
import site
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Keep DLL directory handles alive so Windows doesn't unload them
_DLL_HANDLES: List[Any] = []
_SEARCHED: bool = False
_CACHED_RESULT: Optional[Dict[str, Any]] = None


def _find_matching_dll_dir(root: Path, file_pattern: str) -> Optional[Path]:
    """Find a directory containing files matching pattern."""
    if not root.is_dir():
        return None
    try:
        matches = list(root.glob(file_pattern))
        if matches:
            return root
    except (PermissionError, OSError):
        pass
    return None


def _search_site_packages() -> tuple[Optional[Path], Optional[Path]]:
    """Search Python site-packages for nvidia-cublas-cu12 and nvidia-cudnn-cu12."""
    candidate_roots: List[Path] = []

    # System site packages
    try:
        for p in site.getsitepackages():
            candidate_roots.append(Path(p))
    except Exception:
        pass

    # User site packages
    try:
        user_site = site.getusersitepackages()
        if user_site:
            candidate_roots.append(Path(user_site))
    except Exception:
        pass

    # sys.prefix / sys.base_prefix
    for base in [sys.prefix, sys.base_prefix]:
        sp = Path(base) / "Lib" / "site-packages"
        if sp not in candidate_roots:
            candidate_roots.append(sp)

    for p in sys.path:
        path_obj = Path(p)
        if "site-packages" in path_obj.name.lower() and path_obj not in candidate_roots:
            candidate_roots.append(path_obj)

    cublas_dir: Optional[Path] = None
    cudnn_dir: Optional[Path] = None

    for root in candidate_roots:
        if not root.is_dir():
            continue

        # Check nvidia/cublas/bin and nvidia/cudnn/bin
        nvidia_dir = root / "nvidia"
        if nvidia_dir.is_dir():
            # Check cublas
            for sub in ["cublas", "cublas_cu12"]:
                for bin_sub in ["bin", "lib"]:
                    target = nvidia_dir / sub / bin_sub
                    found = _find_matching_dll_dir(target, "cublas*.dll")
                    if found and cublas_dir is None:
                        cublas_dir = found

            # Check cudnn
            for sub in ["cudnn", "cudnn_cu12"]:
                for bin_sub in ["bin", "lib"]:
                    target = nvidia_dir / sub / bin_sub
                    found = _find_matching_dll_dir(target, "cudnn*.dll")
                    if found and cudnn_dir is None:
                        cudnn_dir = found

        if cublas_dir and cudnn_dir:
            break

    return cublas_dir, cudnn_dir


def _search_cuda_toolkit() -> tuple[Optional[Path], Optional[Path]]:
    """Search system CUDA installations in CUDA_PATH and Program Files."""
    cublas_dir: Optional[Path] = None
    cudnn_dir: Optional[Path] = None

    # Check CUDA_PATH and CUDA_PATH_V*
    cuda_env_paths: List[Path] = []
    for k, v in os.environ.items():
        if k.upper().startswith("CUDA_PATH") and v:
            p = Path(v)
            if p.is_dir():
                cuda_env_paths.append(p)

    # Check Program Files
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    toolkit_dir = Path(prog_files) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if toolkit_dir.is_dir():
        try:
            for version_dir in sorted(toolkit_dir.iterdir(), reverse=True):
                if version_dir.is_dir() and version_dir not in cuda_env_paths:
                    cuda_env_paths.append(version_dir)
        except OSError:
            pass

    for cuda_root in cuda_env_paths:
        bin_dir = cuda_root / "bin"
        if bin_dir.is_dir():
            if cublas_dir is None and _find_matching_dll_dir(bin_dir, "cublas*.dll"):
                cublas_dir = bin_dir
            if cudnn_dir is None and _find_matching_dll_dir(bin_dir, "cudnn*.dll"):
                cudnn_dir = bin_dir

        if cublas_dir and cudnn_dir:
            break

    return cublas_dir, cudnn_dir


def _add_dll_directory(path: Path) -> None:
    """Add a directory to Windows DLL search path and system PATH."""
    path_str = str(path)
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        try:
            handle = os.add_dll_directory(path_str)
            _DLL_HANDLES.append(handle)
            logger.debug("Added DLL directory: %s", path_str)
        except Exception as e:
            logger.warning("Failed to add DLL directory %s via os.add_dll_directory: %s", path_str, e)

    # Also prepend to os.environ["PATH"]
    current_path = os.environ.get("PATH", "")
    if path_str.lower() not in current_path.lower():
        os.environ["PATH"] = path_str + os.pathsep + current_path


def setup_cuda_dlls() -> Dict[str, Any]:
    """Find and configure NVIDIA cuBLAS and cuDNN DLL directories for Windows.

    Returns:
        dict with keys:
            - 'cublas_found': bool
            - 'cudnn_found': bool
            - 'cublas_path': str
            - 'cudnn_path': str
            - 'cuda_available': bool
    """
    global _SEARCHED, _CACHED_RESULT
    if _SEARCHED and _CACHED_RESULT is not None:
        return _CACHED_RESULT

    cublas_dir, cudnn_dir = _search_site_packages()

    # If either not found in site-packages, check system CUDA Toolkit
    if cublas_dir is None or cudnn_dir is None:
        tk_cublas, tk_cudnn = _search_cuda_toolkit()
        if cublas_dir is None:
            cublas_dir = tk_cublas
        if cudnn_dir is None:
            cudnn_dir = tk_cudnn

    cublas_found = cublas_dir is not None
    cudnn_found = cudnn_dir is not None

    if cublas_dir:
        _add_dll_directory(cublas_dir)
    if cudnn_dir and cudnn_dir != cublas_dir:
        _add_dll_directory(cudnn_dir)

    # Determine if CUDA is actually available for inference
    cuda_available = False
    try:
        import ctranslate2
        supported = ctranslate2.get_supported_compute_types("cuda")
        cuda_available = len(supported) > 0
    except Exception:
        try:
            import torch
            cuda_available = torch.cuda.is_available()
        except Exception:
            cuda_available = cublas_found and cudnn_found

    result: Dict[str, Any] = {
        "cublas_found": cublas_found,
        "cudnn_found": cudnn_found,
        "cublas_path": str(cublas_dir) if cublas_dir else "",
        "cudnn_path": str(cudnn_dir) if cudnn_dir else "",
        "cuda_available": cuda_available,
    }

    if not cublas_found or not cudnn_found:
        missing = []
        if not cublas_found:
            missing.append("nvidia-cublas-cu12")
        if not cudnn_found:
            missing.append("nvidia-cudnn-cu12")
        print(
            "\n[LocalCoach STT Warning] NVIDIA CUDA DLLs missing: "
            + ", ".join(missing)
            + "\nTo enable GPU-accelerated transcription on Windows 11 (RTX 40-series):\n"
            "  pip install " + " ".join(missing) + "\n"
            "Or install the NVIDIA CUDA 12 Toolkit:\n"
            "  https://developer.nvidia.com/cuda-downloads\n"
            "LocalCoach will use CPU transcription if GPU is unavailable.\n"
        )

    _SEARCHED = True
    _CACHED_RESULT = result
    return result
