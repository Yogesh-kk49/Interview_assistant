# Copyright (c) 2026 YK Product. All rights reserved.
"""System diagnostics for LocalCoach."""
import logging
import os
import shutil
import subprocess
import sys

logger = logging.getLogger(__name__)


def _check(label: str, ok: bool, msg: str) -> bool:
    """Print a check result."""
    status = "✅ PASS" if ok else "❌ FAIL"
    print(f"  {status}  {label}: {msg}")
    return ok


def _warn(label: str, msg: str):
    """Print a warning."""
    print(f"  ⚠ WARN  {label}: {msg}")


def run_doctor(config=None) -> int:
    """Run comprehensive system diagnostics."""
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print()
    print("=" * 60)
    print("  LocalCoach System Diagnostics")
    print("=" * 60)
    print()

    all_pass = True

    # 1. Python
    print("[1/8] Python")
    py_ver = sys.version
    all_pass &= _check("Python version", sys.version_info >= (3, 12),
                        f"{py_ver}")
    all_pass &= _check("64-bit", sys.maxsize > 2**32,
                        f"{'64-bit' if sys.maxsize > 2**32 else '32-bit'}")
    print()

    # 2. GPU / NVIDIA driver
    print("[2/8] GPU & NVIDIA Driver")
    try:
        from localcoach.win_utils import hidden_subprocess_kwargs

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
            **hidden_subprocess_kwargs(),
        )
        if result.returncode == 0:
            gpu_info = result.stdout.strip()
            _check("nvidia-smi", True, gpu_info)

            # Parse VRAM
            parts = gpu_info.split(",")
            if len(parts) >= 4:
                total_str = parts[2].strip().replace(" MiB", "")
                free_str = parts[3].strip().replace(" MiB", "")
                try:
                    total_mb = int(total_str)
                    free_mb = int(free_str)
                    _check("VRAM total", total_mb >= 6000,
                           f"{total_mb} MiB total, {free_mb} MiB free")
                except ValueError:
                    pass
        else:
            all_pass &= _check("nvidia-smi", False,
                                "Not found. GPU acceleration unavailable.")
            print("    Fix: Install NVIDIA drivers from https://www.nvidia.com/drivers")
    except FileNotFoundError:
        all_pass &= _check("nvidia-smi", False, "Not found in PATH.")
        print("    Fix: Install NVIDIA drivers from https://www.nvidia.com/drivers")
    except Exception as e:
        all_pass &= _check("nvidia-smi", False, str(e))
    print()

    # 3. CUDA / cuDNN DLLs
    print("[3/8] CUDA / cuDNN DLLs")
    try:
        from localcoach.stt.cuda_setup import setup_cuda_dlls
        cuda_info = setup_cuda_dlls()
        all_pass &= _check("cuBLAS", cuda_info['cublas_found'],
                            cuda_info.get('cublas_path', 'Not found'))
        all_pass &= _check("cuDNN", cuda_info['cudnn_found'],
                            cuda_info.get('cudnn_path', 'Not found'))
        _check("CUDA available", cuda_info['cuda_available'],
               "Yes" if cuda_info['cuda_available'] else "No")
        if not cuda_info['cuda_available']:
            print("    Fix: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12")
    except Exception as e:
        all_pass &= _check("CUDA setup", False, str(e))
    print()

    # 4. Ollama
    print("[4/8] Ollama")
    try:
        from localcoach.llm.ollama_client import OllamaClient
        from localcoach.constants import DEFAULT_MODEL, FALLBACK_MODEL, EMBEDDING_MODEL

        client = OllamaClient()

        # Check reachability with short timeout
        reachable = False
        try:
            resp = client._client.get("/api/ps", timeout=1.5)
            if resp.status_code == 200:
                reachable = True
                _check("Ollama reachable", True, "http://localhost:11434")
            else:
                all_pass &= _check("Ollama reachable", False, f"HTTP {resp.status_code}")
                print("    Fix: Start Ollama with: ollama serve")
        except Exception as e:
            all_pass &= _check("Ollama reachable", False, f"Cannot connect: {e}")
            print("    Fix: Start Ollama with: ollama serve")

        if reachable:
            # Check models
            for model_name in [DEFAULT_MODEL, FALLBACK_MODEL, EMBEDDING_MODEL]:
                try:
                    exists = client.check_model(model_name)
                    all_pass &= _check(f"Model {model_name}", exists,
                                        "Available" if exists else "Not found")
                    if not exists:
                        print(f"    Fix: ollama pull {model_name}")
                except Exception as e:
                    all_pass &= _check(f"Model {model_name}", False, str(e))

            # Self-test each model
            print()
            print("  LLM Self-Test Results:")
            print(f"  {'Model':<20} {'Think?':<8} {'1st Token':<12} {'Tok/s':<10} {'GPU':<12} {'Pass?'}")
            print(f"  {'-'*20} {'-'*7} {'-'*11} {'-'*9} {'-'*11} {'-'*5}")

            for model_name in [DEFAULT_MODEL, FALLBACK_MODEL]:
                try:
                    result = client.self_test(model=model_name)
                    think = "YES ⚠" if result.get('thinking_detected') else "No"
                    ft = f"{result.get('first_token_ms', 0):.0f}ms"
                    tps = f"{result.get('tokens_per_sec', 0):.1f}"
                    gpu = result.get('gpu_percent', 'N/A')
                    passed = "✅" if result.get('passed') else "❌"

                    print(f"  {model_name:<20} {think:<8} {ft:<12} {tps:<10} {gpu:<12} {passed}")

                    if result.get('thinking_detected'):
                        print(f"    ⚠ Thinking text detected! Use --think=false or switch model.")
                except Exception as e:
                    print(f"  {model_name:<20} Error: {e}")
        else:
            print("    (Skipping model tests because Ollama is not currently running)")

    except ImportError as e:
        all_pass &= _check("Ollama client", False, f"Import error: {e}")
    print()

    # 5. STT backends
    print("[5/8] STT Backends")
    try:
        from localcoach.stt.faster_whisper_backend import FasterWhisperBackend, FasterWhisperCPUBackend

        cpu_backend = FasterWhisperCPUBackend()
        _check("faster-whisper (CPU)", cpu_backend.is_available(),
               "Available" if cpu_backend.is_available() else "Not available")

        gpu_backend = FasterWhisperBackend()
        _check("faster-whisper (GPU)", gpu_backend.is_available(),
               "Available" if gpu_backend.is_available() else "Not available (CUDA required)")
    except ImportError as e:
        all_pass &= _check("faster-whisper", False, f"Not installed: {e}")
        print("    Fix: pip install faster-whisper")

    try:
        from localcoach.stt.parakeet_backend import ParakeetBackend
        pb = ParakeetBackend()
        _check("Parakeet TDT", pb.is_available(),
               "Available" if pb.is_available() else "Not available (optional)")
    except ImportError:
        _warn("Parakeet TDT", "sherpa-onnx not installed (optional)")
    print()

    # 6. Audio devices
    print("[6/8] Audio Devices (WASAPI Loopback)")
    try:
        from localcoach.audio.device_manager import DeviceManager
        dm = DeviceManager()

        loopback_devices = dm.list_loopback_devices()
        _check("Loopback devices found", len(loopback_devices) > 0,
               f"{len(loopback_devices)} device(s)")

        for dev in loopback_devices:
            default_mark = " [DEFAULT]" if dev.is_default else ""
            print(f"    • {dev.name} ({dev.sample_rate}Hz, {dev.channels}ch){default_mark}")

        # Test default device
        default_dev = dm.get_default_loopback()
        if default_dev:
            print(f"\n  Testing default device: {default_dev.name}...")
            result = dm.test_device(default_dev.index, duration=2.0)
            if result['success']:
                _check("Default device test", True,
                       f"Peak={result['peak_level']:.4f} RMS={result['rms_level']:.4f}")
            else:
                _warn("Default device test", result.get('error', 'Failed'))
        else:
            all_pass &= _check("Default loopback", False, "No default device found")

        # Check microphone input devices & resampler/VAD readiness (integrates diag_audio/gain/vad checks)
        if hasattr(dm, "list_input_devices"):
            input_devices = dm.list_input_devices()
            _check("Input microphones found", len(input_devices) > 0,
                   f"{len(input_devices)} device(s)")
            default_mic = dm.get_default_input()
            if default_mic:
                print(f"    • Default mic: {default_mic.name} ({default_mic.sample_rate}Hz)")

        try:
            import numpy as np
            from localcoach.vad.silero_vad import SileroVAD
            vad = SileroVAD(threshold=0.5)
            prob = vad.get_speech_probability(np.zeros(512, dtype=np.float32))
            _check("Silero VAD ONNX", 0.0 <= prob <= 1.0, f"Loaded (silence prob={prob:.4f})")
        except Exception as vad_err:
            _warn("Silero VAD ONNX", f"Check failed: {vad_err}")
    except ImportError as e:
        all_pass &= _check("PyAudioWPatch", False, f"Not installed: {e}")
        print("    Fix: pip install PyAudioWPatch")
    except Exception as e:
        all_pass &= _check("Audio devices", False, str(e))
    print()

    # 7. Disk space
    print("[7/8] Disk Space")
    try:
        app_data = os.path.join(os.environ.get('APPDATA', ''), 'LocalCoach')
        if os.path.exists(app_data):
            usage = shutil.disk_usage(app_data)
            free_gb = usage.free / (1024**3)
            _check("Free disk space", free_gb >= 5,
                   f"{free_gb:.1f} GB free on {os.path.splitdrive(app_data)[0]}")
        else:
            drive = os.path.splitdrive(os.getcwd())[0] or "C:"
            usage = shutil.disk_usage(drive + "\\")
            free_gb = usage.free / (1024**3)
            _check("Free disk space", free_gb >= 5,
                   f"{free_gb:.1f} GB free on {drive}")
    except Exception as e:
        _warn("Disk space", str(e))
    print()

    # 8. Dependencies
    print("[8/8] Key Dependencies")
    deps = [
        ("PySide6", "PySide6"),
        ("PyAudioWPatch", "pyaudiowpatch"),
        ("faster-whisper", "faster_whisper"),
        ("onnxruntime", "onnxruntime"),
        ("httpx", "httpx"),
        ("python-dotenv", "dotenv"),
        ("PyMuPDF", "pymupdf"),
        ("python-docx", "docx"),
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("PyYAML", "yaml"),
        ("nvidia-ml-py (pynvml)", "pynvml"),
    ]
    for name, module in deps:
        try:
            __import__(module)
            _check(name, True, "Installed")
        except ImportError:
            status = "Not installed"
            if name in ("PySide6", "PyAudioWPatch", "faster-whisper", "httpx", "numpy"):
                all_pass = False
                status += " (REQUIRED)"
            else:
                status += " (optional)"
            _check(name, False, status)
    print()

    # Summary
    print("=" * 60)
    if all_pass:
        print("  ✅ All critical checks passed!")
    else:
        print("  ❌ Some checks failed. See above for fix commands.")
    print("=" * 60)
    print()

    return 0 if all_pass else 1
