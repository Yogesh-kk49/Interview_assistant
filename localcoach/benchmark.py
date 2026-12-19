# Copyright (c) 2026 YK Product. All rights reserved.
"""STT benchmark tool for LocalCoach."""
import logging
import sys
import time
import numpy as np

logger = logging.getLogger(__name__)


def _generate_test_audio(duration_sec: float = 5.0, sample_rate: int = 16000) -> np.ndarray:
    """Generate synthetic test audio resembling speech patterns."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec))
    # Multi-frequency mix simulating speech formants
    audio = (
        0.3 * np.sin(2 * np.pi * 150 * t) +   # F0 fundamental
        0.2 * np.sin(2 * np.pi * 500 * t) +   # F1
        0.15 * np.sin(2 * np.pi * 1500 * t) +  # F2
        0.1 * np.sin(2 * np.pi * 2500 * t) +   # F3
        0.05 * np.random.randn(len(t))          # noise
    )
    # Amplitude modulation to simulate syllables
    envelope = np.clip(np.sin(2 * np.pi * 4 * t) * 0.5 + 0.5, 0.05, 1.0)
    audio = (audio * envelope * 0.8).astype(np.float32)
    return audio


def run_benchmark(config=None, seconds: int = 5, backend=None) -> int:
    """Benchmark all installed STT backends and print results."""
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print()
    print("=" * 70)
    print("  LocalCoach STT Benchmark")
    print("=" * 70)
    print()

    # Setup CUDA
    try:
        from localcoach.stt.cuda_setup import setup_cuda_dlls
        cuda_info = setup_cuda_dlls()
        cuda_available = cuda_info.get('cuda_available', False)
        print(f"  CUDA available: {'Yes' if cuda_available else 'No'}")
    except Exception:
        cuda_available = False
        print("  CUDA available: No")

    # Generate test audio of different durations
    test_durations = [3.0, 5.0, 10.0]
    test_audios = {}
    for dur in test_durations:
        test_audios[dur] = _generate_test_audio(dur, 16000)
    print(f"  Test audio durations: {test_durations}")
    print()

    # Find available backends
    backends = []

    try:
        from localcoach.stt.faster_whisper_backend import FasterWhisperCPUBackend
        cpu = FasterWhisperCPUBackend()
        if cpu.is_available():
            backends.append(("faster-whisper small.en (CPU int8)", cpu))
    except ImportError:
        pass

    if cuda_available:
        try:
            from localcoach.stt.faster_whisper_backend import FasterWhisperBackend

            # distil-large-v3
            dlv3 = FasterWhisperBackend(
                model_name='distil-large-v3', device='cuda',
                compute_type='float16', beam_size=5
            )
            if dlv3.is_available():
                backends.append(("faster-whisper distil-large-v3 (GPU fp16)", dlv3))

            # large-v3-turbo
            turbo = FasterWhisperBackend(
                model_name='large-v3-turbo', device='cuda',
                compute_type='float16', beam_size=5
            )
            if turbo.is_available():
                backends.append(("faster-whisper large-v3-turbo (GPU fp16)", turbo))
        except ImportError:
            pass

    try:
        from localcoach.stt.parakeet_backend import ParakeetBackend
        pk = ParakeetBackend(use_gpu=cuda_available)
        if pk.is_available():
            backends.append(("Parakeet TDT 0.6B", pk))
    except ImportError:
        pass

    if not backends:
        print("  ❌ No STT backends available!")
        print("  Fix: pip install faster-whisper")
        return 1

    print(f"  Found {len(backends)} backend(s)")
    print()

    # Run benchmarks
    print(f"  {'Backend':<45} {'Duration':<10} {'Time':<10} {'RTF':<8} {'Text'}")
    print(f"  {'-'*45} {'-'*9} {'-'*9} {'-'*7} {'-'*30}")

    results = []

    for name, backend in backends:
        for dur, audio in test_audios.items():
            try:
                # Warm-up run
                if dur == test_durations[0]:
                    try:
                        backend.transcribe(audio[:16000], sample_rate=16000)
                    except Exception:
                        pass

                # Timed run
                start = time.perf_counter()
                result = backend.transcribe(audio, sample_rate=16000)
                elapsed = time.perf_counter() - start

                rtf = elapsed / dur  # Real-time factor (< 1.0 = faster than real-time)
                text_preview = result.text[:30] + "..." if len(result.text) > 30 else result.text

                print(f"  {name:<45} {dur:<10.1f} {elapsed:<10.2f} {rtf:<8.3f} {text_preview}")

                results.append({
                    'backend': name,
                    'audio_duration': dur,
                    'processing_time': elapsed,
                    'rtf': rtf,
                    'text': result.text,
                })

            except Exception as e:
                print(f"  {name:<45} {dur:<10.1f} ERROR: {e}")

        # Unload to free memory for next backend
        try:
            backend.unload()
        except Exception:
            pass

        print()

    # Summary
    print("=" * 70)
    print("  Summary")
    print("=" * 70)
    print()

    if results:
        # Group by backend
        backend_names = list(dict.fromkeys(r['backend'] for r in results))
        for bname in backend_names:
            br = [r for r in results if r['backend'] == bname]
            avg_rtf = sum(r['rtf'] for r in br) / len(br)
            print(f"  {bname}")
            print(f"    Average RTF: {avg_rtf:.3f} ({'faster' if avg_rtf < 1.0 else 'slower'} than real-time)")
            print()

        # Recommendation
        best = min(backend_names, key=lambda n: sum(
            r['rtf'] for r in results if r['backend'] == n
        ) / max(1, len([r for r in results if r['backend'] == n])))
        print(f"  🏆 Recommended backend: {best}")
    print()

    return 0
