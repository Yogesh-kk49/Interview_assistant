# Copyright (c) 2026 YK Product. All rights reserved.
"""Latency measurement tool for LocalCoach."""
import logging
import statistics
import time

logger = logging.getLogger(__name__)

# Sample questions for latency testing
SAMPLE_QUESTIONS = [
    ("What is the difference between a list and a tuple in Python?", "technical"),
    ("Tell me about a time you had to deal with a difficult team member.", "behavioural"),
    ("Write a function to reverse a linked list.", "coding"),
    ("Write a SQL query to find the second highest salary.", "sql"),
    ("How do you handle dynamic elements in Selenium?", "selenium"),
    ("How do you test a REST API using Postman?", "api_testing"),
    ("Why do you want to work here?", "hr"),
    ("Design a URL shortener like bit.ly.", "system_design"),
    ("What are the SOLID principles?", "technical"),
    ("Describe a situation where you had to meet a tight deadline.", "behavioural"),
]


def run_latency(config=None, **kwargs) -> int:
    """Measure per-stage latency for answer generation."""
    import sys
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print()
    print("=" * 70)
    print("  LocalCoach Latency Measurement")
    print("=" * 70)
    print()

    try:
        from localcoach.config import Config
        from localcoach.llm.ollama_client import OllamaClient
        from localcoach.llm.prompt_templates import build_system_message, build_question_prompt
        from localcoach.detection.question_detector import QuestionDetector
        from localcoach.constants import (
            DEFAULT_OLLAMA_URL, DEFAULT_MODEL, FALLBACK_MODEL,
            LLM_NUM_PREDICT_ANSWER, LLM_TEMPERATURE,
        )

        config = Config.load()

        client = OllamaClient(
            base_url=getattr(config, 'ollama_url', DEFAULT_OLLAMA_URL),
            model=getattr(config, 'model', DEFAULT_MODEL),
            fallback_model=getattr(config, 'fallback_model', FALLBACK_MODEL),
        )

        detector = QuestionDetector(ollama_client=None)  # Rule-based only for speed

        # Build system message
        system_msg = build_system_message("", "", "medium")

        # Verify Ollama is reachable
        print("  Checking Ollama connectivity...")
        try:
            client.list_running()
        except Exception as e:
            print(f"  ❌ Cannot connect to Ollama: {e}")
            print(f"  Fix: Start Ollama with: ollama serve")
            return 1

        # Prime model
        print(f"  Priming model {getattr(config, 'model', DEFAULT_MODEL)}...")
        try:
            client.prime_model([{"role": "system", "content": system_msg}])
        except Exception as e:
            print(f"  ⚠ Prime failed: {e}")

        print(f"  Running {len(SAMPLE_QUESTIONS)} sample questions...")
        print()

        # Headers
        header = (
            f"  {'#':<3} {'Type':<15} {'Detection':<12} {'1st Token':<12} "
            f"{'1st Word':<12} {'Full':<12} {'Tok/s':<8}"
        )
        print(header)
        print(f"  {'-'*3} {'-'*14} {'-'*11} {'-'*11} {'-'*11} {'-'*11} {'-'*7}")

        timings = {
            'detection_ms': [],
            'first_token_ms': [],
            'first_word_ms': [],
            'full_answer_ms': [],
            'tokens_per_sec': [],
        }

        for i, (question, qtype) in enumerate(SAMPLE_QUESTIONS):
            try:
                # Detection timing
                det_start = time.perf_counter()
                result = detector.detect(question, speaker="interviewer")
                det_ms = (time.perf_counter() - det_start) * 1000

                # Build messages
                messages = [{"role": "system", "content": system_msg}]
                question_msgs = build_question_prompt(
                    question=question,
                    question_type=qtype,
                    history=[],
                    retrieved_chunks=[],
                )
                messages.extend(question_msgs)

                # LLM timing
                first_token_time = None
                first_word_time = None
                token_count = 0
                answer = ""
                llm_start = time.perf_counter()

                def on_token(token: str):
                    nonlocal first_token_time, first_word_time, token_count, answer
                    now = time.perf_counter()
                    token_count += 1
                    answer += token

                    if first_token_time is None:
                        first_token_time = now
                    if first_word_time is None and token.strip():
                        first_word_time = now

                full_answer = client.chat_stream(
                    messages=messages,
                    num_predict=LLM_NUM_PREDICT_ANSWER,
                    temperature=LLM_TEMPERATURE,
                    on_token=on_token,
                )

                llm_end = time.perf_counter()

                ft_ms = ((first_token_time or llm_end) - llm_start) * 1000
                fw_ms = ((first_word_time or llm_end) - llm_start) * 1000
                full_ms = (llm_end - llm_start) * 1000

                gen_time = llm_end - (first_token_time or llm_start)
                tps = token_count / gen_time if gen_time > 0 else 0

                timings['detection_ms'].append(det_ms)
                timings['first_token_ms'].append(ft_ms)
                timings['first_word_ms'].append(fw_ms)
                timings['full_answer_ms'].append(full_ms)
                timings['tokens_per_sec'].append(tps)

                print(
                    f"  {i+1:<3} {qtype:<15} {det_ms:<12.1f} {ft_ms:<12.1f} "
                    f"{fw_ms:<12.1f} {full_ms:<12.1f} {tps:<8.1f}"
                )

            except Exception as e:
                print(f"  {i+1:<3} {qtype:<15} ERROR: {e}")

        # Statistics
        print()
        print("=" * 70)
        print("  Latency Statistics")
        print("=" * 70)
        print()

        stat_header = f"  {'Metric':<25} {'p50':<12} {'p90':<12} {'Min':<12} {'Max':<12}"
        print(stat_header)
        print(f"  {'-'*24} {'-'*11} {'-'*11} {'-'*11} {'-'*11}")

        metric_labels = {
            'detection_ms': 'Question Detection',
            'first_token_ms': 'LLM First Token',
            'first_word_ms': 'First Visible Word',
            'full_answer_ms': 'Full Answer',
            'tokens_per_sec': 'Tokens/sec',
        }

        for key, label in metric_labels.items():
            vals = timings[key]
            if vals:
                p50 = statistics.median(vals)
                p90 = sorted(vals)[int(len(vals) * 0.9)] if len(vals) >= 2 else max(vals)
                vmin = min(vals)
                vmax = max(vals)

                unit = "ms" if "ms" in key else "t/s"
                print(
                    f"  {label:<25} {p50:<12.1f} {p90:<12.1f} "
                    f"{vmin:<12.1f} {vmax:<12.1f} {unit}"
                )

        print()

        # Target assessment
        print("  Target Assessment:")
        target_3s = 3000  # 3 seconds in ms
        fw_vals = timings['first_word_ms']
        if fw_vals:
            fw_p90 = sorted(fw_vals)[int(len(fw_vals) * 0.9)] if len(fw_vals) >= 2 else max(fw_vals)

            # Note: this is LLM-only. Add ~1000-1500ms for STT in real usage
            stt_estimate_ms = 1200  # Estimated STT time for 10s question
            total_p90 = fw_p90 + stt_estimate_ms

            if total_p90 <= target_3s:
                print(f"  ✅ Estimated p90 end-to-end (LLM {fw_p90:.0f}ms + STT ~{stt_estimate_ms}ms): "
                      f"~{total_p90:.0f}ms <= {target_3s}ms target")
            else:
                print(f"  ⚠ Estimated p90 end-to-end (LLM {fw_p90:.0f}ms + STT ~{stt_estimate_ms}ms): "
                      f"~{total_p90:.0f}ms > {target_3s}ms target")

                # Identify bottleneck
                ft_p90 = sorted(timings['first_token_ms'])[
                    int(len(timings['first_token_ms']) * 0.9)
                ] if len(timings['first_token_ms']) >= 2 else max(timings['first_token_ms'])

                if ft_p90 > 600:
                    print(f"    Bottleneck: LLM first token ({ft_p90:.0f}ms) - model may not be fully on GPU")
                    print(f"    Fix: Run 'ollama ps' and check '100% GPU'. If not, reduce model size.")
                elif stt_estimate_ms > 1500:
                    print(f"    Bottleneck: STT processing - try 'large-v3-turbo' backend")
                else:
                    print(f"    Multiple factors contributing. Run 'python -m localcoach benchmark' for STT details.")

        tps_vals = timings['tokens_per_sec']
        if tps_vals:
            tps_p50 = statistics.median(tps_vals)
            if tps_p50 >= 35:
                print(f"  ✅ Token throughput p50: {tps_p50:.1f} tok/s >= 35 target")
            else:
                print(f"  ⚠ Token throughput p50: {tps_p50:.1f} tok/s < 35 target")
                print(f"    Check: ollama ps (should show 100% GPU)")

        print()
        print("  Note: These are LLM-only timings. Real end-to-end latency includes")
        print("  STT processing (~1-2s) and endpoint wait (~0.55s).")
        print("  Run the full pipeline to measure actual end-to-end performance.")
        print()

        return 0

    except ImportError as e:
        print(f"  ❌ Import error: {e}")
        print(f"  Fix: pip install -r requirements.txt")
        return 1
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return 1
