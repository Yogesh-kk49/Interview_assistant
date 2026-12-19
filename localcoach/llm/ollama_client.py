# Copyright (c) 2026 YK Product. All rights reserved.
"""Streaming Ollama HTTP client for LocalCoach.

Provides low-latency streaming chat with think-tag filtering, prompt caching,
model diagnostics, embedding computation, and question classification.
"""

from collections.abc import Callable
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any

import httpx

from localcoach.constants import LLM_NUM_CTX, validate_ollama_url
from localcoach.llm.think_filter import ThinkFilter
from localcoach.win_utils import hidden_subprocess_kwargs

logger = logging.getLogger(__name__)


class OllamaClient:
    """HTTP client for communicating with local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen3.5:4b",
        fallback_model: str = "gemma3:4b",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Initialize Ollama client.

        Args:
            base_url: Base URL of the Ollama server.
            model: Primary LLM model name.
            fallback_model: Fallback LLM model if primary returns empty output.
            transport: Optional custom HTTP transport (e.g. for testing).
        """
        self.base_url: str = validate_ollama_url(base_url)
        self.model: str = model
        self.fallback_model: str = fallback_model
        self._cancel_event: threading.Event = threading.Event()
        self._client: httpx.Client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=10.0),
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""
        try:
            self._client.close()
        except Exception as e:
            logger.debug(f"Error closing httpx client: {e}")

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def cancel_current(self) -> None:
        """Signal cancellation for any currently active chat stream."""
        self._cancel_event.set()

    def is_server_running(self) -> bool:
        """Check if local Ollama daemon is active and responding."""
        try:
            response = self._client.get("/api/tags", timeout=2.0)
            return response.status_code == 200
        except Exception:
            return False

    def ensure_server_running(self, timeout: float = 15.0) -> bool:
        """Ensure local Ollama service is running, launching it silently if necessary.

        If Ollama is already responding, returns True immediately.
        Otherwise, prefers launching 'ollama.exe serve' with CREATE_NO_WINDOW
        (without DETACHED_PROCESS so all llama-server child processes inherit
        the single invisible console and never flash terminal windows). Falls back
        to 'ollama app.exe' if CLI binary is not found.

        Args:
            timeout: Maximum seconds to wait for server startup.

        Returns:
            True if server is running and responding, False otherwise.
        """
        if self.is_server_running():
            logger.info("Ollama service is already running.")
            return True

        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            for cand in (
                os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
                r"C:\Program Files\Ollama\ollama.exe",
            ):
                if os.path.isfile(cand):
                    ollama_bin = cand
                    break

        proc: subprocess.Popen | None = None
        if ollama_bin:
            logger.info("Ollama is not running. Launching '%s serve' silently...", ollama_bin)
            try:
                proc = subprocess.Popen(
                    [ollama_bin, "serve"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    close_fds=True,
                    **hidden_subprocess_kwargs(),
                )
            except Exception as exc:
                logger.warning("Failed to launch '%s serve' (%s)", ollama_bin, exc)
                proc = None

        if proc is None:
            ollama_gui_app = None
            for cand in (
                os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"),
                r"C:\Program Files\Ollama\ollama app.exe",
            ):
                if os.path.isfile(cand):
                    ollama_gui_app = cand
                    break

            if not ollama_gui_app:
                logger.warning("Ollama executable not found in PATH or standard directories.")
                return False

            logger.info("Launching Ollama GUI application: %s", ollama_gui_app)
            try:
                proc = subprocess.Popen(
                    [ollama_gui_app],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    close_fds=True,
                )
            except Exception as exc:
                logger.error("Failed to launch Ollama process: %s", exc)
                return False

        # Wait for the service to start responding
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.is_server_running():
                logger.info("Ollama server started successfully.")
                return True
            if proc is not None and proc.poll() is not None:
                # Child exited early (e.g., another instance won the port race); check once more
                time.sleep(0.25)
                if self.is_server_running():
                    logger.info("Ollama server is responding.")
                    return True
                logger.warning("Ollama process exited early with code %s.", proc.returncode)
                return False
            time.sleep(0.4)

        logger.warning("Timed out after %.1fs waiting for Ollama server to respond.", timeout)
        return False

    def ensure_model_available(
        self,
        model: str,
        on_status: Callable[[str], None] | None = None,
    ) -> bool:
        """Check if model exists in Ollama; if not, pull it automatically.

        Args:
            model: Name of model to verify or pull.
            on_status: Optional callback to notify caller of progress.

        Returns:
            True if model is available or successfully pulled, False otherwise.
        """
        if self.check_model(model):
            logger.info("Model '%s' is already installed in Ollama.", model)
            return True

        logger.info("Model '%s' not found locally. Initiating automatic pull...", model)
        if on_status:
            on_status(f"Downloading model {model}...")

        pulled = self.pull_model(model)
        if pulled:
            logger.info("Successfully pulled model '%s'.", model)
            if on_status:
                on_status(f"Model {model} ready!")
            return True

        logger.error("Failed to pull model '%s'.", model)
        return False

    def check_model(self, model: str) -> bool:
        """Check if a specific model exists in local Ollama storage.

        Args:
            model: Name of the model to check.

        Returns:
            True if model is installed, False otherwise.
        """
        try:
            response = self._client.post("/api/show", json={"model": model})
            if response.status_code == 200:
                return True
            # Older Ollama versions may expect 'name'
            response = self._client.post("/api/show", json={"name": model})
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"Error checking model {model}: {e}")
            return False

    def pull_model(self, model: str) -> bool:
        """Pull a model to local Ollama storage.

        Args:
            model: Name of the model to pull.

        Returns:
            True if successfully pulled, False otherwise.
        """
        try:
            logger.info(f"Pulling model: {model}...")
            response = self._client.post(
                "/api/pull",
                json={"model": model, "stream": False},
                timeout=600.0,
            )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Failed to pull model {model}: {e}")
            return False

    def list_running(self) -> list[dict[str, Any]]:
        """List currently loaded models in Ollama memory/VRAM.

        Returns:
            List of model status dictionaries from /api/ps.
        """
        try:
            response = self._client.get("/api/ps")
            if response.status_code == 200:
                data = response.json()
                return data.get("models", [])
            return []
        except Exception as e:
            logger.warning(f"Failed to query running models: {e}")
            return []

    def embed(self, text: str, model: str = "nomic-embed-text") -> list[float]:
        """Compute embedding vector for text using Ollama embed endpoint.

        Args:
            text: Input string to embed.
            model: Embedding model name.

        Returns:
            List of float values representing embedding vector.
        """
        if not text.strip():
            return []

        # Try Ollama v0.1.34+ /api/embed first
        try:
            response = self._client.post(
                "/api/embed",
                json={"model": model, "input": text},
                timeout=15.0,
            )
            if response.status_code == 200:
                data = response.json()
                embeddings = data.get("embeddings", [])
                if embeddings and isinstance(embeddings, list):
                    return [float(x) for x in embeddings[0]]
        except Exception as e:
            logger.debug(f"POST /api/embed failed, trying /api/embeddings: {e}")

        # Fallback to legacy /api/embeddings
        try:
            response = self._client.post(
                "/api/embeddings",
                json={"model": model, "prompt": text},
                timeout=15.0,
            )
            if response.status_code == 200:
                data = response.json()
                embedding = data.get("embedding", [])
                return [float(x) for x in embedding]
        except Exception as e:
            logger.error(f"Embedding failed for model {model}: {e}")

        return []

    def prime_model(self, messages: list[dict[str, str]]) -> None:
        """Send a minimal request to warm up the model and cache prompt prefix.

        Args:
            messages: Message history containing system message and context.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": {
                "num_predict": 1,
                "num_ctx": LLM_NUM_CTX,
            },
        }
        try:
            response = self._client.post("/api/chat", json=payload, timeout=30.0)
            if response.status_code == 400 and "think" in response.text.lower():
                payload.pop("think", None)
                self._client.post("/api/chat", json=payload, timeout=30.0)
            logger.info("Model primed and prompt cache loaded successfully.")
        except Exception as e:
            logger.warning(f"Model priming failed: {e}")

    def classify_question(self, text: str) -> dict[str, Any]:
        """Classify whether transcription text is an interview question and determine type.

        Args:
            text: Transcribed speech text.

        Returns:
            Dictionary with keys 'is_question' (bool) and 'type' (str).
        """
        default_res = {"is_question": True, "type": "other"}
        if not text.strip():
            return {"is_question": False, "type": "other"}

        system_instruction = (
            "You are an interview question classifier. Given the transcript, respond ONLY with JSON: "
            '{"is_question": bool, "type": "technical"|"coding"|"sql"|"selenium"|"api_testing"|'
            '"behavioural"|"system_design"|"hr"|"other"}'
        )
        prompt = f'Transcript: "{text.strip()}"'

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": "json",
            "think": False,
            "options": {
                "num_predict": 4,
                "temperature": 0.0,
            },
        }

        try:
            response = self._client.post("/api/chat", json=payload, timeout=5.0)
            if response.status_code == 400 and "think" in response.text.lower():
                payload.pop("think", None)
                response = self._client.post("/api/chat", json=payload, timeout=5.0)

            if response.status_code != 200:
                return default_res

            raw_content = response.json().get("message", {}).get("content", "")
            if not raw_content:
                return default_res

            # Try parsing complete JSON
            try:
                parsed = json.loads(raw_content)
                if isinstance(parsed, dict):
                    return {
                        "is_question": bool(parsed.get("is_question", True)),
                        "type": str(parsed.get("type", "other")).lower(),
                    }
            except Exception:
                pass

            # Fallback regex parsing if truncated by num_predict
            is_q_match = re.search(r'"is_question"\s*:\s*(true|false)', raw_content, re.IGNORECASE)
            type_match = re.search(r'"type"\s*:\s*"([a-zA-Z_]+)"', raw_content, re.IGNORECASE)

            is_q = is_q_match.group(1).lower() == "true" if is_q_match else True
            q_type = type_match.group(1).lower() if type_match else "other"
            return {"is_question": is_q, "type": q_type}

        except Exception as e:
            logger.debug(f"Question classification error: {e}")
            return default_res

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        num_predict: int = 110,
        temperature: float = 0.3,
        on_token: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Stream chat completion from Ollama with ThinkFilter and fallbacks.

        Args:
            messages: List of chat messages.
            num_predict: Maximum tokens to generate (default 110).
            temperature: Sampling temperature (default 0.3).
            on_token: Callback invoked with each clean non-think text chunk.
            cancel_event: Event to cancel streaming prematurely.

        Returns:
            Complete filtered response string.
        """
        self._cancel_event.clear()

        # Primary attempt with configured model
        result = self._execute_chat_stream(
            model_name=self.model,
            messages=messages,
            num_predict=num_predict,
            temperature=temperature,
            on_token=on_token,
            cancel_event=cancel_event,
            include_think=True,
        )

        # Check if cancelled
        is_cancelled = (cancel_event is not None and cancel_event.is_set()) or self._cancel_event.is_set()
        if is_cancelled:
            return result

        # If primary stream finished with no visible text, retry once with fallback model
        if not result.strip() and self.fallback_model and self.fallback_model != self.model:
            logger.warning(
                f"Primary model '{self.model}' produced no visible text. "
                f"Retrying with fallback model '{self.fallback_model}'..."
            )
            result = self._execute_chat_stream(
                model_name=self.fallback_model,
                messages=messages,
                num_predict=num_predict,
                temperature=temperature,
                on_token=on_token,
                cancel_event=cancel_event,
                include_think=True,
            )

            if not result.strip():
                return "[Error: Model produced no response.]"

        return result

    def _execute_chat_stream(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        num_predict: int,
        temperature: float,
        on_token: Callable[[str], None] | None,
        cancel_event: threading.Event | None,
        include_think: bool,
    ) -> str:
        """Internal worker to execute streaming request against Ollama."""
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "keep_alive": -1,
            "options": {
                "num_predict": num_predict,
                "num_ctx": LLM_NUM_CTX,
                "temperature": temperature,
            },
        }
        if include_think:
            payload["think"] = False

        filter_obj = ThinkFilter()
        collected_chunks: list[str] = []

        try:
            with self._client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code == 400 and include_think:
                    err_body = response.read().decode("utf-8", errors="replace")
                    if "think" in err_body.lower():
                        logger.info("Ollama 400 on 'think' parameter, retrying without 'think' field...")
                        return self._execute_chat_stream(
                            model_name=model_name,
                            messages=messages,
                            num_predict=num_predict,
                            temperature=temperature,
                            on_token=on_token,
                            cancel_event=cancel_event,
                            include_think=False,
                        )

                response.raise_for_status()

                for line in response.iter_lines():
                    if (cancel_event is not None and cancel_event.is_set()) or self._cancel_event.is_set():
                        logger.info("Streaming chat cancelled by user.")
                        break

                    if not line:
                        continue

                    try:
                        chunk_json = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    # IMPORTANT: NEVER read or display chunk_json.get("message", {}).get("thinking")
                    message_obj = chunk_json.get("message", {})
                    content_chunk = message_obj.get("content", "")

                    if content_chunk:
                        filtered = filter_obj.feed(content_chunk)
                        if filtered:
                            collected_chunks.append(filtered)
                            if on_token:
                                on_token(filtered)

            # Flush any remaining text held in the filter buffer
            pending = filter_obj.get_pending()
            if pending:
                collected_chunks.append(pending)
                if on_token:
                    on_token(pending)

        except httpx.HTTPError as e:
            logger.error(f"HTTP streaming error with model {model_name}: {e}")
            if not collected_chunks:
                return ""

        return "".join(collected_chunks)

    def self_test(self, model: str | None = None) -> dict[str, Any]:
        """Perform a diagnostic self-test measuring latency, throughput, and GPU utilization.

        Args:
            model: Optional model name to test (defaults to self.model).

        Returns:
            Dictionary with keys:
                - model: str
                - thinking_detected: bool
                - first_token_ms: float
                - tokens_per_sec: float
                - gpu_percent: str
                - passed: bool
        """
        test_model = model or self.model
        probe_messages = [{"role": "user", "content": "Respond with the single word: Ready."}]

        t_start = time.perf_counter()
        first_token_time: float | None = None
        token_count = 0
        thinking_detected = False

        payload: dict[str, Any] = {
            "model": test_model,
            "messages": probe_messages,
            "stream": True,
            "think": False,
            "keep_alive": -1,
            "options": {
                "num_predict": 20,
                "temperature": 0.0,
            },
        }

        try:
            with self._client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code == 400:
                    err_body = response.read().decode("utf-8", errors="replace")
                    if "think" in err_body.lower():
                        payload.pop("think", None)
                        with self._client.stream("POST", "/api/chat", json=payload) as resp2:
                            resp2.raise_for_status()
                            for line in resp2.iter_lines():
                                if not line:
                                    continue
                                chunk = json.loads(line)
                                msg = chunk.get("message", {})
                                if msg.get("thinking") or "<think>" in msg.get("content", ""):
                                    thinking_detected = True
                                content = msg.get("content", "")
                                if content:
                                    if first_token_time is None:
                                        first_token_time = time.perf_counter()
                                    token_count += 1
                else:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        msg = chunk.get("message", {})
                        if msg.get("thinking") or "<think>" in msg.get("content", ""):
                            thinking_detected = True
                        content = msg.get("content", "")
                        if content:
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                            token_count += 1

            t_end = time.perf_counter()
        except Exception as e:
            logger.error(f"Self-test execution failed: {e}")
            return {
                "model": test_model,
                "thinking_detected": False,
                "first_token_ms": 0.0,
                "tokens_per_sec": 0.0,
                "gpu_percent": "0% GPU",
                "passed": False,
            }

        first_token_ms = ((first_token_time - t_start) * 1000.0) if first_token_time else 0.0
        generation_duration = max(0.001, t_end - (first_token_time or t_start))
        tokens_per_sec = token_count / generation_duration

        # Check GPU offload percentage via /api/ps
        gpu_percent = "Unknown"
        running_models = self.list_running()
        for rm in running_models:
            if rm.get("model") == test_model or rm.get("name") == test_model:
                if rm.get("processor"):
                    gpu_percent = str(rm["processor"])
                elif rm.get("size_vram"):
                    size_vram = rm.get("size_vram", 0)
                    total_size = rm.get("size", 1)
                    if total_size > 0 and size_vram > 0:
                        pct = min(100.0, (size_vram / total_size) * 100.0)
                        gpu_percent = f"{pct:.0f}% GPU"
                    else:
                        gpu_percent = "100% GPU"
                else:
                    gpu_percent = "100% GPU"
                break

        passed = (first_token_time is not None) and (not thinking_detected) and (token_count > 0)

        return {
            "model": test_model,
            "thinking_detected": thinking_detected,
            "first_token_ms": round(first_token_ms, 2),
            "tokens_per_sec": round(tokens_per_sec, 2),
            "gpu_percent": gpu_percent,
            "passed": passed,
        }
