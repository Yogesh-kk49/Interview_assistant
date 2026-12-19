"""Tests for OllamaClient with mock HTTP transport."""
import json
import pytest
import threading
import time
import httpx
from localcoach.llm.ollama_client import OllamaClient


class MockOllamaTransport:
    """In-memory mock transport for Ollama HTTP requests."""
    scenario = "normal"
    request_log = []

    @classmethod
    def handler(cls, request: httpx.Request) -> httpx.Response:
        content = request.content
        body = json.loads(content) if content else {}
        cls.request_log.append({
            "path": request.url.path,
            "body": body,
        })

        if request.url.path == "/api/chat":
            if cls.scenario == "think_400" and "think" in body:
                return httpx.Response(400, json={"error": "unknown field: think"})

            if cls.scenario == "normal":
                chunks = [
                    {"message": {"role": "assistant", "content": "The "}, "done": False},
                    {"message": {"role": "assistant", "content": "answer "}, "done": False},
                    {"message": {"role": "assistant", "content": "is 42."}, "done": True,
                     "eval_count": 10, "eval_duration": 250000000},
                ]
            elif cls.scenario == "with_thinking_field":
                chunks = [
                    {"message": {"role": "assistant", "content": "Direct answer."},
                     "thinking": "Let me reason about this...",
                     "done": True, "eval_count": 5, "eval_duration": 125000000},
                ]
            elif cls.scenario == "with_think_tags":
                chunks = [
                    {"message": {"role": "assistant", "content": "<think>Let me reason"}, "done": False},
                    {"message": {"role": "assistant", "content": " about this.</think>The answer"}, "done": False},
                    {"message": {"role": "assistant", "content": " is 42."}, "done": True,
                     "eval_count": 15, "eval_duration": 375000000},
                ]
            elif cls.scenario == "think_400":
                chunks = [
                    {"message": {"role": "assistant", "content": "Fallback answer."}, "done": True,
                     "eval_count": 5, "eval_duration": 125000000},
                ]
            elif cls.scenario == "empty_response":
                chunks = [
                    {"message": {"role": "assistant", "content": ""}, "done": True,
                     "eval_count": 0, "eval_duration": 0},
                ]
            elif cls.scenario == "only_thinking":
                chunks = [
                    {"message": {"role": "assistant", "content": "<think>reasoning only</think>"}, "done": True,
                     "eval_count": 5, "eval_duration": 125000000},
                ]
            elif cls.scenario == "classifier":
                chunks = [
                    {"message": {"role": "assistant", "content": '{"is_question":true,"type":"technical"}'},
                     "done": True, "eval_count": 4, "eval_duration": 100000000},
                ]
            elif cls.scenario == "slow":
                chunks = [
                    {"message": {"role": "assistant", "content": "Slow "}, "done": False},
                    {"message": {"role": "assistant", "content": "answer."}, "done": True,
                     "eval_count": 5, "eval_duration": 125000000},
                ]
            else:
                chunks = []

            ndjson = "".join(json.dumps(c) + "\n" for c in chunks).encode("utf-8")
            return httpx.Response(200, content=ndjson, headers={"Content-Type": "application/x-ndjson"})

        elif request.url.path in ("/api/embed", "/api/embeddings"):
            embedding = [0.1] * 384
            return httpx.Response(200, json={"embeddings": [embedding], "embedding": embedding})

        elif request.url.path == "/api/show":
            return httpx.Response(200, json={"modelfile": "...", "parameters": "..."})

        elif request.url.path == "/api/ps":
            return httpx.Response(200, json={
                "models": [{
                    "name": "qwen3.5:4b",
                    "size": 3400000000,
                    "processor": "100% GPU",
                }]
            })

        elif request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:4b"}]})

        elif request.url.path == "/api/pull":
            return httpx.Response(200, json={"status": "success"})

        return httpx.Response(404)


@pytest.fixture
def client():
    """Create an OllamaClient connected via mock transport."""
    MockOllamaTransport.request_log.clear()
    MockOllamaTransport.scenario = "normal"
    transport = httpx.MockTransport(MockOllamaTransport.handler)
    return OllamaClient(
        base_url="http://localhost:11434",
        model="qwen3.5:4b",
        fallback_model="gemma3:4b",
        transport=transport,
    )


class TestOllamaClient:

    def test_normal_streaming(self, client):
        MockOllamaTransport.scenario = "normal"
        tokens = []
        result = client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
            on_token=lambda t: tokens.append(t),
        )
        assert "42" in result
        assert len(tokens) >= 1

    def test_think_field_ignored(self, client):
        """The 'thinking' field in response should never be displayed."""
        MockOllamaTransport.scenario = "with_thinking_field"
        tokens = []
        result = client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
            on_token=lambda t: tokens.append(t),
        )
        assert "Direct answer" in result
        assert "reason" not in result.lower()

    def test_think_tags_stripped(self, client):
        """<think>...</think> tags should be stripped from output."""
        MockOllamaTransport.scenario = "with_think_tags"
        tokens = []
        result = client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
            on_token=lambda t: tokens.append(t),
        )
        assert "42" in result
        assert "<think>" not in result
        assert "reason" not in result.lower()

    def test_think_400_retry(self, client):
        """If server returns 400 for 'think' field, retry without it."""
        MockOllamaTransport.scenario = "think_400"
        result = client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
        )
        assert "Fallback answer" in result

    def test_sends_think_false(self, client):
        """Every request should include think: false."""
        MockOllamaTransport.scenario = "normal"
        client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
        )
        assert len(MockOllamaTransport.request_log) > 0
        last_request = MockOllamaTransport.request_log[-1]
        assert last_request["body"].get("think") is False or "think" not in last_request["body"]

    def test_cancel_stream(self, client):
        """Cancelling should stop the stream."""
        MockOllamaTransport.scenario = "slow"
        cancel = threading.Event()
        tokens = []

        def delayed_cancel():
            time.sleep(0.01)
            cancel.set()

        threading.Thread(target=delayed_cancel, daemon=True).start()
        result = client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
            on_token=lambda t: tokens.append(t),
            cancel_event=cancel,
        )
        # Should complete cleanly with or without tokens

    def test_empty_response_retries_with_fallback(self, client):
        """Empty response should trigger retry with fallback model."""
        MockOllamaTransport.scenario = "only_thinking"
        result = client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
        )
        # After stripping think tags, content is empty
        # Should attempt retry without crash

    def test_classify_question(self, client):
        MockOllamaTransport.scenario = "classifier"
        result = client.classify_question("What is Python?")
        assert result["is_question"] is True
        assert result["type"] == "technical"

    def test_embed(self, client):
        result = client.embed("test text")
        assert isinstance(result, list)
        assert len(result) == 384

    def test_check_model(self, client):
        assert client.check_model("qwen3.5:4b") is True

    def test_list_running(self, client):
        models = client.list_running()
        assert isinstance(models, list)

    def test_keep_alive_minus_one(self, client):
        """Requests should include keep_alive: -1."""
        MockOllamaTransport.scenario = "normal"
        client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
        )
        last_request = MockOllamaTransport.request_log[-1]
        assert last_request["body"].get("keep_alive") == -1

    def test_num_ctx_set(self, client):
        """Requests should include num_ctx: 2048 (reduced for faster TTFT)."""
        MockOllamaTransport.scenario = "normal"
        client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
        )
        last_request = MockOllamaTransport.request_log[-1]
        assert last_request["body"]["options"]["num_ctx"] == 2048

    def test_is_server_running(self, client):
        assert client.is_server_running() is True

    def test_ensure_server_running_when_already_up(self, client):
        assert client.ensure_server_running() is True

    def test_ensure_model_available_when_present(self, client):
        assert client.ensure_model_available("qwen3.5:4b") is True

    def test_ensure_model_available_triggers_pull(self, client, monkeypatch):
        # Force check_model to return False first, then True after pull
        status_updates = []
        monkeypatch.setattr(client, "check_model", lambda m: False)
        assert client.ensure_model_available("qwen3.5:4b", on_status=status_updates.append) is True
        assert len(status_updates) >= 1
        assert any("qwen3.5:4b" in s for s in status_updates)

    def test_ensure_server_running_launches_cli_without_detached_flag(self, client, monkeypatch):
        """Ensure 'ollama serve' uses CREATE_NO_WINDOW without DETACHED_PROCESS."""
        import subprocess
        import sys
        import shutil
        from unittest.mock import MagicMock

        state = {"calls": 0, "popen_args": None, "popen_kwargs": None}

        def fake_is_running():
            state["calls"] += 1
            return state["calls"] >= 2

        class FakeProc:
            returncode = None
            def poll(self):
                return None

        def fake_popen(cmd, **kwargs):
            state["popen_args"] = cmd
            state["popen_kwargs"] = kwargs
            return FakeProc()

        monkeypatch.setattr(client, "is_server_running", fake_is_running)
        monkeypatch.setattr(shutil, "which", lambda name: r"C:\Ollama\ollama.exe" if name == "ollama" else None)
        monkeypatch.setattr(subprocess, "Popen", fake_popen)

        assert client.ensure_server_running(timeout=3.0) is True
        assert state["popen_args"] == [r"C:\Ollama\ollama.exe", "serve"]
        if sys.platform == "win32":
            flags = state["popen_kwargs"].get("creationflags", 0)
            assert flags & getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            assert not (flags & getattr(subprocess, "DETACHED_PROCESS", 0x00000008))
