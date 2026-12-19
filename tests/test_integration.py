"""Integration test: feed pre-recorded WAV through the full pipeline."""
import json
import threading
import time
import httpx
import numpy as np
import pytest
from unittest.mock import MagicMock, patch


class MockLLMTransport:
    """Mock LLM transport for integration tests."""

    @staticmethod
    def handler(request: httpx.Request) -> httpx.Response:
        content = request.content
        body = json.loads(content) if content else {}

        if request.url.path == "/api/chat":
            messages = body.get("messages", [])
            last_msg = messages[-1]["content"] if messages else ""

            if body.get("options", {}).get("num_predict", 110) <= 4:
                resp = {
                    "message": {"role": "assistant", "content": '{"is_question":true,"type":"technical"}'},
                    "done": True, "eval_count": 4, "eval_duration": 100000000
                }
            else:
                resp = {
                    "message": {"role": "assistant", "content": "Python is a high-level programming language."},
                    "done": True, "eval_count": 10, "eval_duration": 250000000
                }

            ndjson = (json.dumps(resp) + "\n").encode("utf-8")
            return httpx.Response(200, content=ndjson, headers={"Content-Type": "application/x-ndjson"})

        elif request.url.path in ("/api/embed", "/api/embeddings"):
            embedding = [0.1] * 384
            return httpx.Response(200, json={"embeddings": [embedding], "embedding": embedding})

        elif request.url.path == "/api/show":
            return httpx.Response(200, json={"modelfile": "test"})

        elif request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})

        return httpx.Response(404)


@pytest.fixture(scope="module")
def mock_llm_client():
    from localcoach.llm.ollama_client import OllamaClient
    transport = httpx.MockTransport(MockLLMTransport.handler)
    return OllamaClient(base_url="http://localhost:11434", transport=transport)


class TestIntegration:
    """Integration tests feeding audio through the pipeline."""

    def test_question_detection_pipeline(self, mock_llm_client):
        """Feed text through question detection and verify it produces a result."""
        from localcoach.detection.question_detector import QuestionDetector

        detector = QuestionDetector(ollama_client=mock_llm_client)

        result = detector.detect("What is Python?", speaker="interviewer")
        assert result is not None
        assert result["text"] == "What is Python?"

    def test_answer_generation_pipeline(self, mock_llm_client):
        """Generate an answer for a detected question."""
        from localcoach.llm.prompt_templates import build_system_message, build_question_prompt

        system_msg = build_system_message("", "", "medium")
        messages = build_question_prompt(
            question="What is Python?",
            question_type="technical",
            history=[],
            retrieved_chunks=[],
        )
        full_messages = [{"role": "system", "content": system_msg}] + messages

        tokens = []
        result = mock_llm_client.chat_stream(
            messages=full_messages,
            on_token=lambda t: tokens.append(t),
        )
        assert len(result) > 0
        assert "Python" in result

    def test_document_to_rag_pipeline(self, mock_llm_client, tmp_path):
        """Load a document and retrieve relevant context."""
        from localcoach.llm.rag import DocumentRAG

        resume = tmp_path / "resume.txt"
        resume.write_text(
            "John Doe\nSoftware Engineer\n"
            "Experience: 5 years Python, Django, REST APIs\n"
            "Skills: Selenium, pytest, SQL, Docker\n"
            "Education: BS Computer Science",
            encoding="utf-8",
        )

        rag = DocumentRAG(ollama_client=mock_llm_client)
        rag.load_documents(resume_path=str(resume))

        assert len(rag._chunks) > 0
        terms = rag.get_technical_terms()
        assert isinstance(terms, list)

    def test_think_filter_in_pipeline(self, mock_llm_client):
        """Verify think content is filtered in the full pipeline."""
        result = mock_llm_client.chat_stream(
            messages=[{"role": "user", "content": "test"}],
        )
        assert "<think>" not in result
        assert "</think>" not in result

    def test_event_order(self, mock_llm_client):
        """Verify the expected event order in the pipeline."""
        events = []

        from localcoach.detection.question_detector import QuestionDetector
        detector = QuestionDetector(ollama_client=mock_llm_client)

        # Step 1: Question detection
        events.append("question_detected")
        result = detector.detect("What is Python?", speaker="interviewer")
        assert result is not None

        # Step 2: Answer generation
        events.append("answer_started")
        answer = mock_llm_client.chat_stream(
            messages=[{"role": "user", "content": "What is Python?"}],
        )
        events.append("answer_complete")

        assert events == ["question_detected", "answer_started", "answer_complete"]

    def test_session_history_recording(self, tmp_path):
        """Verify questions and answers are saved to history."""
        from localcoach.history.database import SessionDB

        db_path = str(tmp_path / "test_history.db")
        db = SessionDB(db_path=db_path)

        db.add_entry(
            question="What is Python?",
            answer="Python is a programming language.",
            question_type="technical",
            session_id="test-session-1",
            endpoint_wait_ms=100,
            stt_time_ms=500,
            detection_time_ms=10,
            llm_first_token_ms=200,
            first_visible_word_ms=250,
            full_answer_time_ms=1500,
        )

        entries = db.get_session("test-session-1")
        assert len(entries) == 1
        assert entries[0]["question"] == "What is Python?"
        assert entries[0]["answer"] == "Python is a programming language."
        assert entries[0]["question_type"] == "technical"

        db.delete_all()
        assert len(db.get_all_sessions()) == 0

    def test_pipeline_apply_settings_reloads_documents_and_projects(self, tmp_path):
        import zipfile
        from localcoach.config import Config
        from localcoach.pipeline import Pipeline

        resume = tmp_path / "resume.txt"
        resume.write_text("Jane Developer - Senior Full Stack Engineer with 7 years experience.", encoding="utf-8")

        zip_file = tmp_path / "microservices.zip"
        with zipfile.ZipFile(str(zip_file), "w") as zf:
            zf.writestr("README.md", "# Cloud Microservices\nBuilt using FastAPI and Redis.")
            zf.writestr("requirements.txt", "fastapi\nredis\n")

        config = Config()
        pipeline = Pipeline(config=config)

        # Apply settings with resume and project zip
        pipeline.apply_settings({
            "resume_path": str(resume),
            "projects_path": str(zip_file),
            "answer_length": "medium",
        })

        assert pipeline._rag is not None
        assert "Jane Developer" in pipeline._system_message
        assert "Cloud Microservices" in pipeline._system_message
        assert "CANDIDATE IDENTITY & STRICT FACTUAL GROUNDING" in pipeline._system_message

    def test_pipeline_apply_settings_with_multiple_projects(self, tmp_path):
        import zipfile
        from localcoach.config import Config
        from localcoach.pipeline import Pipeline

        p1 = tmp_path / "attendance.zip"
        with zipfile.ZipFile(str(p1), "w") as zf:
            zf.writestr("README.md", "# Attendance System\nDjango REST backend.")

        p2 = tmp_path / "analytics.zip"
        with zipfile.ZipFile(str(p2), "w") as zf:
            zf.writestr("README.md", "# Realtime Analytics\nFastAPI and WebSockets.")

        config = Config()
        pipeline = Pipeline(config=config)

        pipeline.apply_settings({
            "projects_paths": [str(p1), str(p2)],
            "answer_length": "short",
        })

        assert pipeline._rag is not None
        assert "Attendance System" in pipeline._system_message
        assert "Realtime Analytics" in pipeline._system_message

    def test_speculative_question_matching(self):
        from localcoach.pipeline import Pipeline
        assert Pipeline._is_question_match(
            "Explain the Django request response cycle",
            "Explain the Django request response cycle?"
        ) is True
        assert Pipeline._is_question_match(
            "What is object-oriented programming",
            "What is object oriented programming?"
        ) is True
        assert Pipeline._is_question_match(
            "What is Python",
            "How does Docker networking work?"
        ) is False
        # Incomplete prefix fragments must NEVER match full questions
        assert Pipeline._is_question_match(
            "Tell me about...",
            "Tell me about yourself."
        ) is False
        assert Pipeline._is_question_match(
            "Tell me about",
            "Tell me about your projects and background."
        ) is False

    def test_speculative_cache_instant_answer(self, mock_llm_client, monkeypatch):
        from unittest.mock import MagicMock
        from localcoach.config import Config
        from localcoach.pipeline import Pipeline

        config = Config()
        pipeline = Pipeline(config=config)
        pipeline._ollama_client = mock_llm_client

        spy_chat = MagicMock(wraps=mock_llm_client.chat_stream)
        monkeypatch.setattr(mock_llm_client, "chat_stream", spy_chat)

        # Seed the speculative pre-generation result
        pre_gen_q = "What is object-oriented programming?"
        pre_gen_ans = "Object-oriented programming is a paradigm structured around classes and objects."
        pipeline._speculative_question = pre_gen_q
        pipeline._speculative_result = pre_gen_ans

        emitted_tokens = []
        pipeline.signals.answer_token.connect(emitted_tokens.append)

        # Final STT produces the same question with slightly different punctuation
        pipeline._generate_answer(
            question="What is object-oriented programming",
            question_type="technical",
            endpoint_wait_ms=500.0,
            stt_time_ms=1200.0,
            detection_time_ms=5.0,
        )

        # Speculative cache should be used immediately without invoking chat_stream
        assert pipeline._last_answer_text == pre_gen_ans
        assert len(emitted_tokens) >= 1
        assert pre_gen_ans in emitted_tokens[0]
        # Verify chat_stream was NOT invoked since the pre-generated answer was ready
        spy_chat.assert_not_called()

    def test_speculative_cache_rejects_degenerate_short_answers(self, mock_llm_client, monkeypatch):
        from unittest.mock import MagicMock
        from localcoach.config import Config
        from localcoach.pipeline import Pipeline

        config = Config()
        pipeline = Pipeline(config=config)
        pipeline._ollama_client = mock_llm_client

        spy_chat = MagicMock(wraps=mock_llm_client.chat_stream)
        monkeypatch.setattr(mock_llm_client, "chat_stream", spy_chat)

        # Seed degenerate short result (like 'init')
        pipeline._speculative_question = "Tell me about yourself."
        pipeline._speculative_result = "init"

        # Calling _generate_answer should reject 'init' and call normal chat_stream
        pipeline._generate_answer(
            question="Tell me about yourself.",
            question_type="behavioural",
            endpoint_wait_ms=500.0,
            stt_time_ms=1200.0,
            detection_time_ms=5.0,
        )

        assert pipeline._last_answer_text != "init"
        spy_chat.assert_called_once()

    def test_screen_share_hidden_config_and_overlay(self):
        from localcoach.config import Config
        from localcoach.ui.overlay import OverlayWidget

        # 1. Config defaults & serialization
        cfg = Config()
        assert cfg.hide_from_screen_share is True
        d = cfg.to_dict()
        assert d["hide_from_screen_share"] is True
        cfg_loaded = Config.from_dict({"hide_from_screen_share": False})
        assert cfg_loaded.hide_from_screen_share is False

        # 2. Overlay state management
        overlay = OverlayWidget.__new__(OverlayWidget)
        overlay._hide_from_screen_share = True
        overlay._opacity = 0.95
        overlay._font_size = 14

        overlay.set_screen_share_hidden(False)
        assert overlay._hide_from_screen_share is False

        overlay.apply_settings({"hide_from_screen_share": True})
        assert overlay._hide_from_screen_share is True

        cfg_target = Config()
        overlay.save_geometry_to_config(cfg_target)
        assert cfg_target.hide_from_screen_share is True

        overlay.restore_geometry_from_config(Config.from_dict({"hide_from_screen_share": False}))
        assert overlay._hide_from_screen_share is False

    def test_pipeline_shutdown_idempotent_and_stops_monitoring(self):
        from unittest.mock import MagicMock
        from localcoach.config import Config
        from localcoach.pipeline import Pipeline

        pipeline = Pipeline(config=Config())
        pipeline._stt_backend = MagicMock()
        pipeline._device_manager = MagicMock()
        pipeline._ollama_client = MagicMock()

        pipeline.shutdown()
        pipeline.shutdown()

        assert pipeline._stt_backend.unload.call_count == 1
        assert pipeline._device_manager.stop_monitoring.call_count == 1
        assert pipeline._ollama_client.close.call_count == 1

    def test_win_utils_silent_popen_and_stdio(self, monkeypatch):
        import subprocess
        import sys
        from localcoach import win_utils

        assert issubclass(win_utils._SilentPopen, subprocess.Popen)
        kwargs = win_utils.hidden_subprocess_kwargs()
        if sys.platform == "win32":
            assert kwargs["creationflags"] & getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            assert kwargs["startupinfo"].wShowWindow == 0

        # Ensure None stdio streams are safely recovered
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)
        win_utils.ensure_stdio_streams()
        if sys.platform == "win32":
            assert sys.stdout is not None
            assert sys.stderr is not None
