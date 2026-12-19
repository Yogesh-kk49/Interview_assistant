"""Unit tests for DocumentRAG and prompt templates."""
import pytest
from unittest.mock import MagicMock
from localcoach.llm.rag import DocumentRAG
from localcoach.llm.prompt_templates import (
    build_system_message,
    build_question_prompt,
    SYSTEM_PROMPT,
    QUESTION_TYPE_INSTRUCTIONS,
    WORD_COUNT_GUIDES,
)


class TestPromptTemplates:
    def test_system_prompt_constants(self):
        assert "first person" in SYSTEM_PROMPT.lower()
        assert "no markdown" in SYSTEM_PROMPT.lower()
        assert "30-60 words" in SYSTEM_PROMPT.lower()

    def test_first_person_instruction_enforcement(self):
        msg = build_system_message("Resume text", "JD text", "medium")
        assert "NEVER speak in the second person" in msg
        assert "'you would'" in msg

        prompt_messages = build_question_prompt("How do you fix a slow API?", question_type="technical")
        user_content = prompt_messages[-1]["content"]
        assert "STRICT FIRST-PERSON VOICE ONLY" in user_content
        assert "NEVER use second-person 'you would'" in user_content

    def test_build_system_message_stability(self):
        resume = "Python, Django, AWS, SQL"
        jd = "Senior Python Developer"
        msg1 = build_system_message(resume, jd, "medium")
        msg2 = build_system_message(resume, jd, "medium")
        assert msg1 == msg2
        assert "CANDIDATE RESUME" in msg1
        assert "TARGET JOB DESCRIPTION" in msg1

    def test_word_count_guides(self):
        msg_short = build_system_message("", "", "short")
        assert "20-35 words" in msg_short  # short mode: 1-2 complete sentences

        msg_long = build_system_message("", "", "long")
        assert "150-200 words" in msg_long

    def test_build_question_prompt_per_type(self):
        for q_type, expected_keyword in [
            ("behavioural", "STAR"),
            ("coding", "shortest correct code"),
            ("sql", "SQL query"),
            ("selenium", "Selenium"),
            ("api_testing", "REST"),
            ("system_design", "architectural"),
        ]:
            messages = build_question_prompt(
                question="Test question?",
                question_type=q_type,
                history=[("prev q", "prev a")],
                retrieved_chunks=["Relevant chunk 1"],
            )
            assert len(messages) >= 3  # history turns + current question
            user_msg = messages[-1]["content"]
            assert q_type in user_msg
            assert "Relevant chunk 1" in user_msg


class TestDocumentRAG:
    @pytest.fixture
    def mock_ollama(self):
        client = MagicMock()
        # Return mock 4-dimensional embeddings
        client.embed.side_effect = lambda text, model="nomic-embed-text": [0.5, 0.5, 0.5, 0.5]
        return client

    def test_chunk_text(self, mock_ollama):
        rag = DocumentRAG(mock_ollama)
        text = "First sentence here. Second sentence follows. Third sentence wraps up."
        chunks = rag.chunk_text(text, chunk_size=40, overlap=15)
        assert len(chunks) >= 2
        for c in chunks:
            assert len(c) > 0

    def test_load_documents_and_retrieve(self, mock_ollama, tmp_path):
        resume_file = tmp_path / "resume.txt"
        resume_file.write_text(
            "Experienced with Python, FastApi, and Docker containers.\n"
            "Built scalable microservices and PostgreSQL databases.\n"
            "Conducted API testing using Postman and Selenium WebDriver.",
            encoding="utf-8"
        )

        rag = DocumentRAG(mock_ollama)
        rag.load_documents(resume_path=str(resume_file))

        assert len(rag._chunks) > 0
        assert len(rag.chunks) > 0

        # Build index and retrieve
        rag.build_index()
        assert rag.embeddings is not None
        assert rag.embeddings.shape[0] == len(rag._chunks)

        results = rag.retrieve("How do you use Docker and FastAPI?", top_k=2)
        assert len(results) > 0

        # Context formatting
        context = rag.get_relevant_context("Tell me about Docker")
        assert len(context) > 0
        assert len(context) <= 2400

        # Technical terms
        terms = rag.get_technical_terms()
        assert "Python" in terms
        assert "Docker" in terms
        assert "PostgreSQL" in terms
        assert "Selenium" in terms

    def test_keyword_fallback(self, mock_ollama, tmp_path):
        # Force embedding failures
        mock_ollama.embed.return_value = []
        resume_file = tmp_path / "resume.txt"
        resume_file.write_text(
            "Kubernetes orchestration and AWS cloud deployments.\n"
            "Specialized in pytest automation frameworks.",
            encoding="utf-8"
        )

        rag = DocumentRAG(mock_ollama)
        rag.load_documents(resume_path=str(resume_file))

        # Retrieve should fall back to keyword matching without crashing
        results = rag.retrieve("Kubernetes and AWS", top_k=1)
        assert len(results) == 1
        assert "Kubernetes" in results[0]

    def test_load_project_zip_and_retrieve(self, mock_ollama, tmp_path):
        import zipfile
        zip_file = tmp_path / "ecommerce.zip"
        with zipfile.ZipFile(str(zip_file), "w") as zf:
            zf.writestr("README.md", "# E-commerce Backend\nBuilt with Django REST framework and PostgreSQL.")
            zf.writestr("requirements.txt", "django\ndjangorestframework\npsycopg2-binary\nredis\ncelery\n")
            zf.writestr("models.py", "class Product(models.Model):\n    name = models.CharField(max_length=100)\n")

        rag = DocumentRAG(mock_ollama)
        rag.load_documents(projects_path=str(zip_file))

        # Chunks should be created with projects source
        assert len(rag._chunks) > 0
        assert any(m["source"] == "projects" for m in rag.chunk_metadata)

        terms = rag.get_technical_terms()
        assert "Django" in terms
        assert "PostgreSQL" in terms

        context = rag.get_relevant_context("Tell me about your projects")
        assert "E-commerce Backend" in context or "Django" in context

    def test_intro_and_project_retrieval_priorities(self, mock_ollama, tmp_path):
        import zipfile
        mock_ollama.embed.return_value = []  # test keyword fallback logic

        resume_file = tmp_path / "resume.txt"
        resume_file.write_text("John Doe - Lead Python Architect with 8 years building cloud platforms.", encoding="utf-8")

        zip_file = tmp_path / "payment_gateway.zip"
        with zipfile.ZipFile(str(zip_file), "w") as zf:
            zf.writestr("README.md", "# Payment Gateway\nMicroservice processing Stripe and PayPal webhooks.")
            zf.writestr("requirements.txt", "fastapi\nuvicorn\nredis\nstripe\n")

        rag = DocumentRAG(mock_ollama)
        rag.load_documents(resume_path=str(resume_file), projects_path=str(zip_file))

        intro_results = rag.retrieve("Tell me about yourself", top_k=1)
        assert len(intro_results) >= 1
        assert "John Doe" in intro_results[0]

        proj_results = rag.retrieve("Tell me about your projects", top_k=1)
        assert len(proj_results) >= 1
        assert "Payment Gateway" in proj_results[0]

    def test_candidate_persona_prompts(self):
        msg = build_system_message(
            resume_context="Senior Engineer with Django experience",
            projects_context="Project: Real-time Analytics with Redis",
        )
        assert "CANDIDATE IDENTITY & STRICT FACTUAL GROUNDING" in msg
        assert "You ARE the candidate" in msg

        q_intro = build_question_prompt(question="Tell me about yourself")
        assert "CANDIDATE PROFILE GUIDANCE" in q_intro[-1]["content"]

        q_proj = build_question_prompt(question="What have you built in your project?")
        assert "CANDIDATE PROJECT GUIDANCE" in q_proj[-1]["content"]

    def test_load_multiple_projects_and_retrieve(self, mock_ollama, tmp_path):
        import zipfile
        zip1 = tmp_path / "attendance.zip"
        with zipfile.ZipFile(str(zip1), "w") as zf:
            zf.writestr("README.md", "# Employee Attendance System\nBuilt using Django and React.")
            zf.writestr("requirements.txt", "django\ncelery\n")

        zip2 = tmp_path / "payment.zip"
        with zipfile.ZipFile(str(zip2), "w") as zf:
            zf.writestr("README.md", "# Payment Gateway Service\nBuilt using FastAPI, Redis, and Stripe.")
            zf.writestr("requirements.txt", "fastapi\nredis\n")

        rag = DocumentRAG(mock_ollama)
        rag.load_documents(projects_paths=[str(zip1), str(zip2)])

        assert "Employee Attendance" in rag.projects_text
        assert "Payment Gateway" in rag.projects_text
        assert any(m["source"] == "projects" for m in rag.chunk_metadata)

        terms = rag.get_technical_terms()
        assert "Django" in terms or "React" in terms
        assert "FastAPI" in terms or "Redis" in terms

    def test_build_index_skips_when_ollama_offline(self):
        mock_client = MagicMock()
        mock_client.is_server_running.return_value = False
        rag = DocumentRAG(mock_client)
        rag._chunks = ["chunk 1", "chunk 2", "chunk 3"]

        rag.build_index()

        assert rag.embeddings is not None
        assert rag.embeddings.shape == (3, 768)
        assert mock_client.embed.call_count == 0

    def test_build_index_bails_out_on_consecutive_failures(self):
        mock_client = MagicMock()
        mock_client.is_server_running.return_value = True
        mock_client.embed.return_value = []
        rag = DocumentRAG(mock_client)
        rag._chunks = ["chunk 1", "chunk 2", "chunk 3", "chunk 4", "chunk 5"]

        rag.build_index()

        assert rag.embeddings is not None
        assert rag.embeddings.shape == (5, 768)
        # Bailed out after 2 consecutive failures, not all 5
        assert mock_client.embed.call_count == 2

    def test_build_index_skips_when_embed_model_missing(self):
        mock_client = MagicMock()
        mock_client.is_server_running.return_value = True
        mock_client.check_model.return_value = False
        rag = DocumentRAG(mock_client)
        rag._chunks = ["chunk 1", "chunk 2", "chunk 3"]

        rag.build_index()

        assert rag.embeddings is not None
        assert rag.embeddings.shape == (3, 768)
        assert mock_client.embed.call_count == 0
