"""Tests for document loaders."""
import json
import os
import tempfile
import zipfile
import pytest
from localcoach.documents.loaders import (
    load_document,
    load_txt,
    load_md,
    load_project_zip,
    extract_technical_terms,
)


class TestTextLoader:
    def test_load_txt(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("Hello World\nLine 2", encoding="utf-8")
        result = load_txt(str(f))
        assert "Hello World" in result
        assert "Line 2" in result

    def test_load_md(self, tmp_path):
        f = tmp_path / "test.md"
        f.write_text("# Title\n\nSome **bold** text.", encoding="utf-8")
        result = load_md(str(f))
        assert "Title" in result
        assert "bold" in result

    def test_load_document_dispatcher_txt(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("Content here", encoding="utf-8")
        result = load_document(str(f))
        assert "Content here" in result

    def test_load_document_dispatcher_md(self, tmp_path):
        f = tmp_path / "test.md"
        f.write_text("# Markdown", encoding="utf-8")
        result = load_document(str(f))
        assert "Markdown" in result

    def test_load_document_unsupported(self, tmp_path):
        f = tmp_path / "test.xyz"
        f.write_text("data", encoding="utf-8")
        with pytest.raises((ValueError, NotImplementedError)):
            load_document(str(f))

    def test_load_nonexistent_file(self):
        with pytest.raises(FileNotFoundError):
            load_document("/nonexistent/file.txt")

    def test_load_empty_file(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("", encoding="utf-8")
        result = load_document(str(f))
        assert result == ""


class TestExtractTechnicalTerms:
    def test_extracts_known_terms(self):
        text = "Experience with Python, Django, REST APIs, and CI/CD pipelines."
        terms = extract_technical_terms(text)
        assert "Python" in terms
        assert "Django" in terms
        assert "REST" in terms
        assert "CI/CD" in terms

    def test_extracts_testing_terms(self):
        text = "Proficient in Selenium, pytest, Postman, and SQL."
        terms = extract_technical_terms(text)
        assert "Selenium" in terms
        assert "pytest" in terms
        assert "Postman" in terms
        assert "SQL" in terms

    def test_extracts_cloud_terms(self):
        text = "Deployed on AWS using Docker and Kubernetes."
        terms = extract_technical_terms(text)
        assert "AWS" in terms
        assert "Docker" in terms
        assert "Kubernetes" in terms

    def test_no_common_words(self):
        text = "I have experience working with teams in an agile environment."
        terms = extract_technical_terms(text)
        # Should not include common words like 'I', 'have', 'working'
        assert "I" not in terms
        assert "have" not in terms
        assert "working" not in terms

    def test_camelcase_extraction(self):
        text = "Used JavaScript and TypeScript with ReactJS."
        terms = extract_technical_terms(text)
        assert "JavaScript" in terms
        assert "TypeScript" in terms

    def test_empty_text(self):
        terms = extract_technical_terms("")
        assert isinstance(terms, list)
        assert len(terms) == 0

    def test_deduplication(self):
        text = "Python Python Python Django Django"
        terms = extract_technical_terms(text)
        assert terms.count("Python") == 1
        assert terms.count("Django") == 1


class TestZipLoader:
    def test_load_project_zip_structure(self, tmp_path):
        zip_path = tmp_path / "my_project.zip"
        with zipfile.ZipFile(str(zip_path), "w") as zf:
            zf.writestr("README.md", "# Analytics Service\nBuilt with Django and Celery for async processing.")
            zf.writestr("requirements.txt", "django>=4.2\ncelery\nredis\npsycopg2-binary\n")
            zf.writestr("package.json", json.dumps({
                "name": "analytics-web",
                "dependencies": {"react": "^18.0.0", "axios": "^1.0.0"}
            }))
            zf.writestr("Dockerfile", "FROM python:3.11\nCMD [\"python\", \"manage.py\", \"runserver\"]\n")
            zf.writestr("models.py", "class OrderModel(models.Model):\n    total_price = models.DecimalField()\n")
            zf.writestr("routes.py", "@router.get('/orders')\ndef get_orders():\n    return []\n")
            # Ignored files
            zf.writestr("node_modules/junk.js", "console.log('junk');")
            zf.writestr(".git/HEAD", "ref: refs/heads/main")
            zf.writestr("logo.png", b"\x89PNG\r\n\x1a\n")

        result = load_project_zip(str(zip_path))
        assert "my_project" in result
        assert "Analytics Service" in result
        assert "requirements.txt" in result
        assert "django" in result
        assert "package.json" in result
        assert "react" in result
        assert "Dockerfile" in result
        assert "OrderModel" in result
        assert "get_orders" in result
        # Check ignored files are omitted
        assert "node_modules" not in result
        assert ".git" not in result
        assert "logo.png" not in result

    def test_load_document_dispatcher_zip(self, tmp_path):
        zip_path = tmp_path / "codebase.zip"
        with zipfile.ZipFile(str(zip_path), "w") as zf:
            zf.writestr("README.md", "# Test System\nMicroservices in FastAPI.")

        result = load_document(str(zip_path))
        assert "Test System" in result
        assert "FastAPI" in result

    def test_load_project_zip_invalid(self, tmp_path):
        bad_file = tmp_path / "bad.zip"
        bad_file.write_text("not a real zip", encoding="utf-8")
        with pytest.raises(ValueError):
            load_project_zip(str(bad_file))

    def test_load_project_zip_skips_secrets_and_traversal(self, tmp_path):
        zip_path = tmp_path / "secure_proj.zip"
        with zipfile.ZipFile(str(zip_path), "w") as zf:
            zf.writestr("README.md", "# Secure App\nFastAPI backend.")
            zf.writestr(".env", "SECRET_TOKEN=should_never_appear")
            zf.writestr("certs/private.pem", "PRIVATE KEY DATA")
            zf.writestr("credentials.json", '{"api_key": "fake"}')
            zf.writestr("../../outside.py", "def escape(): pass")

        result = load_project_zip(str(zip_path))
        assert "Secure App" in result
        assert "SECRET_TOKEN" not in result
        assert "PRIVATE KEY DATA" not in result
        assert "credentials.json" not in result
        assert "outside.py" not in result
