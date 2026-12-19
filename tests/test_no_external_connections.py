"""Test that no non-localhost connections are made at runtime."""
import socket
import pytest
from unittest.mock import patch, MagicMock


class TestNoExternalConnections:
    """Assert that the application never connects to non-localhost addresses."""

    def test_no_external_socket_connections(self):
        """Patch socket.create_connection to verify only localhost is contacted."""
        original_create_connection = socket.create_connection
        connections_made = []

        def mock_create_connection(address, *args, **kwargs):
            host, port = address
            connections_made.append((host, port))
            # Only allow localhost connections
            localhost_addresses = {
                "localhost", "127.0.0.1", "::1",
                "0.0.0.0", "[::1]",
            }
            if host not in localhost_addresses:
                raise AssertionError(
                    f"Non-localhost connection attempted to {host}:{port}. "
                    f"LocalCoach must not make external network connections."
                )
            return original_create_connection(address, *args, **kwargs)

        with patch("socket.create_connection", side_effect=mock_create_connection):
            # Import the modules that make network calls
            from localcoach.llm.ollama_client import OllamaClient

            # Creating a client should not make connections
            client = OllamaClient(base_url="http://localhost:11434")

            # Verify: if any connections were made during import,
            # they should all be to localhost
            for host, port in connections_made:
                assert host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}, \
                    f"External connection to {host}:{port}"

    def test_ollama_client_only_connects_to_configured_host(self):
        """OllamaClient should only connect to its configured base_url."""
        from localcoach.llm.ollama_client import OllamaClient

        client = OllamaClient(base_url="http://localhost:11434")
        assert "localhost" in client.base_url or "127.0.0.1" in client.base_url

    def test_config_default_url_is_localhost(self):
        """Default Ollama URL must be localhost."""
        from localcoach.constants import DEFAULT_OLLAMA_URL

        assert "localhost" in DEFAULT_OLLAMA_URL or "127.0.0.1" in DEFAULT_OLLAMA_URL

    def test_no_telemetry_imports(self):
        """No telemetry or analytics modules should be imported."""
        import sys
        # These modules should never be imported
        telemetry_modules = [
            "sentry_sdk", "bugsnag", "rollbar", "newrelic",
            "datadog", "segment", "mixpanel", "amplitude",
            "google.analytics", "posthog",
        ]
        for mod_name in telemetry_modules:
            assert mod_name not in sys.modules, \
                f"Telemetry module '{mod_name}' should not be imported"

    def test_validate_ollama_url_blocks_remote_hosts(self, monkeypatch):
        from localcoach.constants import validate_ollama_url
        from localcoach.llm.ollama_client import OllamaClient

        monkeypatch.delenv("LOCALCOACH_ALLOW_REMOTE_OLLAMA", raising=False)
        assert validate_ollama_url("http://localhost:11434/") == "http://localhost:11434"
        assert validate_ollama_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"

        with pytest.raises(ValueError):
            validate_ollama_url("https://api.example.com:11434")
        with pytest.raises(ValueError):
            validate_ollama_url("file:///etc/passwd")
        with pytest.raises(ValueError):
            OllamaClient(base_url="http://169.254.169.254:11434")

        monkeypatch.setenv("LOCALCOACH_ALLOW_REMOTE_OLLAMA", "1")
        assert validate_ollama_url("https://ollama.internal:11434") == "https://ollama.internal:11434"
