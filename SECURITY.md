# Security Policy

## Security Architecture

LocalCoach is engineered as a **local-first** desktop application with strict privacy boundaries:

- **Localhost-Only LLM Inference**: Outgoing LLM requests default strictly to loopback hosts (`localhost`, `127.0.0.1`, `::1`). Non-localhost Ollama URLs are blocked unless explicitly enabled via `LOCALCOACH_ALLOW_REMOTE_OLLAMA=1`.
- **In-Memory Audio Processing**: Audio streams captured via WASAPI loopback are processed in memory and are never written to disk.
- **Archive & Document Filtering**: Project `.zip` ingestion inspects entries in memory without extracting to disk, rejects path-traversal entries (`..`, absolute paths), caps file/total read sizes, and excludes sensitive file extensions (`.env`, `.pem`, `.key`, `.p12`, `.pfx`, `.db`, etc.) and credential filenames.
- **Local Storage Separation**: Runtime configuration (`config.yaml`), session history (`history.db`), and logs (`localcoach.log`) are stored locally in `%APPDATA%\LocalCoach` (or `LOCALCOACH_DATA_DIR`) and excluded from version control.

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 1.0.x   | Yes       |

## Reporting a Vulnerability

If you discover a security vulnerability in this repository:

1. **Do not** open a public GitHub issue with exploit details or sensitive traces.
2. Report the issue privately to the repository owner (**YK Product**) via GitHub private vulnerability reporting / direct contact with:
   - A clear description of the vulnerability and potential impact
   - Steps to reproduce or minimal proof-of-concept
   - Affected file paths and environment details (OS, Python version, dependencies)
3. You will receive an acknowledgment as soon as possible, and remediation will be coordinated before any public disclosure.
