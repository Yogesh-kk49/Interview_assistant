# Contributing Guidelines

Thank you for your interest in **Interview Assistant (LocalCoach)** by **YK Product**.
This repository is maintained for educational and research purposes under the terms described in [LICENSE](LICENSE).

## Getting Started

1. Clone the repository and set up a local Python 3.12+ environment:
   ```powershell
   git clone https://github.com/Yogesh-kk49/Interview_assistant.git
   cd Interview_assistant
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` if you need custom local overrides (never commit `.env`).
3. Run the existing test suite before making changes:
   ```powershell
   python -m pytest tests/ -q
   ```

## Pull Request & Code Standards

- **Preserve Localhost & Privacy Guarantees**: Do not introduce telemetry, analytics, cloud calls, or external network connections without explicit opt-in and documentation.
- **No Secrets**: Never commit `.env` files, API keys, credentials, local logs, databases, resumes, or personal paths.
- **Code Style**: Keep functions modular, maintain docstrings and type annotations, and preserve copyright headers (`Copyright (c) 2026 YK Product. All rights reserved.`).
- **Tests**: Add or update unit tests in `tests/` for any new behavior or bug fix, and confirm `python -m pytest tests/ -q` passes cleanly.
- **UI & Security**: Validate external inputs/URLs and log full exceptions internally without exposing raw stack traces in UI dialogs.

## Licensing Notice

By submitting a contribution, you acknowledge that this codebase and its redistribution terms remain governed by [LICENSE](LICENSE).
