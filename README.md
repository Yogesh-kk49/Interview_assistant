# 🎓 LocalCoach — Interview Assistant

**Local real-time interview practice assistant for Windows 10/11.**

100% local, zero cost, and offline-capable after initial model downloads. Designed to process system audio in memory, retrieve relevant context from your resume and project codebases, and stream concise first-person answers in a translucent overlay using local STT and local Ollama LLMs.

> **⚠ Permitted Use Notice**
> This tool is built for mock interviews, practice sessions, and environments where AI assistance is explicitly permitted. Always comply with applicable privacy, recording, and assessment rules.

---

## ✨ Features

- **Real-time Audio Capture (WASAPI Loopback)** — Captures system output audio on Windows output devices (wired headphones, Bluetooth headsets, USB audio, HDMI, or laptop speakers) with automatic device reconnect monitoring.
- **Voice Activity Detection (Silero VAD)** — Accurate ONNX speech/silence segmentation with configurable endpoint pause and fragment merging.
- **GPU & CPU Speech-to-Text (`faster-whisper` / optional `sherpa-onnx`)** — Uses `distil-large-v3` (CUDA float16) by default with `large-v3-turbo` support, automatic `small` int8 CPU fallback, and a lightweight `tiny` partial model for low-latency speculative detection.
- **Local LLM Streaming via Ollama** — Streams first-person answers (default `qwen3.5:4b`, fallback `gemma3:4b`) with `<think>` suppression, auto-launches local Ollama if needed, and warms up the KV cache on startup.
- **Smart Question Detection** — Combines fast rule-based detection with an LLM classifier fallback and conversational fragment merging.
- **Resume, JD & Multi-Project Codebase RAG** — Supports PDF, DOCX, TXT, Markdown, and multiple project `.zip` archives (inspected safely in memory) with Ollama vector embeddings and fast TF-IDF keyword fallback.
- **Translucent Always-On-Top Overlay (PySide6)** — Draggable, edge-resizable, collapsible pill mode, adjustable opacity/font size, click-through mode, live recording indicator, and Windows `WDA_EXCLUDEFROMCAPTURE` screen-share hiding (enabled by default, toggleable in Settings).
- **Global Hotkeys & System Tray** — Configurable system-wide hotkeys and tray controls for listening, re-answering, adjusting answer length (`short` / `medium` / `long`), and viewing session history.
- **Session History & Latency Analytics** — Local SQLite storage (`history.db`) with Markdown/CSV export and per-stage millisecond metrics (`EP`, `STT`, `Det`, `FT`, `FW`, `Total`).

---

## 🛠 Technologies Used

- **Language & Runtime:** Python 3.12+
- **Desktop UI:** PySide6 (Qt 6) & Win32 APIs (`SetWindowDisplayAffinity`, `RegisterHotKey`)
- **Audio & VAD:** `PyAudioWPatch`, `numpy`, `scipy`, `onnxruntime` (Silero VAD)
- **Speech-to-Text:** `faster-whisper` (CTranslate2 / CUDA 12 cuBLAS & cuDNN), optional `sherpa-onnx`
- **Local LLM & Embeddings:** Ollama HTTP API via `httpx`
- **Documents & Storage:** `PyMuPDF`, `python-docx`, `PyYAML`, `python-dotenv`, `sqlite3`
- **Testing & Packaging:** `pytest`, `pytest-asyncio`, `setuptools`, `PyInstaller`

---

## 🏗 Architecture

```text
Audio In (WASAPI Loopback + optional Mic)
  │
  ├── Silero VAD (ONNX speech detection)
  │     │
  │     └── SpeechSegmenter (endpoint pause & fragment merging)
  │           │
  │           ├── Partial audio (~700ms, tiny CPU) ──▶ Speculative answer pre-gen
  │           │
  │           └── Complete segment ──▶ STT (faster-whisper CUDA / CPU fallback)
  │                                     │
  │                                     └── QuestionDetector (rules + LLM classifier)
  │                                           │
  │                                           └── DocumentRAG (embeddings / TF-IDF)
  │                                                 │
  │                                                 └── OllamaClient (localhost streaming)
  │                                                       │
  │                                                       ├── OverlayWidget (PySide6)
  │                                                       └── SessionDB (SQLite history)
  │
  └── DeviceManager (hot-plug & Bluetooth profile reconnect monitor)
```

---

## 📁 Project Structure

```text
Interview_assistant/
├── localcoach/
│   ├── __init__.py               # Package init & Windows stdio/subprocess guards
│   ├── __main__.py               # CLI entry point (run, doctor, benchmark, latency)
│   ├── config.py                 # Thread-safe YAML config + validation
│   ├── constants.py              # Defaults, env overrides, localhost URL policy
│   ├── pipeline.py               # Main orchestration pipeline & Qt app runner
│   ├── win_utils.py              # Windowless pythonw.exe helpers & silent Popen guard
│   ├── doctor.py                 # Hardware, CUDA, Ollama, and audio diagnostics
│   ├── benchmark.py              # STT speed/RTF benchmark CLI
│   ├── latency.py                # End-to-end LLM latency CLI
│   ├── audio/                    # WASAPI capture, device manager, resampler, mixer
│   ├── vad/                      # Silero VAD ONNX wrapper & speech segmenter
│   ├── stt/                      # Faster-Whisper, Parakeet, CUDA DLL setup, text cleaner
│   ├── detection/                # Question detector & multi-turn fragment segmenter
│   ├── llm/                      # Streaming Ollama client, think filter, prompts, RAG
│   ├── documents/                # PDF, DOCX, TXT, MD & in-memory ZIP loaders
│   ├── history/                  # SQLite session history & latency analytics
│   └── ui/                       # Overlay, settings, history, consent, tray, hotkeys
├── tests/                        # Automated pytest suite
├── .env.example                  # Environment variable template (no real secrets)
├── .gitignore                    # Excludes .env, logs, databases, caches, and artifacts
├── build.ps1                     # Optional PyInstaller Windows executable builder
├── setup.ps1                     # Windows setup script (deps, Ollama models, Silero VAD)
├── start_silent.vbs              # Windowless launcher via pythonw.exe
├── pyproject.toml                # Package metadata and pytest configuration
├── requirements.txt              # Python dependencies
├── CONTRIBUTING.md               # Contribution guidelines
├── SECURITY.md                   # Security architecture & vulnerability reporting
└── LICENSE                       # Ownership & licensing notice
```

---

## 📋 Requirements

- **OS:** Windows 10 / Windows 11 (64-bit)
- **Python:** 3.12+
- **GPU (Recommended):** NVIDIA GPU with 8+ GB VRAM (e.g., RTX 3060 / 4060) + CUDA 12 runtime DLLs (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`)
- **RAM:** 16 GB recommended
- **Ollama:** Installed locally ([ollama.com](https://ollama.com))
- **Disk Space:** ~10 GB for Whisper & Ollama models

---

## 🚀 Installation & Setup

### Option A: Automated Windows Setup

```powershell
git clone https://github.com/Yogesh-kk49/Interview_assistant.git
cd Interview_assistant
powershell -ExecutionPolicy Bypass -File setup.ps1
```

### Option B: Manual Setup

```powershell
git clone https://github.com/Yogesh-kk49/Interview_assistant.git
cd Interview_assistant

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt

# Optional: install NVIDIA CUDA 12 DLLs for GPU Whisper acceleration
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12

# Pull recommended Ollama models
ollama pull qwen3.5:4b
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

---

## ⚙️ Environment Variables

Copy `.env.example` to `.env` if you want to override defaults locally (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `LOCALCOACH_OLLAMA_URL` | `http://localhost:11434` | Local Ollama endpoint (must be loopback unless remote opt-in is enabled) |
| `LOCALCOACH_ALLOW_REMOTE_OLLAMA` | `0` | Set to `1` only if intentionally connecting to a remote Ollama host |
| `LOCALCOACH_MODEL` | `qwen3.5:4b` | Primary Ollama chat model |
| `LOCALCOACH_FALLBACK_MODEL` | `gemma3:4b` | Fallback Ollama model when primary produces empty output |
| `LOCALCOACH_EMBEDDING_MODEL` | `nomic-embed-text` | Ollama embedding model for document RAG |
| `LOCALCOACH_STT_BACKEND` | `faster-whisper` | Speech-to-text backend (`faster-whisper` or `sherpa-onnx`) |
| `LOCALCOACH_ANSWER_LENGTH` | `medium` | Default answer verbosity (`short`, `medium`, `long`) |
| `LOCALCOACH_DATA_DIR` | `%APPDATA%\LocalCoach` | Custom directory for `config.yaml`, `history.db`, and `localcoach.log` |
| `LOCALCOACH_LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## ▶ Running the Application

```powershell
# Launch with terminal console logs
python -m localcoach

# Launch silently without a console window (or double-click start_silent.vbs)
pythonw -m localcoach

# Run system diagnostics (GPU, CUDA, Ollama, audio devices)
python -m localcoach doctor

# Benchmark STT backends
python -m localcoach benchmark

# Measure LLM response latency
python -m localcoach latency
```

> LocalCoach automatically detects and starts the local Ollama background service if it is not already running, verifies the configured model, and warms up the prompt cache on startup.

### Default Hotkeys

| Hotkey | Action |
|---|---|
| `Ctrl+Shift+Space` | Toggle listening |
| `Ctrl+Alt+A` | Re-answer last question |
| `Ctrl+Alt+S` | Switch to shorter answers |
| `Ctrl+Alt+L` | Switch to longer answers |
| `Ctrl+Alt+C` | Clear overlay display |
| `Ctrl+Alt+H` | Show / Hide overlay |
| `Ctrl+Alt+T` | Toggle click-through mode |

All hotkeys, audio devices, candidate resumes, job descriptions, project `.zip` archives, and screen-share exclusion can be configured from **Tray Icon → Settings**.

---

## 🧪 Testing & Building

```powershell
# Run the full test suite
python -m pytest tests/ -q

# Optional: build standalone Windows executable into dist\LocalCoach\
powershell -ExecutionPolicy Bypass -File build.ps1
```

---

## 🔒 Security & Privacy

- **Zero External Telemetry:** No analytics, tracking SDKs, or cloud APIs are bundled.
- **Localhost Enforcement:** `OllamaClient` and Settings enforce loopback URLs by default to prevent accidental data exfiltration.
- **In-Memory Audio:** Captured audio buffers stay in RAM and are never saved to disk.
- **Safe ZIP Ingestion:** Project archives are scanned in memory with path-traversal protection and sensitive-file exclusions (`.env`, `.pem`, `.key`, credentials, databases).
- **Screen-Share Protection:** Overlay capture exclusion (`WDA_EXCLUDEFROMCAPTURE` on Windows 10/11) keeps the overlay visible on your physical display while omitting it from screen shares when enabled in Settings.

---

## 📄 License & Copyright

© 2026 **YK Product**. All rights reserved. This project and its source code are developed for **educational and research purposes**. Unauthorized commercial redistribution is not permitted without prior written consent.

*Designed • Built • Delivered — YK Product*
