# Copyright (c) 2026 YK Product. All rights reserved.
"""Document loading and entity extraction utilities.

Supports extracting clean plain text from resumes and job descriptions in
PDF, DOCX, Markdown, and text formats, as well as extracting relevant technical
keywords for STT prompting and prompt injection defense.
"""

from __future__ import annotations

import json
import logging
import re
import zipfile
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF
    _HAS_PYMUPDF = True
except ImportError:
    try:
        import fitz  # type: ignore[no-redef]
        _HAS_PYMUPDF = True
    except ImportError:
        _HAS_PYMUPDF = False

try:
    import docx
    _HAS_DOCX = True
except ImportError:
    _HAS_DOCX = False

logger = logging.getLogger(__name__)

# Curated list of known technical terms, frameworks, libraries, and tools
_KNOWN_TECH_TERMS: set[str] = {
    # Programming Languages
    "Python", "Java", "JavaScript", "TypeScript", "C++", "C#", "Go", "Golang",
    "Rust", "Ruby", "PHP", "Swift", "Kotlin", "Scala", "R", "Dart", "Bash",
    "PowerShell", "Shell", "SQL", "HTML", "HTML5", "CSS", "CSS3", "Sass", "SCSS",
    "GraphQL", "Solidity",

    # Web & Application Frameworks
    "React", "React Native", "Angular", "Vue", "Vue.js", "Next.js", "Nuxt",
    "Svelte", "SvelteKit", "Django", "Flask", "FastAPI", "Spring", "Spring Boot",
    "Node.js", "Express", "Express.js", "NestJS", "Ruby on Rails", "Laravel",
    "ASP.NET", ".NET", ".NET Core", "Entity Framework", "Gin", "Echo",

    # Testing & QA
    "Selenium", "WebDriver", "Playwright", "Cypress", "Appium", "JUnit",
    "TestNG", "pytest", "Mockito", "Postman", "SoapUI", "JMeter", "Cucumber",
    "Robot Framework", "RestAssured", "Locust", "K6", "Mocha", "Chai", "Jest",
    "Karma", "Jasmine",

    # Databases & Caching
    "MySQL", "PostgreSQL", "SQLite", "Oracle", "SQL Server", "MSSQL",
    "MongoDB", "Cassandra", "Redis", "DynamoDB", "Elasticsearch", "OpenSearch",
    "Neo4j", "CouchDB", "MariaDB", "Snowflake", "BigQuery", "Redshift",
    "ClickHouse", "TimescaleDB",

    # Cloud & DevOps
    "Docker", "Kubernetes", "K8s", "Helm", "AWS", "Amazon Web Services",
    "Azure", "GCP", "Google Cloud", "Terraform", "Ansible", "Jenkins",
    "GitLab", "GitLab CI", "GitHub Actions", "CircleCI", "ArgoCD", "Prometheus",
    "Grafana", "Linux", "Ubuntu", "Debian", "CentOS", "Alpine", "Nginx",
    "Apache", "Kafka", "RabbitMQ", "Celery", "Airflow",

    # Machine Learning & AI
    "PyTorch", "TensorFlow", "Keras", "Scikit-learn", "Pandas", "NumPy",
    "SciPy", "OpenCV", "Hugging Face", "LangChain", "LlamaIndex", "ONNX",
    "Ollama", "Whisper", "Faster-Whisper", "CUDA", "TensorRT",

    # Architectures & Methodologies
    "REST", "RESTful", "gRPC", "SOAP", "Microservices", "CI/CD", "TDD", "BDD",
    "OOP", "MVC", "MVVM", "ETL", "ELT", "JWT", "OAuth", "OAuth2", "SSO",
    "CORS", "WebSockets", "Kafka", "Serverless", "Agile", "Scrum", "Kanban",
}

# Stopwords to filter out generic resume headers and common English words
_ENGLISH_STOPWORDS: set[str] = {
    "A", "ABOUT", "ABOVE", "ACROSS", "AFTER", "AGAIN", "AGAINST", "ALL", "ALMOST",
    "ALONE", "ALONG", "ALREADY", "ALSO", "ALTHOUGH", "ALWAYS", "AM", "AMONG",
    "AN", "AND", "ANOTHER", "ANY", "ANYBODY", "ANYONE", "ANYTHING", "ARE", "AREA",
    "AREAS", "AROUND", "AS", "ASK", "AT", "AWAY", "BACK", "BE", "BECAME",
    "BECAUSE", "BECOME", "BECOMES", "BECOMING", "BEEN", "BEFORE", "BEGAN",
    "BEHIND", "BEING", "BELOW", "BEST", "BETTER", "BETWEEN", "BIG", "BOTH",
    "BUT", "BY", "CAME", "CAN", "CANNOT", "CASE", "CASES", "CERTAIN", "CLEAR",
    "COME", "COULD", "DID", "DO", "DOES", "DONE", "DOWN", "DURING", "EACH",
    "EARLY", "EITHER", "END", "ENOUGH", "EVEN", "EVERY", "EVERYBODY", "EVERYONE",
    "EVERYTHING", "FAR", "FEW", "FIND", "FIRST", "FOR", "FOUR", "FROM", "FULL",
    "FURTHER", "GAVE", "GET", "GIVE", "GIVEN", "GO", "GOOD", "GREAT", "HAD",
    "HAS", "HAVE", "HAVING", "HE", "HER", "HERE", "HERSELF", "HIM", "HIMSELF",
    "HIS", "HOW", "HOWEVER", "IF", "IN", "INTO", "IS", "IT", "ITS", "ITSELF",
    "JUST", "KEEP", "KNEW", "KNOW", "KNOWN", "LARGE", "LAST", "LATER", "LEAST",
    "LESS", "LET", "LIKE", "LIKELY", "LITTLE", "LONG", "LOOK", "MADE", "MAKE",
    "MAKING", "MAN", "MANY", "MAY", "ME", "MIGHT", "MORE", "MOST", "MUCH",
    "MUST", "MY", "MYSELF", "NAME", "NEAR", "NEVER", "NEW", "NEXT", "NO",
    "NONE", "NOONE", "NOT", "NOTHING", "NOW", "OF", "OFF", "OFTEN", "ON",
    "ONCE", "ONE", "ONLY", "OPEN", "OR", "ORDER", "OTHER", "OTHERS", "OUR",
    "OUT", "OVER", "OWN", "PART", "PER", "PERHAPS", "PLACE", "PLACES", "POINT",
    "POSSIBLE", "PRESENT", "PUT", "QUITE", "RATHER", "REALLY", "RIGHT", "ROOM",
    "SAID", "SAME", "SAW", "SAY", "SAYS", "SECOND", "SEE", "SEEM", "SEEMED",
    "SEEMS", "SEEN", "SEVERAL", "SHALL", "SHE", "SHOULD", "SHOW", "SIDE",
    "SINCE", "SMALL", "SO", "SOME", "SOMEBODY", "SOMEONE", "SOMETHING",
    "SOMETIMES", "SOON", "STATE", "STILL", "SUCH", "SURE", "TAKE", "TAKEN",
    "THAN", "THAT", "THE", "THEIR", "THEM", "THEN", "THERE", "THEREFORE",
    "THESE", "THEY", "THING", "THINGS", "THINK", "THIS", "THOSE", "THOUGH",
    "THOUGHT", "THREE", "THROUGH", "THUS", "TO", "TODAY", "TOGETHER", "TOO",
    "TOOK", "TOWARD", "TURN", "TWO", "UNDER", "UNTIL", "UP", "UPON", "US",
    "USE", "USED", "USES", "VERY", "WANT", "WAS", "WAY", "WAYS", "WE",
    "WELL", "WENT", "WERE", "WHAT", "WHEN", "WHERE", "WHETHER", "WHICH",
    "WHILE", "WHO", "WHOLE", "WHOM", "WHOSE", "WHY", "WILL", "WITH", "WITHIN",
    "WITHOUT", "WOULD", "YEAR", "YEARS", "YET", "YOU", "YOUNG", "YOUR",
    "YOURS",

    # Document Structure Stopwords
    "RESUME", "CURRICULUM", "VITAE", "CV", "EXPERIENCE", "WORK", "EDUCATION",
    "SKILLS", "SUMMARY", "PROFILE", "PROJECT", "PROJECTS", "RESPONSIBILITIES",
    "ACHIEVEMENTS", "ROLES", "DUTIES", "OBJECTIVE", "EMPLOYMENT", "HISTORY",
    "CONTACT", "PHONE", "EMAIL", "ADDRESS", "LINKEDIN", "GITHUB", "PORTFOLIO",
    "UNIVERSITY", "COLLEGE", "DEGREE", "BACHELOR", "MASTER", "PHD", "DIPLOMA",
    "DATE", "DURATION", "MONTH", "MONTHS", "PRESENT", "JANUARY", "FEBRUARY",
    "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER",
    "NOVEMBER", "DECEMBER", "JAN", "FEB", "MAR", "APR", "JUN", "JUL", "AUG",
    "SEP", "OCT", "NOV", "DEC", "CLIENT", "TEAM", "MEMBER", "LEAD", "SENIOR",
    "JUNIOR", "DEVELOPER", "ENGINEER", "ARCHITECT", "MANAGER", "CONSULTANT",
}

# Regex Patterns
_CAMEL_CASE_PATTERN = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b")
_ACRONYM_PATTERN = re.compile(r"\b[A-Z][A-Z0-9_]{1,11}\b")
_SLASH_TECH_PATTERN = re.compile(r"\b[A-Za-z0-9]+/[A-Za-z0-9]+\b")


def load_pdf(path: str | Path) -> str:
    """Extract clean text content from a PDF file using PyMuPDF.

    Args:
        path: Path to the PDF file.

    Returns:
        Extracted text string.
    """
    if not _HAS_PYMUPDF:
        raise ImportError("PyMuPDF (fitz) is not installed. Run 'pip install PyMuPDF'.")

    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    pages_text: list[str] = []
    with fitz.open(str(file_path)) as doc:
        for page in doc:
            page_text = page.get_text("text")
            if page_text and page_text.strip():
                pages_text.append(page_text.strip())

    return "\n\n".join(pages_text)


def load_docx(path: str | Path) -> str:
    """Extract clean text content from a DOCX file using python-docx.

    Extracts text from paragraphs and table cells.

    Args:
        path: Path to the DOCX file.

    Returns:
        Extracted text string.
    """
    if not _HAS_DOCX:
        raise ImportError("python-docx is not installed. Run 'pip install python-docx'.")

    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"DOCX file not found: {file_path}")

    doc = docx.Document(str(file_path))
    content_parts: list[str] = []

    # Extract paragraphs
    for p in doc.paragraphs:
        cleaned = p.text.strip()
        if cleaned:
            content_parts.append(cleaned)

    # Extract tables
    for table in doc.tables:
        for row in table.rows:
            row_items = [c.text.strip() for c in row.cells if c.text.strip()]
            if row_items:
                content_parts.append(" | ".join(row_items))

    return "\n".join(content_parts)


def load_txt(path: str | Path) -> str:
    """Read plain text from a file, trying multiple standard encodings.

    Args:
        path: Path to the text file.

    Returns:
        File contents as string.
    """
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Text file not found: {file_path}")

    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    for enc in encodings:
        try:
            return file_path.read_text(encoding=enc).strip()
        except UnicodeDecodeError:
            continue

    # Fallback to lossy decode
    return file_path.read_text(encoding="utf-8", errors="replace").strip()


def load_md(path: str | Path) -> str:
    """Load content from a Markdown (.md) file.

    Args:
        path: Path to the markdown file.

    Returns:
        Extracted text string.
    """
    return load_txt(path)


_ZIP_IGNORED_DIRS: set[str] = {
    ".git", ".github", ".idea", ".vscode", "__pycache__", "node_modules",
    "venv", ".env", "env", "dist", "build", "target", "bin", "obj",
    ".next", ".nuxt", "coverage", ".pytest_cache", "vendor", ".mypy_cache",
    ".ruff_cache", ".eggs", "site-packages",
}

_ZIP_IGNORED_EXTS: set[str] = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".webp", ".pdf",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".zip", ".tar", ".gz",
    ".7z", ".rar", ".woff", ".woff2", ".ttf", ".eot", ".mp3", ".mp4",
    ".avi", ".mov", ".wav", ".pyc", ".pyo", ".pyd", ".class", ".jar",
    ".war", ".lock", ".min.js", ".min.css", ".map", ".db", ".sqlite",
    ".sqlite3", ".pkl", ".h5", ".parquet",
    # Security-sensitive key, certificate, and secret stores
    ".pem", ".key", ".p12", ".pfx", ".crt", ".cer", ".der", ".jks",
    ".keystore", ".kdbx", ".ovpn", ".htpasswd", ".env",
}

_ZIP_SENSITIVE_FILENAMES: tuple[str, ...] = (
    "id_rsa", "id_ed25519", "id_dsa", "id_ecdsa",
    "secrets", "credentials", "service-account", "service_account",
)


def load_project_zip(path: str | Path, max_chars: int = 15000) -> str:
    """Extract project architecture, README, tech stack, and key code from a ZIP archive.

    Safely inspects a project repository ZIP archive in-memory without extracting
    it to disk. Extracts:
    1. README / documentation files
    2. Dependency manifests (package.json, requirements.txt, pyproject.toml, pom.xml, Dockerfile, etc.)
    3. Source file structure outline
    4. Key entrypoints, API route handlers, and database models

    Args:
        path: Path to the .zip archive.
        max_chars: Maximum character limit for the extracted summary.

    Returns:
        Structured markdown summary describing the project architecture, dependencies, and code.
    """
    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"Project ZIP file not found: {file_path}")

    if not zipfile.is_zipfile(str(file_path)):
        raise ValueError(f"File is not a valid ZIP archive: {file_path}")

    project_name = file_path.stem

    readme_content: list[str] = []
    manifest_content: list[str] = []
    file_tree_list: list[str] = []
    key_code_excerpts: list[str] = []

    try:
        with zipfile.ZipFile(str(file_path), "r") as zf:
            all_entries = zf.infolist()

            # Filter valid code/text files
            valid_files: list[zipfile.ZipInfo] = []
            total_candidate_bytes = 0
            max_total_bytes = 15_000_000
            for entry in all_entries:
                if entry.is_dir():
                    continue

                entry_path = Path(entry.filename)
                parts = entry_path.parts
                # Reject path traversal or absolute paths inside archives
                if entry_path.is_absolute() or ".." in parts:
                    continue
                # Skip files inside ignored directories
                if any(part in _ZIP_IGNORED_DIRS or part.startswith(".") for part in parts[:-1]):
                    continue

                suffix = entry_path.suffix.lower()
                name_lower = entry_path.name.lower()

                if suffix in _ZIP_IGNORED_EXTS or name_lower.startswith("."):
                    continue
                if any(tok in name_lower for tok in _ZIP_SENSITIVE_FILENAMES):
                    continue

                # Protect against zip bombs / giant files (> 1MB single file, > 15MB cumulative)
                if entry.file_size > 1_000_000:
                    continue
                if total_candidate_bytes + entry.file_size > max_total_bytes:
                    continue
                total_candidate_bytes += entry.file_size

                valid_files.append(entry)

            if not valid_files:
                return f"=== CANDIDATE PROJECT: {project_name} ===\n(Archive contains no recognized source or documentation files)"

            # Build file tree (top 40 files)
            for entry in valid_files[:45]:
                file_tree_list.append(f"  - {entry.filename}")

            # Categorize files
            readme_candidates: list[zipfile.ZipInfo] = []
            manifest_candidates: list[zipfile.ZipInfo] = []
            code_candidates: list[zipfile.ZipInfo] = []

            for entry in valid_files:
                name_lower = Path(entry.filename).name.lower()
                # 1. Readmes & Overview Docs
                if any(k in name_lower for k in ("readme", "architecture", "design_doc", "api_doc")):
                    readme_candidates.append(entry)
                # 2. Dependency / Setup manifests
                elif name_lower in (
                    "package.json", "requirements.txt", "pyproject.toml", "pipfile",
                    "setup.py", "pom.xml", "build.gradle", "build.gradle.kts",
                    "go.mod", "cargo.toml", "dockerfile", "docker-compose.yml",
                    "docker-compose.yaml"
                ):
                    manifest_candidates.append(entry)
                # 3. Key source files (routes, models, controllers, entrypoints)
                elif any(k in name_lower for k in (
                    "route", "view", "api", "controller", "url", "model", "schema",
                    "entity", "service", "app.py", "main.py", "server.js", "server.ts",
                    "index.ts", "index.js", "main.go"
                )):
                    code_candidates.append(entry)

            # Extract Readmes (up to ~3,000 chars)
            for entry in readme_candidates[:2]:
                try:
                    with zf.open(entry) as f:
                        text = f.read().decode("utf-8", errors="replace").strip()
                        if text:
                            clean_text = text[:3000].strip()
                            readme_content.append(f"### {entry.filename}\n{clean_text}")
                except Exception as e:
                    logger.debug(f"Error reading {entry.filename}: {e}")

            # Extract Manifests & Tech Stack
            for entry in manifest_candidates[:4]:
                try:
                    name_lower = Path(entry.filename).name.lower()
                    with zf.open(entry) as f:
                        raw_data = f.read().decode("utf-8", errors="replace").strip()

                    if name_lower == "package.json":
                        try:
                            pkg = json.loads(raw_data)
                            name = pkg.get("name", "")
                            desc = pkg.get("description", "")
                            deps = list(pkg.get("dependencies", {}).keys())
                            dev_deps = list(pkg.get("devDependencies", {}).keys())
                            manifest_content.append(
                                f"### package.json ({name})\n"
                                f"Description: {desc}\n"
                                f"Dependencies: {', '.join(deps[:30])}\n"
                                f"DevDependencies: {', '.join(dev_deps[:15])}"
                            )
                        except Exception:
                            manifest_content.append(f"### package.json\n{raw_data[:800]}")

                    elif name_lower == "requirements.txt":
                        reqs = [
                            line.strip() for line in raw_data.splitlines()
                            if line.strip() and not line.strip().startswith("#")
                        ]
                        manifest_content.append(
                            f"### requirements.txt\nPackages: {', '.join(reqs[:35])}"
                        )

                    elif name_lower in ("dockerfile", "docker-compose.yml", "docker-compose.yaml"):
                        manifest_content.append(f"### {entry.filename}\n{raw_data[:1000]}")

                    else:
                        manifest_content.append(f"### {entry.filename}\n{raw_data[:800]}")

                except Exception as e:
                    logger.debug(f"Error extracting manifest {entry.filename}: {e}")

            # Extract Key Code Snippets (up to 6 files, max 800 chars each)
            for entry in code_candidates[:6]:
                try:
                    with zf.open(entry) as f:
                        raw_code = f.read().decode("utf-8", errors="replace")

                    # Extract significant structural lines: classes, defs, decorators, endpoints
                    significant_lines: list[str] = []
                    for line in raw_code.splitlines():
                        stripped = line.strip()
                        if not stripped:
                            continue
                        if (
                            stripped.startswith(("@", "class ", "def ", "async def ", "export ", "function ", "interface ", "type "))
                            or "router." in stripped
                            or "app." in stripped
                            or "models." in stripped
                            or '"""' in stripped
                            or "'''" in stripped
                        ):
                            significant_lines.append(line[:120])
                        if len(significant_lines) >= 20:
                            break

                    code_summary = "\n".join(significant_lines) if significant_lines else raw_code[:600]
                    key_code_excerpts.append(
                        f"### File: {entry.filename}\n```\n{code_summary}\n```"
                    )
                except Exception as e:
                    logger.debug(f"Error reading code {entry.filename}: {e}")

    except Exception as e:
        logger.error(f"Failed to read project zip {file_path}: {e}")
        return f"=== CANDIDATE PROJECT: {project_name} ===\n(Failed to parse zip archive: {e})"

    # Assemble structured project summary
    parts: list[str] = [
        f"=== CANDIDATE PROJECT CODEBASE: {project_name} ===",
    ]

    if readme_content:
        parts.append("--- PROJECT OVERVIEW & DOCUMENTATION ---\n" + "\n\n".join(readme_content))

    if manifest_content:
        parts.append("--- TECH STACK & DEPENDENCIES ---\n" + "\n\n".join(manifest_content))

    if file_tree_list:
        tree_preview = "\n".join(file_tree_list[:35])
        if len(file_tree_list) > 35:
            tree_preview += f"\n  - ... and {len(file_tree_list) - 35} more files"
        parts.append(f"--- PROJECT FILE STRUCTURE ---\n{tree_preview}")

    if key_code_excerpts:
        parts.append("--- KEY ARCHITECTURAL COMPONENTS, ROUTES & MODELS ---\n" + "\n\n".join(key_code_excerpts))

    full_text = "\n\n".join(parts)
    if len(full_text) > max_chars:
        full_text = full_text[:max_chars].rsplit("\n", 1)[0]

    return full_text


def load_document(path: str | Path) -> str:
    """Dispatch file loading based on file extension.

    Supported formats: .pdf, .docx, .txt, .md, .markdown, .zip.

    Args:
        path: Path to the document or project zip archive.

    Returns:
        Extracted plain text or structured project summary.

    Raises:
        FileNotFoundError: If the document path does not exist.
        ValueError: If the file format is unsupported.
    """
    file_path = Path(path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Document file does not exist: {file_path}")

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".docx":
        return load_docx(file_path)
    elif ext in {".txt", ".text"}:
        return load_txt(file_path)
    elif ext in {".md", ".markdown"}:
        return load_md(file_path)
    elif ext == ".zip":
        return load_project_zip(file_path)
    else:
        raise ValueError(
            f"Unsupported document extension '{ext}'. Supported extensions: .pdf, .docx, .txt, .md, .zip"
        )


def extract_technical_terms(text: str) -> list[str]:
    """Extract technical keywords, programming languages, and frameworks from text.

    Scans text against curated technical terms, CamelCase identifiers, acronyms,
    and slash-compounds (e.g., CI/CD), filtering out common English words and
    resume structural terms.

    Args:
        text: Plain text content from a resume or job description.

    Returns:
        Ordered list of unique technical terms discovered.
    """
    if not text:
        return []

    found_terms: list[str] = []
    seen_lower: set[str] = set()

    def _add_term(term: str) -> None:
        cleaned = term.strip().strip(",.;:()[]{}\"'")
        if not cleaned or len(cleaned) < 2:
            return
        cleaned_upper = cleaned.upper()
        cleaned_lower = cleaned.lower()

        # Reject pure numbers or stopwords
        if cleaned.isdigit() or cleaned_upper in _ENGLISH_STOPWORDS or cleaned_lower in seen_lower:
            return

        seen_lower.add(cleaned_lower)
        found_terms.append(cleaned)

    # 1. Search for curated tech terms (case-insensitive boundary match)
    for term in _KNOWN_TECH_TERMS:
        # Match term surrounded by word boundaries or symbols
        escaped = re.escape(term)
        pattern = rf"(?<!\w){escaped}(?!\w)"
        if re.search(pattern, text, re.IGNORECASE):
            _add_term(term)

    # 2. Search for slash-compounds like CI/CD, TCP/IP, I/O
    for match in _SLASH_TECH_PATTERN.finditer(text):
        candidate = match.group(0)
        if candidate.upper() in {"CI/CD", "TCP/IP", "I/O", "NEXT/REACT", "REST/JSON"}:
            _add_term(candidate)

    # 3. Search for CamelCase identifiers (e.g. FastAPI, PostgreSQL, WebDriver)
    for match in _CAMEL_CASE_PATTERN.finditer(text):
        _add_term(match.group(0))

    # 4. Search for uppercase acronyms (e.g. AWS, REST, SQL, JWT, SDK)
    for match in _ACRONYM_PATTERN.finditer(text):
        _add_term(match.group(0))

    return found_terms


__all__ = [
    "load_document",
    "load_pdf",
    "load_docx",
    "load_txt",
    "load_md",
    "load_project_zip",
    "extract_technical_terms",
]
