# Copyright (c) 2026 YK Product. All rights reserved.
"""Retrieval-Augmented Generation (RAG) system for LocalCoach.

Loads candidate resume and target job description, chunks them with sentence
preservation, indexes them using Ollama embeddings, and provides hybrid retrieval
(cosine similarity + keyword boost) with pure TF-IDF fallback.
"""

from collections import Counter
import logging
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from localcoach.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)

# Common English stop words to filter out during keyword indexing
STOP_WORDS: set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves", "experience", "years", "skills", "education",
}

# Standard display casing for recognized technical terms
KNOWN_TECH_TERMS_DISPLAY: dict[str, str] = {
    "python": "Python", "java": "Java", "c++": "C++", "c#": "C#", "golang": "Golang",
    "rust": "Rust", "javascript": "JavaScript", "typescript": "TypeScript",
    "sql": "SQL", "nosql": "NoSQL", "postgresql": "PostgreSQL", "mysql": "MySQL",
    "mongodb": "MongoDB", "redis": "Redis", "cassandra": "Cassandra",
    "aws": "AWS", "azure": "Azure", "gcp": "GCP", "docker": "Docker",
    "kubernetes": "Kubernetes", "k8s": "K8s", "terraform": "Terraform", "ansible": "Ansible",
    "jenkins": "Jenkins", "github": "GitHub", "gitlab": "GitLab", "ci/cd": "CI/CD",
    "rest": "REST", "graphql": "GraphQL", "grpc": "gRPC", "soap": "SOAP",
    "selenium": "Selenium", "playwright": "Playwright", "cypress": "Cypress",
    "testng": "TestNG", "junit": "JUnit", "pytest": "pytest", "postman": "Postman",
    "kafka": "Kafka", "rabbitmq": "RabbitMQ", "celery": "Celery", "fastapi": "FastAPI",
    "django": "Django", "flask": "Flask", "spring": "Spring", "react": "React",
    "reactjs": "ReactJS", "angular": "Angular", "vue": "Vue", "nextjs": "Next.js",
    "nodejs": "Node.js", "express": "Express", "pandas": "Pandas", "numpy": "NumPy",
    "scipy": "SciPy", "pytorch": "PyTorch", "tensorflow": "TensorFlow", "onnx": "ONNX",
    "whisper": "Whisper", "ollama": "Ollama", "rag": "RAG", "llm": "LLM", "api": "API",
    "microservices": "Microservices", "agile": "Agile", "scrum": "Scrum",
    "jira": "Jira", "confluence": "Confluence", "linux": "Linux", "bash": "Bash",
    "powershell": "PowerShell", "git": "Git", "jwt": "JWT", "oauth": "OAuth",
    "sso": "SSO", "tdd": "TDD", "bdd": "BDD", "etl": "ETL", "sdk": "SDK",
}


class DocumentRAG:
    """Document retrieval system combining vector embeddings and keyword matching."""

    def __init__(self, ollama_client: OllamaClient) -> None:
        """Initialize DocumentRAG.

        Args:
            ollama_client: Client used for generating embeddings.
        """
        self.ollama_client: OllamaClient = ollama_client
        self.resume_text: str = ""
        self.jd_text: str = ""
        self.projects_text: str = ""
        self._chunks: list[str] = []
        self.chunk_metadata: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None
        self._doc_frequencies: dict[str, int] = {}
        self._chunk_tokens: list[list[str]] = []

    @property
    def chunks(self) -> list[str]:
        """Expose chunks list for backwards compatibility."""
        return self._chunks

    @chunks.setter
    def chunks(self, value: list[str]) -> None:
        self._chunks = value

    def _extract_text(self, file_path: str | Path) -> str:
        """Extract plain text from PDF, DOCX, TXT, MD, or ZIP files using loader dispatcher."""
        path = Path(file_path).resolve()
        if not path.is_file():
            logger.warning(f"File not found: {path}")
            return ""

        try:
            from localcoach.documents.loaders import load_document
            return load_document(path)
        except Exception as e:
            logger.warning(f"Error reading document {path}: {e}")
            return ""

    def chunk_text(self, text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
        """Split text into overlapping chunks while preserving sentence boundaries.

        Args:
            text: Text to divide into chunks.
            chunk_size: Target maximum characters per chunk.
            overlap: Target overlapping characters between consecutive chunks.

        Returns:
            List of non-empty text chunks.
        """
        if not text or not text.strip():
            return []

        # Split on sentence boundaries (period, question mark, exclamation, or newline)
        raw_sentences = re.split(r"(?<=[.!?\n])\s+", text.strip())
        sentences = [s.strip() for s in raw_sentences if s and s.strip()]

        if not sentences:
            return [text.strip()]

        chunks: list[str] = []
        current_sentences: list[str] = []
        current_len = 0

        for sentence in sentences:
            sent_len = len(sentence)

            if sent_len >= chunk_size and not current_sentences:
                chunks.append(sentence)
                continue

            if current_len + sent_len + 1 > chunk_size and current_sentences:
                chunk_str = " ".join(current_sentences)
                chunks.append(chunk_str)

                # Keep trailing sentences for overlap
                overlap_sentences: list[str] = []
                overlap_len = 0
                for prev_sent in reversed(current_sentences):
                    if overlap_len + len(prev_sent) <= overlap:
                        overlap_sentences.insert(0, prev_sent)
                        overlap_len += len(prev_sent)
                    else:
                        break

                current_sentences = overlap_sentences
                current_len = sum(len(s) for s in current_sentences) + max(0, len(current_sentences) - 1)

            current_sentences.append(sentence)
            current_len += sent_len + 1

        if current_sentences:
            chunk_str = " ".join(current_sentences)
            if not chunks or chunks[-1] != chunk_str:
                chunks.append(chunk_str)

        return chunks

    def load_documents(
        self,
        resume_path: str | None = None,
        jd_path: str | None = None,
        projects_path: str | None = None,
        projects_paths: list[str] | None = None,
        projects_text: str = "",
    ) -> None:
        """Load and chunk candidate resume, target job description, and project details.

        Args:
            resume_path: Path to resume file (PDF, DOCX, TXT, MD).
            jd_path: Path to job description file.
            projects_path: Legacy single project path (kept for back-compat).
            projects_paths: List of project ZIP/file paths to load (all combined).
            projects_text: Raw text of candidate projects, tech stacks, or achievements.
        """
        self._chunks.clear()
        self.chunk_metadata.clear()
        self.embeddings = None
        self._doc_frequencies.clear()
        self._chunk_tokens.clear()

        # Load Resume
        if resume_path:
            self.resume_text = self._extract_text(resume_path)
            resume_chunks = self.chunk_text(self.resume_text, chunk_size=300, overlap=50)
            for idx, c in enumerate(resume_chunks):
                self._chunks.append(c)
                self.chunk_metadata.append({"source": "resume", "index": idx, "text": c})
            logger.info(f"Loaded resume: {len(resume_chunks)} chunks created.")

        # Load Job Description
        if jd_path:
            self.jd_text = self._extract_text(jd_path)
            jd_chunks = self.chunk_text(self.jd_text, chunk_size=300, overlap=50)
            for idx, c in enumerate(jd_chunks):
                self._chunks.append(c)
                self.chunk_metadata.append({"source": "jd", "index": idx, "text": c})
            logger.info(f"Loaded JD: {len(jd_chunks)} chunks created.")

        # Load Projects / Past Experience — merge all project paths + legacy single path + raw text
        combined_projects = ""

        # Collect all unique project paths (merge legacy single + new list)
        all_project_paths: list[str] = []
        if projects_path and projects_path not in all_project_paths:
            all_project_paths.append(projects_path)
        for p in (projects_paths or []):
            if p and p not in all_project_paths:
                all_project_paths.append(p)

        for proj_p in all_project_paths:
            try:
                proj_text = self._extract_text(proj_p)
                if proj_text.strip():
                    combined_projects = (combined_projects + "\n\n" + proj_text.strip()).strip()
                    logger.info(f"Loaded project file: {proj_p} ({len(proj_text)} chars)")
            except Exception as e:
                logger.warning(f"Could not load project file '{proj_p}': {e}")

        if projects_text and projects_text.strip():
            combined_projects = (combined_projects + "\n\n" + projects_text.strip()).strip()

        if combined_projects:
            self.projects_text = combined_projects
            proj_chunks = self.chunk_text(combined_projects, chunk_size=300, overlap=50)
            for idx, c in enumerate(proj_chunks):
                self._chunks.append(c)
                self.chunk_metadata.append({"source": "projects", "index": idx, "text": c})
            logger.info(f"Loaded projects: {len(proj_chunks)} chunks created.")

        # Build TF-IDF data structures for keyword fallback
        self._build_keyword_index()

    def _stem(self, word: str) -> str:
        """Simple rule-based suffix normalization."""
        if len(word) <= 3:
            return word
        for suffix in ("ing", "ies", "es", "ed", "s"):
            if word.endswith(suffix):
                if suffix == "ies":
                    return word[:-3] + "y"
                return word[:-len(suffix)]
        return word

    def _tokenize(self, text: str) -> list[str]:
        """Convert text into clean lowercase word tokens and stems, omitting stopwords."""
        words = re.findall(r"\b[a-zA-Z0-9_+#.-]+\b", text.lower())
        tokens: list[str] = []
        for w in words:
            if w not in STOP_WORDS and len(w) > 1:
                tokens.append(w)
                stemmed = self._stem(w)
                if stemmed != w:
                    tokens.append(stemmed)
        return tokens

    def _build_keyword_index(self) -> None:
        """Precompute token frequency and inverted document frequency for all chunks."""
        self._chunk_tokens = [self._tokenize(chunk) for chunk in self._chunks]
        self._doc_frequencies = {}

        for tokens in self._chunk_tokens:
            unique_tokens = set(tokens)
            for t in unique_tokens:
                self._doc_frequencies[t] = self._doc_frequencies.get(t, 0) + 1

    def build_index(self) -> None:
        """Compute vector embeddings for all document chunks via OllamaClient."""
        if not self._chunks:
            logger.info("No chunks to index.")
            return

        # Fast pre-check: if Ollama server is offline or embedding model isn't installed,
        # skip the embedding loop immediately and use TF-IDF keyword search.
        if hasattr(self.ollama_client, "is_server_running") and not self.ollama_client.is_server_running():
            logger.info(
                "Ollama server is unreachable. Using fast TF-IDF keyword search for %d chunks.",
                len(self._chunks),
            )
            self.embeddings = np.zeros((len(self._chunks), 768), dtype=np.float32)
            return

        if hasattr(self.ollama_client, "check_model") and not self.ollama_client.check_model("nomic-embed-text"):
            logger.info(
                "Embedding model 'nomic-embed-text' is not installed. Using fast TF-IDF keyword search for %d chunks.",
                len(self._chunks),
            )
            self.embeddings = np.zeros((len(self._chunks), 768), dtype=np.float32)
            return

        logger.info(f"Building embeddings index for {len(self._chunks)} chunks...")
        embedding_list: list[list[float]] = []
        consecutive_failures = 0
        max_consecutive_failures = 2

        for idx, chunk in enumerate(self._chunks):
            vec = self.ollama_client.embed(chunk)
            if not vec:
                consecutive_failures += 1
                dim = len(embedding_list[0]) if embedding_list else 768
                vec = [0.0] * dim
                embedding_list.append(vec)
                if consecutive_failures >= max_consecutive_failures:
                    logger.warning(
                        f"Embedding failed for {consecutive_failures} consecutive chunks. "
                        f"Ollama embedding service is unresponsive. Skipping remaining "
                        f"{len(self._chunks) - idx - 1} chunks and using TF-IDF keyword search fallback."
                    )
                    for _ in range(len(self._chunks) - len(embedding_list)):
                        embedding_list.append([0.0] * dim)
                    break
            else:
                consecutive_failures = 0
                embedding_list.append(vec)

        if embedding_list and len(embedding_list[0]) > 0:
            self.embeddings = np.array(embedding_list, dtype=np.float32)
            norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            self.embeddings = self.embeddings / norms
            logger.info(f"Embeddings index built successfully with shape {self.embeddings.shape}.")

    def keyword_search(self, query: str, top_k: int = 3) -> list[str]:
        """Perform TF-IDF keyword matching with candidate intent boosting.

        Args:
            query: Question or keywords to search for.
            top_k: Number of chunks to return.

        Returns:
            List of top matching chunk strings.
        """
        if not self._chunks:
            return []

        lower_q = query.lower()
        is_intro = any(p in lower_q for p in (
            "tell me about yourself", "introduce yourself", "walk me through your resume",
            "your background", "about your career", "summary of your experience", "who are you"
        ))
        is_project = any(p in lower_q for p in (
            "your project", "your projects", "what did you build", "what have you built",
            "tell me about a project", "recent project", "describe a project", "codebase",
            "architecture of your", "past project"
        ))

        query_tokens = self._tokenize(query)

        total_docs = len(self._chunks)
        scores: list[float] = [0.0] * total_docs

        for idx, doc_tokens in enumerate(self._chunk_tokens):
            if not doc_tokens:
                continue

            doc_counts = Counter(doc_tokens)
            doc_len = len(doc_tokens)
            chunk_score = 0.0

            for q_tok in query_tokens:
                if q_tok in doc_counts:
                    tf = doc_counts[q_tok] / doc_len
                    df = self._doc_frequencies.get(q_tok, 1)
                    idf = math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
                    chunk_score += tf * idf

            scores[idx] = chunk_score

        # Apply intent boost based on document source
        if is_intro:
            for idx, meta in enumerate(self.chunk_metadata):
                if meta.get("source") == "resume":
                    scores[idx] += 10.0 / (meta.get("index", 0) + 1.0)
                elif meta.get("source") == "projects":
                    scores[idx] += 3.0 / (meta.get("index", 0) + 1.0)
        elif is_project:
            for idx, meta in enumerate(self.chunk_metadata):
                if meta.get("source") == "projects":
                    scores[idx] += 10.0 / (meta.get("index", 0) + 1.0)

        ranked_indices = np.argsort(scores)[::-1]
        valid_indices = [idx for idx in ranked_indices if scores[idx] > 0.0]

        if not valid_indices:
            # Fall back to projects or resume if present
            if is_project:
                proj_indices = [i for i, m in enumerate(self.chunk_metadata) if m.get("source") == "projects"]
                if proj_indices:
                    return [self._chunks[i] for i in proj_indices[:top_k]]
            return self._chunks[:top_k]

        return [self._chunks[i] for i in valid_indices[:top_k]]

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """Retrieve relevant document chunks using hybrid vector search + keyword boost.

        Falls back cleanly to pure TF-IDF keyword search if Ollama embeddings are unavailable
        or zero-filled.

        Args:
            query: User interview question or search query.
            top_k: Maximum number of chunks to return.

        Returns:
            List of most relevant chunk texts.
        """
        if not self._chunks:
            return []

        if top_k <= 0:
            return []

        # If embeddings not available or all zeros, use keyword fallback
        if self.embeddings is None or len(self.embeddings) == 0 or np.all(self.embeddings == 0.0):
            return self.keyword_search(query, top_k=top_k)

        # Generate embedding for the query
        query_vec = self.ollama_client.embed(query)
        if not query_vec:
            return self.keyword_search(query, top_k=top_k)

        q_arr = np.array(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q_arr)
        if q_norm == 0.0:
            return self.keyword_search(query, top_k=top_k)

        q_unit = q_arr / q_norm

        # Compute cosine similarities via dot product
        cos_sims = np.dot(self.embeddings, q_unit)

        # Compute normalized keyword scores with intent boost
        lower_q = query.lower()
        is_intro = any(p in lower_q for p in (
            "tell me about yourself", "introduce yourself", "walk me through your resume",
            "your background", "about your career", "summary of your experience", "who are you"
        ))
        is_project = any(p in lower_q for p in (
            "your project", "your projects", "what did you build", "what have you built",
            "tell me about a project", "recent project", "describe a project", "codebase",
            "architecture of your", "past project"
        ))

        query_tokens = self._tokenize(query)
        keyword_scores = np.zeros(len(self._chunks), dtype=np.float32)

        if query_tokens:
            total_docs = len(self._chunks)
            for idx, doc_tokens in enumerate(self._chunk_tokens):
                if not doc_tokens:
                    continue
                counts = Counter(doc_tokens)
                doc_len = len(doc_tokens)
                s = 0.0
                for qt in query_tokens:
                    if qt in counts:
                        tf = counts[qt] / doc_len
                        df = self._doc_frequencies.get(qt, 1)
                        idf = math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
                        s += tf * idf
                keyword_scores[idx] = s

            max_kw = np.max(keyword_scores)
            if max_kw > 0.0:
                keyword_scores = keyword_scores / max_kw

        # Apply intent boost
        if is_intro:
            for idx, meta in enumerate(self.chunk_metadata):
                if meta.get("source") == "resume":
                    keyword_scores[idx] += 1.0 / (meta.get("index", 0) + 1.0)
        elif is_project:
            for idx, meta in enumerate(self.chunk_metadata):
                if meta.get("source") == "projects":
                    keyword_scores[idx] += 1.0 / (meta.get("index", 0) + 1.0)

        # Combined hybrid score: 75% vector cosine similarity + 25% keyword overlap
        combined_scores = (0.75 * cos_sims) + (0.25 * keyword_scores)
        top_indices = np.argsort(combined_scores)[::-1][:top_k]

        return [self._chunks[i] for i in top_indices]
        top_indices = np.argsort(combined_scores)[::-1][:top_k]

        return [self._chunks[i] for i in top_indices]

    def get_relevant_context(self, question: str, max_tokens: int = 600) -> str:
        """Retrieve and format chunks into a context block truncated to max_tokens.

        Args:
            question: Interview question.
            max_tokens: Approximate token budget (1 token ≈ 4 characters).

        Returns:
            Concatenated, formatted context string.
        """
        max_chars = max_tokens * 4
        chunks = self.retrieve(question, top_k=5)

        if not chunks:
            return ""

        collected: list[str] = []
        total_len = 0

        for chunk in chunks:
            clean_chunk = chunk.strip()
            chunk_len = len(clean_chunk)
            separator_len = 6 if collected else 0

            if total_len + chunk_len + separator_len > max_chars:
                if not collected:
                    truncated = clean_chunk[:max_chars].rsplit(" ", 1)[0]
                    collected.append(truncated)
                break

            collected.append(clean_chunk)
            total_len += chunk_len + separator_len

        return "\n\n---\n\n".join(collected)

    def get_technical_terms(self) -> list[str]:
        """Extract domain and technical keywords from resume and JD.

        Preserves accurate capitalization and filters out common non-technical terms.

        Returns:
            Deduplicated, sorted list of technical terms.
        """
        all_text = f"{self.resume_text}\n{self.jd_text}"
        if not all_text.strip():
            return sorted(list(KNOWN_TECH_TERMS_DISPLAY.values())[:50])

        terms_dict: dict[str, str] = {}

        # 1. Check known tech terms dictionary
        lower_text = all_text.lower()
        for key, display_name in KNOWN_TECH_TERMS_DISPLAY.items():
            pattern = rf"\b{re.escape(key)}\b"
            if re.search(pattern, lower_text):
                terms_dict[key] = display_name

        # 2. Acronyms (2 to 5 uppercase characters: AWS, SQL, REST, CI/CD, JWT, etc.)
        acronyms = re.findall(r"\b[A-Z]{2,5}(?:/[A-Z]{2,5})?\b", all_text)
        for acr in acronyms:
            low = acr.lower()
            if low not in STOP_WORDS:
                terms_dict[low] = KNOWN_TECH_TERMS_DISPLAY.get(low, acr)

        # 3. PascalCase / CamelCase technical identifiers (JavaScript, PostgreSQL, Docker, etc.)
        camel_cases = re.findall(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b", all_text)
        for cc in camel_cases:
            low = cc.lower()
            if low not in STOP_WORDS:
                terms_dict[low] = KNOWN_TECH_TERMS_DISPLAY.get(low, cc)

        # 4. Versioned tech tokens (Python3, Java17, S3, EC2)
        versioned = re.findall(r"\b[A-Za-z]+[0-9]+(?:\.[0-9]+)*\b", all_text)
        for v in versioned:
            low = v.lower()
            if len(v) >= 2 and low not in STOP_WORDS:
                terms_dict[low] = KNOWN_TECH_TERMS_DISPLAY.get(low, v)

        # Sort alphabetically by display name
        unique_terms = list(terms_dict.values())
        return sorted(unique_terms, key=lambda s: (len(s) <= 2, s.lower()))
