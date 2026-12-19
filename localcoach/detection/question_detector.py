# Copyright (c) 2026 YK Product. All rights reserved.
"""Question detection engine for LocalCoach.

Analyzes transcribed speech segments to determine if an interviewer is asking
a question or posing an interview prompt. Combines fast rule-based regex heuristics
with an LLM classification fallback for ambiguous utterances.
"""

from collections import OrderedDict
import logging
import re
from typing import Any

from localcoach.llm.ollama_client import OllamaClient

logger = logging.getLogger(__name__)

# Standard question starting words / auxiliary verbs
QUESTION_STARTERS: tuple[str, ...] = (
    "what", "how", "why", "when", "where", "who", "which", "whose", "whom",
    "can", "could", "would", "should", "shall", "will",
    "do", "does", "did",
    "is", "are", "was", "were",
    "have", "has", "had",
)

# Common interview prompt lead-in phrases
PROMPT_STARTERS: tuple[str, ...] = (
    "tell me", "describe", "explain", "walk me through", "give an example",
    "give me an example", "talk about", "elaborate on", "share an experience",
    "how would you", "what would you", "could you explain", "can you explain",
    "can you describe", "could you describe", "help me understand",
)

# Imperative prompt starters for coding / design problems
IMPERATIVE_STARTERS: tuple[str, ...] = (
    "write a", "write an", "write code", "write selenium", "implement", "design", "solve",
    "create a", "create an", "build a", "build an", "code a", "code an",
    "optimize", "refactor", "calculate", "find the",
)

# Non-question transitional phrases to ignore
NON_QUESTION_PHRASES: tuple[str, ...] = (
    "thank you", "thanks", "okay", "alright", "got it", "i see", "makes sense",
    "moving on", "let's move on", "let's continue", "sounds good", "great", "cool",
    "next up", "let's see", "hang on", "one moment", "take your time",
    "let me share my screen", "let me pull that up", "i'll send you the details",
    "welcome to the interview", "hello nice to meet you", "let me introduce myself",
)


_SENTINEL = object()


class QuestionDetector:
    """Detects and categorizes interview questions from transcribed speech."""

    def __init__(self, ollama_client: OllamaClient | None = None) -> None:
        """Initialize the QuestionDetector.

        Args:
            ollama_client: Optional OllamaClient for LLM fallback on ambiguous cases.
        """
        self.ollama_client: OllamaClient | None = ollama_client
        self._cache: OrderedDict[str, dict[str, Any] | None] = OrderedDict()
        self._max_cache_size: int = 256

    def _get_cached(self, text: str) -> dict[str, Any] | None | object:
        """Lookup classification in LRU cache."""
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        return _SENTINEL

    def _set_cached(self, text: str, result: dict[str, Any] | None) -> None:
        """Store classification in LRU cache."""
        if len(self._cache) >= self._max_cache_size:
            self._cache.popitem(last=False)
        self._cache[text] = result

    def detect(self, text: str, speaker: str = "interviewer") -> dict[str, Any] | None:
        """Detect whether text represents an interview question or prompt.

        Args:
            text: Transcribed speech text.
            speaker: Speaker identifier ('interviewer', 'candidate', 'you', etc.).

        Returns:
            Dictionary with 'text', 'type', and 'confidence' if a question is detected,
            or None if the text is not an interview question.
        """
        if not text or not text.strip():
            return None

        # Rule 1: NEVER trigger if the speaker is the candidate (user mic)
        clean_speaker = speaker.lower().strip()
        if clean_speaker in ("you", "candidate", "user", "me", "self", "mic"):
            return None

        from localcoach.stt.cleaner import clean_technical_speech
        clean_text = clean_technical_speech(text.strip())
        cached = self._get_cached(clean_text)
        if cached is not _SENTINEL:
            return cached

        # Check fast rule-based matching
        result = self._evaluate_rules(clean_text)

        # If rules could not firmly decide, check ambiguous cases with LLM classifier
        if result is None and self._is_ambiguous(clean_text):
            result = self._classify_with_llm(clean_text)

        self._set_cached(clean_text, result)
        return result

    def _classify_question_type(self, lower_text: str) -> str:
        """Classify the technical or domain type of the question using keyword rules."""
        # 1. Behavioral (STAR)
        if re.search(
            r"\b(tell me about a time|example of when|describe a situation|situation where|"
            r"walk me through|tell me about yourself|conflict|disagreement|difficult team member|"
            r"showed leadership|tight deadline|challenging project|star format|star method)\b",
            lower_text,
        ):
            return "behavioural"

        # 2. System Design
        if re.search(
            r"\b(design a|how would you design|distributed cache|url shortener|system design|"
            r"twitter's timeline|architecture|scalability|scale|microservices|load balancer|"
            r"high availability|monolith vs)\b",
            lower_text,
        ):
            return "system_design"

        # 3. Selenium & UI Automation
        if re.search(
            r"\b(selenium|webdriver|findelement|findelements|dynamic elements|alerts in selenium|"
            r"dropdown|xpath|css selector|page object|pom|implicit wait|explicit wait)\b",
            lower_text,
        ):
            return "selenium"

        # 4. API Testing
        if re.search(
            r"\b(postman|http methods|json response|validate.*json|put and patch|status code|"
            r"test a rest api|test.*api using postman)\b",
            lower_text,
        ):
            return "api_testing"

        # 5. SQL (excluding general SQL vs NoSQL comparisons)
        if "sql and nosql" not in lower_text:
            if re.search(
                r"\b(sql query|query to|join three tables|inner join|left join|duplicate records|"
                r"second highest salary|select.*from|primary key|foreign key|group by|having)\b",
                lower_text,
            ):
                return "sql"

        # 6. Coding / Algorithms
        if re.search(
            r"\b(write a.*function|write a python function|write.*code|implement a|create a function|"
            r"reverse a linked list|binary search|longest common subsequence|stack using two queues|"
            r"palindrome|algorithm|leetcode|data structure|recursion|time complexity)\b",
            lower_text,
        ):
            return "coding"

        # 7. HR / General Fit
        if re.search(
            r"\b(salary expectations|salary|why do you want to work here|where do you see yourself|"
            r"why are you leaving|biggest weakness|what motivates you|notice period|relocate)\b",
            lower_text,
        ):
            return "hr"

        # 8. Technical (Core concepts, language fundamentals, architectural patterns)
        if re.search(
            r"\b(list and a tuple|list and tuple|tuple and list|tuple|tuples|garbage collection|dependency injection|solid principles|"
            r"rest api|sql and nosql|https|process and thread|multithreading|concurrency|"
            r"polymorphism|inheritance|oop|memory leak|async|await)\b",
            lower_text,
        ):
            return "technical"

        return "other"

    def _evaluate_rules(self, text: str) -> dict[str, Any] | None:
        """Fast path heuristic evaluation for questions and imperative prompts."""
        lower = text.lower().strip()
        words = lower.split()
        if not words:
            return None

        # Check for non-question transitional phrases
        for nq in NON_QUESTION_PHRASES:
            if lower == nq or lower.startswith(nq) or lower.endswith(nq):
                return None

        has_question_mark = text.endswith("?") or "?" in text
        first_word = re.sub(r"[^\w]", "", words[0])

        starts_question_word = first_word in QUESTION_STARTERS
        starts_prompt_phrase = any(lower.startswith(p) for p in PROMPT_STARTERS)
        starts_imperative = any(lower.startswith(imp) for imp in IMPERATIVE_STARTERS)

        # High confidence: Ends with ? and starts with question starter / prompt starter
        if has_question_mark and (starts_question_word or starts_prompt_phrase):
            q_type = self._classify_question_type(lower)
            return {"text": text, "type": q_type, "confidence": 0.95}

        # High confidence: Imperative prompt (e.g. 'Write a function to...', 'Implement a...')
        if starts_imperative:
            q_type = self._classify_question_type(lower)
            return {"text": text, "type": q_type, "confidence": 0.92}

        # Medium-high confidence: Starts with interview prompt starter (e.g. 'Tell me about...')
        if starts_prompt_phrase and len(words) >= 3:
            q_type = self._classify_question_type(lower)
            return {"text": text, "type": q_type, "confidence": 0.90}

        # Medium confidence: Question mark present with at least 3 words
        if has_question_mark and len(words) >= 3:
            q_type = self._classify_question_type(lower)
            return {"text": text, "type": q_type, "confidence": 0.85}

        # Starts with question word with sufficient length (even without ? punctuation)
        if starts_question_word and len(words) >= 4:
            q_type = self._classify_question_type(lower)
            return {"text": text, "type": q_type, "confidence": 0.80}

        return None

    def _is_ambiguous(self, text: str) -> bool:
        """Check if utterance is ambiguous and warrants an LLM classification call."""
        words = text.split()
        word_count = len(words)

        # Utterances between 3 and 25 words without terminal '?' may be interview prompts
        if 3 <= word_count <= 25:
            lower = text.lower()
            tech_indicators = (
                "experience", "project", "approach", "difference", "work with",
                "challenge", "handle", "manage", "database", "service", "code",
                "test", "performance", "deployment", "role",
            )
            return any(ind in lower for ind in tech_indicators)

        return False

    def _classify_with_llm(self, text: str) -> dict[str, Any] | None:
        """Fallback to Ollama LLM classifier for ambiguous utterances."""
        if self.ollama_client is None:
            return None

        try:
            res = self.ollama_client.classify_question(text)
            if res.get("is_question", False):
                return {
                    "text": text,
                    "type": str(res.get("type", "other")).lower(),
                    "confidence": 0.82,
                }
        except Exception as e:
            logger.debug(f"LLM question classification error: {e}")

        return None
