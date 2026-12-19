# Copyright (c) 2026 YK Product. All rights reserved.
"""LLM integration module for LocalCoach.

Includes streaming Ollama HTTP client, think tag filtering, prompt templates,
and document RAG retrieval.
"""

from localcoach.llm.ollama_client import OllamaClient
from localcoach.llm.prompt_templates import (
    QUESTION_TYPE_INSTRUCTIONS,
    SYSTEM_PROMPT,
    WORD_COUNT_GUIDES,
    build_question_prompt,
    build_system_message,
)
from localcoach.llm.rag import DocumentRAG
from localcoach.llm.think_filter import ThinkFilter

__all__ = [
    "DocumentRAG",
    "OllamaClient",
    "QUESTION_TYPE_INSTRUCTIONS",
    "SYSTEM_PROMPT",
    "ThinkFilter",
    "WORD_COUNT_GUIDES",
    "build_question_prompt",
    "build_system_message",
]
