"""Generation module for RAG."""

from src.generation.answer_generator import AnswerGenerator, GeneratedAnswer
from src.generation.prompts import (
    RAG_SYSTEM_PROMPT,
    RAG_USER_PROMPT_TEMPLATE,
    build_rag_prompt,
    format_context
)

__all__ = [
    "AnswerGenerator",
    "GeneratedAnswer",
    "RAG_SYSTEM_PROMPT",
    "RAG_USER_PROMPT_TEMPLATE",
    "build_rag_prompt",
    "format_context",
]
