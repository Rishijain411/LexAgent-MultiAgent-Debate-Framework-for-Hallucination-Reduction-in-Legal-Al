# LexAgent v2.0 | Phase 4 | zero_shot.py
"""
Baseline B1: Zero-Shot — Direct LLM generation, no retrieval.

Uses the SAME Mistral-7B-Instruct-v0.3 NF4 4-bit model as LexAgent.
No retrieval, no debate, no verification. Pure LLM generation.
This is the weakest baseline and establishes a floor for HR/CAS.
"""

import re
import os
import sys
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.agents.prosecutor_agent import _invoke_llm
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _extract_citations_regex(text: str) -> List[dict]:
    """Extract case citations from raw text using regex.

    Matches patterns like "Case Name v. Case Name, [citation]".
    Shared across all baselines for consistent citation extraction.

    Args:
        text: Raw LLM-generated answer text.

    Returns:
        List of dicts with 'case_name' and 'raw_cite' keys, capped at 5.
    """
    if not text:
        return []
    pattern = r'([A-Z][a-zA-Z\s]+v\.?\s+[A-Z][a-zA-Z\s,\.]+)'
    matches = re.findall(pattern, text)
    return [{"case_name": m.strip(), "raw_cite": m.strip()} for m in matches[:5]]


def zero_shot_answer(query: str, jurisdiction: str, llm) -> dict:
    """Baseline B1: No retrieval, direct LLM generation.

    Prompts the LLM to answer a legal question directly without any
    retrieved context. Uses the same LLM instance as LexAgent v2.0.

    Args:
        query: Legal question text.
        jurisdiction: Jurisdiction context (e.g., "US_Federal").
        llm: LangChain HuggingFacePipeline (same Mistral-7B NF4 as LexAgent).

    Returns:
        Dict with keys: answer, citations, method.
    """
    prompt = (
        f"You are a legal expert. Answer this legal question accurately.\n\n"
        f"Question: {query}\n"
        f"Jurisdiction: {jurisdiction}\n\n"
        f"Provide a 2-3 sentence answer with relevant case citations. "
        f"For each citation, include the full case name."
    )

    answer = _invoke_llm(llm, prompt)
    citations = _extract_citations_regex(answer)

    logger.info("B1 Zero-Shot: %d citations extracted", len(citations))

    return {
        "answer": answer,
        "citations": citations,
        "method": "zero_shot",
    }
