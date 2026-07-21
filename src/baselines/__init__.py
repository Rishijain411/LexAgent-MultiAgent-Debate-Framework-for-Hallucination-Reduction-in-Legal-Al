# LexAgent v2.0 | Phase 4 | baselines/__init__.py
"""Baseline methods for fair comparison against LexAgent v2.0 DVA+.

All baselines use the IDENTICAL Mistral-7B NF4 model, ChromaDB corpus,
and Legal-BERT embedder. Only the generation/verification strategy differs.
"""

# Import shared utility first (no circular dependency risk)
from src.baselines.citation_utils import _extract_citations_regex

from src.baselines.zero_shot import zero_shot_answer
from src.baselines.naive_rag import naive_rag_answer
from src.baselines.self_consistency_rag import self_consistency_answer
from src.baselines.cot_rag import cot_rag_answer

__all__ = [
    "_extract_citations_regex",
    "zero_shot_answer",
    "naive_rag_answer",
    "self_consistency_answer",
    "cot_rag_answer",
]
