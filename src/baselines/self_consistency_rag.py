# LexAgent v2.0 | Phase 4 | self_consistency_rag.py
"""
Baseline B3: Self-Consistency RAG — 3 samples with centroid selection.

Uses the SAME Mistral-7B + Legal-BERT + ChromaDB corpus as LexAgent.
Generates 3 independent Naive RAG answers, selects the one closest
to the centroid embedding (most representative) via Legal-BERT similarity.
"""

import os
import sys
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.baselines.naive_rag import naive_rag_answer
from src.baselines.citation_utils import _extract_citations_regex
from src.utils.logger import get_logger

logger = get_logger(__name__)


def self_consistency_answer(
    query: str,
    jurisdiction: str,
    llm,
    retriever,
    embedder,
    n: int = 3,
) -> dict:
    """Baseline B3: Self-Consistency RAG with majority vote via centroid.

    Generates n independent answers using Naive RAG, then selects the
    answer closest to the centroid embedding as the final answer.
    Uses the SAME Legal-BERT embedder already loaded for LexAgent.

    Args:
        query: Legal question text.
        jurisdiction: Jurisdiction context (e.g., "US_Federal").
        llm: LangChain HuggingFacePipeline (same Mistral-7B NF4).
        retriever: HybridRetriever instance (dense component used).
        embedder: SentenceTransformer (Legal-BERT) — same instance as LexAgent.
        n: Number of samples to generate (default: 3).

    Returns:
        Dict with keys: answer, citations, method, n_samples.
    """
    # Generate n independent answers
    answers = []
    for i in range(n):
        result = naive_rag_answer(query, jurisdiction, llm, retriever)
        answers.append(result["answer"])
        logger.info("B3 Self-Consistency: sample %d/%d generated", i + 1, n)

    if not answers:
        return {
            "answer": "",
            "citations": [],
            "method": "self_consistency",
            "n_samples": 0,
        }

    # Use the shared Legal-BERT embedder (already loaded, runs on CPU)
    from sentence_transformers import util
    vecs = embedder.encode(answers, convert_to_tensor=True)
    centroid = vecs.mean(dim=0)
    sims = [float(util.cos_sim(v.unsqueeze(0), centroid.unsqueeze(0))) for v in vecs]

    # Select the answer closest to centroid
    best_idx = sims.index(max(sims))
    best_answer = answers[best_idx]

    citations = _extract_citations_regex(best_answer)

    logger.info(
        "B3 Self-Consistency: selected sample %d/%d (sim=%.4f), %d citations",
        best_idx + 1, n, max(sims), len(citations),
    )

    return {
        "answer": best_answer,
        "citations": citations,
        "method": "self_consistency",
        "n_samples": n,
    }
