# LexAgent v2.0 | Phase 4 | cot_rag.py
"""
Baseline B4: Chain-of-Thought RAG — Step-by-step reasoning with retrieval.

Uses the SAME Mistral-7B + Legal-BERT + ChromaDB corpus as LexAgent.
Retrieves top-5 passages, then prompts for structured 4-step reasoning:
  Step 1 — Identify relevant area of law
  Step 2 — Extract applicable precedents from context
  Step 3 — Apply law to the question
  Step 4 — Conclusion with citations

This is the strongest baseline (closest to LexAgent but without debate).
"""

import re
import os
import sys
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.agents.prosecutor_agent import _invoke_llm, _format_passages
from src.data.corpus_schema import CorpusDocument
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _extract_citations_regex(text: str) -> List[dict]:
    """Extract case citations from raw text using regex.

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


def cot_rag_answer(query: str, jurisdiction: str, llm, retriever) -> dict:
    """Baseline B4: Chain-of-Thought RAG with 4-step reasoning.

    Retrieves top-5 passages via dense retrieval, then uses a structured
    CoT prompt to guide step-by-step legal reasoning before answering.

    Args:
        query: Legal question text.
        jurisdiction: Jurisdiction context (e.g., "US_Federal").
        llm: LangChain HuggingFacePipeline (same Mistral-7B NF4).
        retriever: HybridRetriever instance (dense component used).

    Returns:
        Dict with keys: answer, citations, method.
    """
    # Retrieve top-5 via dense component (same approach as naive_rag)
    combined_query = f"{query} {jurisdiction}".strip()
    query_embedding = retriever.dense.embedder.encode(
        [combined_query], show_progress_bar=False
    ).tolist()

    results = retriever.dense.collection.query(
        query_embeddings=query_embedding,
        n_results=5,
        include=["documents", "metadatas"],
    )

    passages = []
    if results and results["ids"] and results["ids"][0]:
        for i, doc_id in enumerate(results["ids"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            text = results["documents"][0][i] if results["documents"] else ""
            passages.append(CorpusDocument(
                doc_id=doc_id,
                text=text,
                source=metadata.get("source", "unknown"),
                case_name=metadata.get("case_name", ""),
                year=metadata.get("year", 0),
                court=metadata.get("court", ""),
                metadata=metadata,
            ))

    context = _format_passages(passages)

    # Chain-of-Thought structured prompt
    prompt = (
        f"You are a legal expert. Use the context below to answer the "
        f"legal question step by step.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        f"Jurisdiction: {jurisdiction}\n\n"
        f"Let's reason step by step:\n"
        f"Step 1 - Relevant area of law:\n"
        f"Step 2 - Applicable precedents from context:\n"
        f"Step 3 - Apply law to question:\n"
        f"Step 4 - Conclusion with citations:\n"
    )

    answer = _invoke_llm(llm, prompt)
    citations = _extract_citations_regex(answer)

    logger.info("B4 CoT RAG: %d passages, %d citations extracted",
                len(passages), len(citations))

    return {
        "answer": answer,
        "citations": citations,
        "method": "cot_rag",
    }
