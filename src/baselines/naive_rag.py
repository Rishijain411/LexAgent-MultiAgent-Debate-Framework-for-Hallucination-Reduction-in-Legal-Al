# LexAgent v2.0 | Phase 4 | naive_rag.py
"""
Baseline B2: Naive RAG — Top-5 dense retrieval + single-shot generation.

Uses the SAME Mistral-7B + Legal-BERT + ChromaDB corpus as LexAgent.
Retrieves top-5 passages via dense retrieval, generates answer in one shot.
No debate, no CCE, no DDC, no memory.
"""

import re
import os
import sys
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.agents.prosecutor_agent import _invoke_llm, _format_passages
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


def naive_rag_answer(query: str, jurisdiction: str, llm, retriever) -> dict:
    """Baseline B2: Top-5 dense retrieval + single-shot generation.

    Retrieves the 5 most similar documents using only the dense retriever
    (no BM25, no RRF fusion), then generates an answer in one shot.

    Args:
        query: Legal question text.
        jurisdiction: Jurisdiction context (e.g., "US_Federal").
        llm: LangChain HuggingFacePipeline (same Mistral-7B NF4 as LexAgent).
        retriever: HybridRetriever instance — we use its .dense component
            and query ChromaDB directly with n_results=5.

    Returns:
        Dict with keys: answer, citations, method.
    """
    # Use the dense retriever's ChromaDB collection directly for top-5
    combined_query = f"{query} {jurisdiction}".strip()
    query_embedding = retriever.dense.embedder.encode(
        [combined_query], show_progress_bar=False
    ).tolist()

    results = retriever.dense.collection.query(
        query_embeddings=query_embedding,
        n_results=5,
        include=["documents", "metadatas"],
    )

    # Build CorpusDocument-like objects for _format_passages
    from src.data.corpus_schema import CorpusDocument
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

    prompt = (
        f"Using the context below, answer the legal question accurately.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
        f"Jurisdiction: {jurisdiction}\n\n"
        f"Provide a 2-3 sentence answer with relevant case citations from "
        f"the context. For each citation, include the full case name."
    )

    answer = _invoke_llm(llm, prompt)
    citations = _extract_citations_regex(answer)

    logger.info("B2 Naive RAG: %d passages retrieved, %d citations extracted",
                len(passages), len(citations))

    return {
        "answer": answer,
        "citations": citations,
        "method": "naive_rag",
    }
