# LexAgent v2.0 | Phase 3 | adaptive_memory.py
"""
★ NOVEL COMPONENT: Adaptive Memory
====================================================
LexAgent v2.0's cross-session hallucination prevention mechanism.

NOVELTY: Unlike Verdict Memory (simple verdict cache), Adaptive Memory:
  1. CACHES verified verdicts (similarity >= 0.92 → bypass debate pipeline)
  2. TRACKS citation risk patterns: which case names consistently receive
     low CCS scores → flagged as "high-risk" in future queries
  3. LEARNS over sessions: high-risk citation list grows as more hallucinations
     are caught, creating a citation reliability knowledge base

This is the first cross-session citation risk tracking system in legal QA.
All prior systems (Chatlaw 2026, PROCLAIM 2026, Falkor-IRAC 2026) are
completely stateless — the same hallucination can recur indefinitely.
====================================================
"""

import os
import sys
from datetime import datetime

import chromadb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from config import (
    CHROMA_MEMORY_PATH,
    MEMORY_CACHE_THRESHOLD,
    MEMORY_HIGH_RISK_CCS_THRESH,
)
from src.agents.state import LexAgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)


class AdaptiveMemory:
    """★ NOVEL: Cross-session citation risk tracking + verdict caching.

    Maintains two ChromaDB collections persisted to Google Drive:
      1. verdict_cache       — cosine similarity ≥ 0.92 → cache hit
      2. citation_risk_index — tracks LIKELY_FAKE case names across sessions

    Attributes:
        verdict_collection: ChromaDB collection for cached verdicts.
        risk_collection: ChromaDB collection for citation risk tracking.
    """

    def __init__(self):
        """Initialize Adaptive Memory with persistent ChromaDB collections."""
        client = chromadb.PersistentClient(path=CHROMA_MEMORY_PATH)
        self.verdict_collection = client.get_or_create_collection(
            "verdict_cache", metadata={"hnsw:space": "cosine"}
        )
        self.risk_collection = client.get_or_create_collection(
            "citation_risk_index", metadata={"hnsw:space": "cosine"}
        )
        logger.info(
            "AdaptiveMemory initialized: %d cached verdicts, %d risk entries",
            self.verdict_collection.count(),
            self.risk_collection.count(),
        )

    def check_cache(self, query: str, embedder) -> tuple:
        """Check if a similar query has a cached verdict.

        Uses cosine similarity with threshold ≥ 0.92 (configured in
        MEMORY_CACHE_THRESHOLD). ChromaDB returns distances, so we
        compare distance < (1 - threshold).

        Args:
            query: User's legal question.
            embedder: SentenceTransformer for encoding.

        Returns:
            Tuple of (cache_hit: bool, cached_answer: str).
        """
        q_vec = embedder.encode(query).tolist()
        try:
            results = self.verdict_collection.query(
                query_embeddings=[q_vec], n_results=1
            )
            if (results["distances"]
                    and results["distances"][0]
                    and results["distances"][0][0] < (1 - MEMORY_CACHE_THRESHOLD)):
                cached = results["metadatas"][0][0]
                answer = cached.get("answer", "")
                logger.info(
                    "Cache HIT: distance=%.4f (threshold=%.2f)",
                    results["distances"][0][0], 1 - MEMORY_CACHE_THRESHOLD,
                )
                return True, answer
        except Exception as e:
            logger.debug("Cache check failed: %s", e)

        return False, ""

    def get_high_risk_citations(self, query: str, embedder) -> list:
        """★ NOVEL: Retrieve citation names flagged as high-risk.

        Queries the citation_risk_index for case names that have
        historically received low CCS scores (< MEMORY_HIGH_RISK_CCS_THRESH).
        These are fed to the Prosecutor to avoid citing them.

        Args:
            query: User's legal question.
            embedder: SentenceTransformer for encoding.

        Returns:
            List of high-risk case name strings (may be empty).
        """
        q_vec = embedder.encode(query).tolist()
        try:
            results = self.risk_collection.query(
                query_embeddings=[q_vec], n_results=5
            )
            high_risk = [
                m.get("case_name", "")
                for m in results["metadatas"][0]
                if m.get("avg_ccs", 1.0) < MEMORY_HIGH_RISK_CCS_THRESH
            ]
            if high_risk:
                logger.info("High-risk citations loaded: %s", high_risk)
            return high_risk
        except Exception as e:
            logger.debug("High-risk citation lookup failed: %s", e)
            return []

    def store_verdict(self, state: LexAgentState, embedder):
        """Cache the Judge's verified verdict for future query matching.

        Upserts into verdict_cache with the query embedding as the key.
        Stores answer, confidence, avg_ccs, and timestamp as metadata.

        Args:
            state: LexAgentState after Judge has rendered verdict.
            embedder: SentenceTransformer for encoding.
        """
        q_vec = embedder.encode(state["query"]).tolist()
        doc_id = f"verdict_{abs(hash(state['query']))}"

        self.verdict_collection.upsert(
            ids=[doc_id],
            embeddings=[q_vec],
            documents=[state.get("final_answer", "")],
            metadatas=[{
                "query":      state["query"],
                "answer":     state.get("final_answer", ""),
                "confidence": float(state.get("judge_confidence", 0.0)),
                "timestamp":  datetime.now().isoformat(),
                "avg_ccs":    float(state.get("avg_ccs", 0.0)),
            }],
        )
        logger.info("Verdict cached: id=%s, confidence=%.2f",
                     doc_id, state.get("judge_confidence", 0.0))

    def update_risk_index(self, state: LexAgentState, embedder):
        """★ NOVEL: Update citation risk index with LIKELY_FAKE citations.

        For every citation scored as LIKELY_FAKE by the CCE, upserts its
        case name into citation_risk_index with a running average CCS.
        Over sessions this builds a citation hallucination knowledge base
        that prevents the same fake citations from recurring.

        Args:
            state: LexAgentState with citation_confidence_report.
            embedder: SentenceTransformer for encoding.
        """
        report = state.get("citation_confidence_report", {})
        fake_count = 0

        for cid, data in report.items():
            if data.get("tier") != "LIKELY_FAKE":
                continue

            case_name = data.get("citation", {}).get("case_name", "")
            if not case_name:
                continue

            risk_id = f"risk_{abs(hash(case_name))}"
            risk_vec = embedder.encode(case_name).tolist()

            # Compute true running average CCS with existing entry
            # Welford's online update: new_avg = prev_avg + (new_val - prev_avg) / new_count
            try:
                existing = self.risk_collection.get(ids=[risk_id])
                if existing["ids"]:
                    prev_ccs = existing["metadatas"][0].get(
                        "avg_ccs", data["ccs"]
                    )
                    prev_count = existing["metadatas"][0].get("count", 1)
                    new_count = prev_count + 1
                    new_avg_ccs = prev_ccs + (data["ccs"] - prev_ccs) / new_count
                else:
                    new_avg_ccs = data["ccs"]
                    new_count = 1
            except Exception:
                new_avg_ccs = data["ccs"]
                new_count = 1

            self.risk_collection.upsert(
                ids=[risk_id],
                embeddings=[risk_vec],
                documents=[case_name],
                metadatas=[{
                    "case_name": case_name,
                    "avg_ccs":   new_avg_ccs,
                    "count":     new_count,
                }],
            )
            fake_count += 1

        if fake_count:
            logger.info("Risk index updated: %d LIKELY_FAKE citations stored",
                        fake_count)


def make_memory_nodes(memory: AdaptiveMemory, embedder):
    """Factory: create LangGraph memory nodes from an AdaptiveMemory instance.

    Args:
        memory: Initialized AdaptiveMemory instance.
        embedder: SentenceTransformer for encoding queries.

    Returns:
        Tuple of (memory_check_node, memory_store_node) functions.
    """
    def memory_check_node(state: LexAgentState) -> dict:
        """★ NOVEL: Check verdict cache + load high-risk citation list.

        On cache hit: populates final_answer and short-circuits the pipeline.
        Always loads high-risk citations to warn Prosecutor.

        Reads: query
        Writes: memory_cache_hit, cached_answer, final_answer (if hit),
                high_risk_citations
        """
        hit, cached = memory.check_cache(state["query"], embedder)
        high_risk = memory.get_high_risk_citations(state["query"], embedder)

        out = {
            "memory_cache_hit":    hit,
            "high_risk_citations": high_risk,
        }
        if hit:
            out["cached_answer"] = cached
            out["final_answer"] = cached
            logger.info("Memory cache hit — returning cached verdict")

        return out

    def memory_store_node(state: LexAgentState) -> dict:
        """★ NOVEL: Store verdict + update citation risk index.

        Calls both store_verdict() AND update_risk_index() to build
        the cross-session hallucination knowledge base.

        Reads: query, final_answer, judge_confidence, avg_ccs,
               citation_confidence_report
        Writes: (nothing — side effects to ChromaDB)
        """
        memory.store_verdict(state, embedder)
        memory.update_risk_index(state, embedder)
        return {}

    return memory_check_node, memory_store_node
