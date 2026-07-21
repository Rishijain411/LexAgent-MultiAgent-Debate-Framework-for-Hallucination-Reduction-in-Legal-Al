# LexAgent v2.0 | Phase 3 | cce.py
"""
★ NOVEL COMPONENT: Citation Confidence Engine (CCE)
====================================================
The CCE is LexAgent v2.0's core citation verification mechanism.

NOVELTY: Instead of binary FAKE/REAL classification (used by Falkor-IRAC 2026
and HalluGraph 2026), CCE produces a continuous Citation Confidence Score (CCS)
for every citation made by both Prosecutor and Defense agents.

CCS Formula:
  CCS = (w_exact × exact_score) + (w_fuzzy × fuzzy_score) + (w_semantic × semantic_score)
  where: w_exact=0.50, w_fuzzy=0.30, w_semantic=0.20 (from config.py)

Tier classification:
  CCS >= 0.75  → VERIFIED
  0.40-0.75    → UNCERTAIN (flagged in Judge output)
  CCS < 0.40   → LIKELY_FAKE (Judge discards, stored in Adaptive Memory)

The CCS enables:
  1. Graded confidence in Judge's verdict
  2. Dynamic Debate Controller to decide if Round 2 is needed
  3. Adaptive Memory to track high-risk citation patterns
  4. A novel evaluation metric published in the paper

No prior legal AI system (Chatlaw 2026, PROCLAIM 2026, Falkor-IRAC 2026)
defines a continuous citation confidence metric.
====================================================
"""

import os
import sys
import pickle

from fuzzywuzzy import fuzz
from sentence_transformers import util

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.agents.state import LexAgentState
from src.data.corpus_schema import CitationRecord
from src.utils.logger import get_logger
from config import (
    CCS_EXACT_WEIGHT, CCS_FUZZY_WEIGHT, CCS_SEMANTIC_WEIGHT,
    CCS_VERIFIED_THRESHOLD, CCS_UNCERTAIN_THRESHOLD,
    CCE_HOLDING_SEM_THRESHOLD, CCE_HOLDING_FALLBACK_SCORE,
    CCE_FUZZY_THRESHOLD_RATIO,
)

logger = get_logger(__name__)


class CitationConfidenceEngine:
    """★ NOVEL: Continuous Citation Confidence Scoring.

    Computes a CCS ∈ [0, 1] for every citation via 3-tier verification:
      Tier 1 — Exact name match against known_cases corpus
      Tier 2 — Fuzzy string match (fuzzywuzzy ratio)
      Tier 3 — Semantic similarity (Legal-BERT cosine)

    Attributes:
        collection: ChromaDB collection for the legal corpus.
        embedder: SentenceTransformer (Legal-BERT) for semantic scoring.
        known_cases: Set of real case names from the corpus.
    """

    def __init__(self, chroma_collection, embedder, known_cases_path: str):
        """Initialize CCE with corpus collection and known case names.

        Args:
            chroma_collection: ChromaDB collection with legal documents.
            embedder: SentenceTransformer for semantic similarity.
            known_cases_path: Path to pickled set of known case names.
        """
        self.collection = chroma_collection
        self.embedder = embedder
        self.known_cases: set = self._load_known_cases(known_cases_path)
        logger.info("CCE initialized: %d known cases loaded", len(self.known_cases))

    def _load_known_cases(self, path: str) -> set:
        """Load known case names from pickle file.

        Args:
            path: Path to known_cases.pkl.

        Returns:
            Set of case name strings, or empty set on failure.
        """
        try:
            with open(path, "rb") as f:
                cases = pickle.load(f)
            logger.info("Loaded %d known cases from %s", len(cases), path)
            return cases
        except Exception as e:
            logger.warning("Could not load known cases from %s: %s", path, e)
            return set()

    def compute_ccs(self, citation: CitationRecord) -> dict:
        """★ NOVEL: Compute Citation Confidence Score (CCS).

        3-tier verification producing a continuous score ∈ [0, 1]:
          CCS = 0.50 × exact_score + 0.30 × fuzzy_score + 0.20 × semantic_score

        Args:
            citation: CitationRecord from Prosecutor or Defense.

        Returns:
            Dict with ccs, tier, per-tier scores, best_match, evidence, citation.
        """
        case_name = citation.case_name.strip().lower()

        # ─── Tier 1: Exact name match ───────────────────
        exact_score = 0.0
        exact_evidence = ""
        normalized_corpus = {c.lower().strip() for c in self.known_cases}

        if case_name in normalized_corpus:
            exact_score = 1.0
            # Verify holding via semantic similarity against stored document
            try:
                chroma_result = self.collection.query(
                    query_texts=[citation.case_name],
                    n_results=1,
                    where={"case_name": {"$eq": citation.case_name}}
                )
                if chroma_result["documents"] and chroma_result["documents"][0]:
                    retrieved_text = chroma_result["documents"][0][0]
                    holding_vec = self.embedder.encode(
                        citation.holding, convert_to_tensor=True
                    )
                    doc_vec = self.embedder.encode(
                        retrieved_text[:500], convert_to_tensor=True
                    )
                    sem_sim = float(util.cos_sim(holding_vec, doc_vec))
                    # Demote if holding doesn't semantically match stored text
                    exact_score = 1.0 if sem_sim > CCE_HOLDING_SEM_THRESHOLD else CCE_HOLDING_FALLBACK_SCORE
                    exact_evidence = retrieved_text[:200]
            except Exception as e:
                logger.debug("Exact match ChromaDB lookup failed: %s", e)
                # Keep exact_score = 1.0 if name matched but DB lookup failed
                pass

        # ─── Tier 2: Fuzzy match ────────────────────────
        fuzzy_score = 0.0
        best_match = ""
        for real_case in self.known_cases:
            ratio = fuzz.ratio(case_name, real_case.lower().strip()) / 100.0
            if ratio > fuzzy_score:
                fuzzy_score = ratio
                best_match = real_case

        # Only credit fuzzy score if it meets a minimum relevance threshold
        # (85% of VERIFIED threshold = 0.6375)
        fuzzy_threshold = CCS_VERIFIED_THRESHOLD * CCE_FUZZY_THRESHOLD_RATIO
        fuzzy_score = fuzzy_score if fuzzy_score >= fuzzy_threshold else 0.0

        # ─── Tier 3: Semantic similarity ────────────────
        semantic_score = 0.0
        if citation.holding:
            try:
                results = self.collection.query(
                    query_texts=[citation.case_name + " " + citation.holding],
                    n_results=1,
                )
                if results["documents"] and results["documents"][0]:
                    retrieved = results["documents"][0][0]
                    h_vec = self.embedder.encode(
                        citation.holding, convert_to_tensor=True
                    )
                    r_vec = self.embedder.encode(
                        retrieved[:500], convert_to_tensor=True
                    )
                    semantic_score = float(util.cos_sim(h_vec, r_vec))
            except Exception as e:
                logger.debug("Semantic similarity lookup failed: %s", e)

        # ─── CCS Weighted Aggregation (★ NOVEL formula) ─
        ccs = (CCS_EXACT_WEIGHT    * exact_score +
               CCS_FUZZY_WEIGHT    * fuzzy_score +
               CCS_SEMANTIC_WEIGHT * semantic_score)
        ccs = round(min(max(ccs, 0.0), 1.0), 4)

        # ─── Tier label ─────────────────────────────────
        if ccs >= CCS_VERIFIED_THRESHOLD:
            tier = "VERIFIED"
        elif ccs >= CCS_UNCERTAIN_THRESHOLD:
            tier = "UNCERTAIN"
        else:
            tier = "LIKELY_FAKE"

        return {
            "ccs":            ccs,
            "tier":           tier,
            "exact_score":    round(exact_score, 3),
            "fuzzy_score":    round(fuzzy_score, 3),
            "semantic_score": round(semantic_score, 3),
            "best_match":     best_match,
            "evidence":       exact_evidence,
            "citation":       citation.to_dict(),
        }

    def run_on_state(self, state: LexAgentState) -> tuple:
        """Run CCE on all citations in state.

        Processes every citation from both Prosecutor and Defense agents.

        Args:
            state: Current LexAgentState.

        Returns:
            Tuple of (report_dict, avg_ccs):
              - report_dict: {citation_key: {ccs, tier, scores, ...}}
              - avg_ccs: Mean CCS across all citations (0.5 if none).
        """
        all_citations = (state.get("prosecutor_citations", []) +
                         state.get("defense_citations", []))

        report = {}
        ccs_values = []

        for cite in all_citations:
            key = f"{cite.agent_source}::{cite.case_name}"
            result = self.compute_ccs(cite)
            report[key] = result
            ccs_values.append(result["ccs"])

        avg_ccs = (round(sum(ccs_values) / len(ccs_values), 4)
                   if ccs_values else 0.0)

        logger.info(
            "CCE scored %d citations: avg_CCS=%.4f | "
            "VERIFIED=%d, UNCERTAIN=%d, LIKELY_FAKE=%d",
            len(ccs_values), avg_ccs,
            sum(1 for v in report.values() if v["tier"] == "VERIFIED"),
            sum(1 for v in report.values() if v["tier"] == "UNCERTAIN"),
            sum(1 for v in report.values() if v["tier"] == "LIKELY_FAKE"),
        )
        return report, avg_ccs


def make_cce_node(cce: CitationConfidenceEngine):
    """Factory: create a LangGraph CCE node from a CitationConfidenceEngine.

    Args:
        cce: Initialized CitationConfidenceEngine instance.

    Returns:
        LangGraph node function.
    """
    def cce_node(state: LexAgentState) -> dict:
        """★ NOVEL: Citation Confidence Engine node.

        Replaces binary FAKE/REAL with continuous CCS ∈ [0, 1] per citation.
        CCS feeds into DDC (termination) and Judge (verdict filtering).

        Reads: prosecutor_citations, defense_citations
        Writes: citation_confidence_report, avg_ccs
        """
        report, avg_ccs = cce.run_on_state(state)
        return {
            "citation_confidence_report": report,
            "avg_ccs": avg_ccs,
        }
    return cce_node
