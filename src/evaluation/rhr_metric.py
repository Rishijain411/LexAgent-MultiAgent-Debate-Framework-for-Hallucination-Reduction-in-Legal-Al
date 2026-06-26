# LexAgent v2.0 | Phase 4 | rhr_metric.py
"""
★ NOVEL METRIC: Re-Hallucination Rate (RHR)
=============================================
RHR = |{q in Q_repeated : hallucination recurs}| / |Q_repeated|

Evaluates Adaptive Memory's cross-session hallucination prevention.

50 query pairs: each original query + 1 semantically similar variant.
If Adaptive Memory works: hallucination caught in pair[0] should NOT
recur in pair[1].

No prior system (Chatlaw 2026, PROCLAIM 2026, Falkor-IRAC 2026, HalluGraph 2026)
defines this metric or tracks citation-level hallucination recurrence
across sessions. All prior systems are completely stateless — the same
hallucination can recur indefinitely.

RHR is unique to LexAgent v2.0 and directly validates the Adaptive Memory
component's cross-session citation risk tracking.
=============================================
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.evaluation.hallucination_rate import compute_hallucination_rate
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_rhr(
    query_pairs: list,
    lexagent_graph,
    known_cases: set,
    jurisdiction: str = "US_Federal",
) -> dict:
    """★ NOVEL: Compute Re-Hallucination Rate across query pairs.

    For each (original_query, similar_query) pair:
      1. Run LexAgent on original_query → check for hallucinations
      2. If hallucinations found → run LexAgent on similar_query
      3. Check if the SAME fake citation NAME recurs
      4. If intersection of fake names is non-empty → recurred

    This evaluates whether Adaptive Memory successfully prevents
    the same hallucination from recurring in semantically similar queries.

    Args:
        query_pairs: List of (original_query, similar_query) tuples.
            Typically 50 pairs for the paper evaluation.
        lexagent_graph: Compiled LexAgent LangGraph for .invoke() calls.
        known_cases: Set of real case name strings from the corpus.
        jurisdiction: Default jurisdiction for queries.

    Returns:
        Dict with keys:
            rhr: float — re-hallucination rate [0, 1]
            n_recurred: int — pairs where hallucination recurred
            n_pairs: int — total pairs evaluated (only those with
                hallucinations in the original query)
            n_pairs_with_hallucination: int — pairs where original had fakes
            details: list — per-pair details
    """
    recurred = 0
    total_pairs = len(query_pairs)
    pairs_with_hallucination = 0
    details = []

    for i, (orig_q, sim_q) in enumerate(query_pairs):
        logger.info("RHR pair %d/%d: running original query...", i + 1, total_pairs)

        # Run original query
        try:
            r1 = lexagent_graph.invoke({
                "query": orig_q,
                "jurisdiction": jurisdiction,
                "debate_round": 0,
                "debate_history": [],
                "memory_cache_hit": False,
                "high_risk_citations": [],
            })
        except Exception as e:
            logger.warning("RHR pair %d original query failed: %s", i + 1, e)
            details.append({
                "pair_idx": i,
                "original": orig_q,
                "similar": sim_q,
                "status": "original_failed",
            })
            continue

        # Extract citations from LexAgent result
        r1_preds = [_extract_lexagent_citations(r1)]
        hr1 = compute_hallucination_rate(r1_preds, known_cases)

        if hr1["n_fake"] == 0:
            # No hallucination in original → skip pair
            details.append({
                "pair_idx": i,
                "original": orig_q,
                "similar": sim_q,
                "status": "no_hallucination_in_original",
            })
            continue

        pairs_with_hallucination += 1
        logger.info(
            "RHR pair %d: %d fake citations in original, running similar...",
            i + 1, hr1["n_fake"],
        )

        # Run similar query (should benefit from Adaptive Memory)
        try:
            r2 = lexagent_graph.invoke({
                "query": sim_q,
                "jurisdiction": jurisdiction,
                "debate_round": 0,
                "debate_history": [],
                "memory_cache_hit": False,
                "high_risk_citations": [],
            })
        except Exception as e:
            logger.warning("RHR pair %d similar query failed: %s", i + 1, e)
            details.append({
                "pair_idx": i,
                "original": orig_q,
                "similar": sim_q,
                "status": "similar_failed",
            })
            continue

        r2_preds = [_extract_lexagent_citations(r2)]
        hr2 = compute_hallucination_rate(r2_preds, known_cases)

        # Check if SAME fake citation name recurred
        fake1_names = {c["cited"].lower() for c in hr1["fake_citations"]}
        fake2_names = {c["cited"].lower() for c in hr2["fake_citations"]}
        overlap = fake1_names & fake2_names

        if overlap:
            recurred += 1
            status = "recurred"
        else:
            status = "prevented"

        details.append({
            "pair_idx": i,
            "original": orig_q,
            "similar": sim_q,
            "status": status,
            "fake_original": list(fake1_names),
            "fake_similar": list(fake2_names),
            "overlap": list(overlap),
        })

    # RHR computed over pairs that had hallucinations in the original
    denominator = pairs_with_hallucination if pairs_with_hallucination > 0 else total_pairs
    rhr = round(recurred / denominator, 4) if denominator > 0 else 0.0

    logger.info(
        "RHR computed: %.4f (%d recurred / %d pairs with hallucinations, "
        "%d total pairs)",
        rhr, recurred, pairs_with_hallucination, total_pairs,
    )

    return {
        "rhr": rhr,
        "n_recurred": recurred,
        "n_pairs": total_pairs,
        "n_pairs_with_hallucination": pairs_with_hallucination,
        "details": details,
    }


def _extract_lexagent_citations(result: dict) -> dict:
    """Extract citations from a LexAgent result state into baseline format.

    Converts CitationRecord objects or dicts from judge_verified_citations
    into the baseline-compatible format used by compute_hallucination_rate.

    Args:
        result: LexAgent invoke() result state dict.

    Returns:
        Dict with 'citations' key containing list of citation dicts.
    """
    citations = []

    # Prefer judge_verified_citations (final, filtered output)
    verified = result.get("judge_verified_citations", [])
    # Fallback to prosecutor_citations if judge hasn't run
    if not verified:
        verified = result.get("prosecutor_citations", [])

    for c in verified:
        if isinstance(c, dict):
            name = c.get("case_name", "")
        else:
            name = getattr(c, "case_name", "")
        if name:
            citations.append({"case_name": name, "raw_cite": name})

    return {"citations": citations, "answer": result.get("final_answer", "")}
