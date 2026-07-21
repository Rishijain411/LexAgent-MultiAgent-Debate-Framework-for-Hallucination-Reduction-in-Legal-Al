# LexAgent v2.0 | Phase 4 | hallucination_rate.py
"""
Hallucination Rate (HR) — Primary Evaluation Metric
=====================================================
HR = |C_fake| / |C_total|

A citation is classified as FAKE if:
  max(FuzzyWuzzy.ratio(cited_case, kc) for kc in known_cases) < 85

This is the primary metric for evaluating LexAgent's hallucination
reduction capability. Target: HR < 10%.

Used across ALL methods (baselines + LexAgent + ablations) for fair
comparison. The known_cases set is built from the SCOTUS + CaseHOLD
corpus during Phase 1 (build_corpus.py).
=====================================================
"""

import os
import sys
from typing import List

from fuzzywuzzy import fuzz

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import FUZZY_MATCH_THRESHOLD
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_hallucination_rate(
    predictions: List[dict],
    known_cases: set,
) -> dict:
    """Compute Hallucination Rate (HR) across a set of predictions.

    HR = |C_fake| / |C_total|

    A citation is fake if its best FuzzyWuzzy ratio against ALL known
    case names is < 85. This threshold balances between catching truly
    fabricated citations and tolerating minor name variations.

    Args:
        predictions: List of prediction dicts, each containing a
            'citations' key with list of {'case_name': str, ...}.
        known_cases: Set of real case name strings from the corpus.

    Returns:
        Dict with keys:
            hr: float — hallucination rate [0, 1]
            n_fake: int — number of fake citations found
            n_total: int — total citations evaluated
            fake_citations: list — details of each fake citation
    """
    total = 0
    fake = 0
    fake_list = []

    # Pre-normalize known cases for consistent matching
    known_lower = {kc.lower().strip() for kc in known_cases if kc}

    for pred in predictions:
        for cite in pred.get("citations", []):
            case_name = cite.get("case_name", "").strip()
            if not case_name:
                continue

            total += 1
            case_lower = case_name.lower().strip()

            # Find best fuzzy match across all known cases
            best_score = 0
            best_match = ""
            for kc in known_cases:
                kc_lower = kc.lower().strip()
                ratio = fuzz.ratio(case_lower, kc_lower)
                if ratio > best_score:
                    best_score = ratio
                    best_match = kc

            if best_score < FUZZY_MATCH_THRESHOLD:
                fake += 1
                fake_list.append({
                    "cited": case_name,
                    "best_match": best_match,
                    "best_match_score": best_score,
                })

    hr = round(fake / total, 4) if total > 0 else 0.0

    logger.info(
        "HR computed: %.4f (%d fake / %d total citations)",
        hr, fake, total,
    )

    return {
        "hr": hr,
        "n_fake": fake,
        "n_total": total,
        "fake_citations": fake_list,
    }
