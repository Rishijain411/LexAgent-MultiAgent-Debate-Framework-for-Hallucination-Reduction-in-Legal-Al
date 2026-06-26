# LexAgent v2.0 | Phase 4 | citation_accuracy.py
"""
Citation Accuracy Score (CAS) — Against CaseHOLD Ground Truth
==============================================================
CAS = |{c : semantic_sim(c.holding, gt_holding) > 0.70}| / |C_total|

Evaluates whether the model's cited holdings semantically match the
ground-truth holdings from the CaseHOLD dataset.

Uses Legal-BERT (nlpaueb/legal-bert-base-uncased) cosine similarity
with a threshold of 0.70. Same embedder instance used across the
entire pipeline (no additional model loading).
==============================================================
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_cas(
    predictions: list,
    casehold_data: list,
    embedder,
) -> dict:
    """Compute Citation Accuracy Score (CAS) against CaseHOLD ground truth.

    CAS = |{c: semantic_sim(c.holding, gt_holding) > 0.70}| / |C_total|

    Uses Legal-BERT cosine similarity between predicted answer/holding
    and the ground-truth holding from CaseHOLD.

    Args:
        predictions: List of prediction dicts with 'answer' key.
        casehold_data: List of CaseHOLD ground truth dicts.
            Each must have 'holding_0' (or holding text in 'text' key).
        embedder: SentenceTransformer (Legal-BERT) for encoding.

    Returns:
        Dict with keys:
            cas: float — citation accuracy score [0, 1]
            n_correct: int — number of semantically correct predictions
            n_total: int — total predictions evaluated
            per_sample: list — per-sample similarity scores
    """
    from sentence_transformers import util

    correct = 0
    total = 0
    per_sample = []

    for pred, gt in zip(predictions, casehold_data):
        pred_holding = pred.get("answer", "")

        # CaseHOLD ground truth: try 'holding_0' first, then 'text'
        gt_holding = gt.get("holding_0", gt.get("text", ""))

        if not pred_holding or not gt_holding:
            continue

        # Encode with Legal-BERT
        p_vec = embedder.encode(pred_holding, convert_to_tensor=True)
        g_vec = embedder.encode(gt_holding, convert_to_tensor=True)

        sim = float(util.cos_sim(p_vec, g_vec))

        if sim > 0.70:
            correct += 1

        total += 1
        per_sample.append({
            "similarity": round(sim, 4),
            "correct": sim > 0.70,
        })

    cas = round(correct / total, 4) if total > 0 else 0.0

    logger.info(
        "CAS computed: %.4f (%d correct / %d total)",
        cas, correct, total,
    )

    return {
        "cas": cas,
        "n_correct": correct,
        "n_total": total,
        "per_sample": per_sample,
    }
