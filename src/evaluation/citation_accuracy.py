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

from sentence_transformers import util

from config import CAS_SEMANTIC_THRESHOLD
from src.utils.logger import get_logger

logger = get_logger(__name__)

def compute_cas(predictions: list, ground_truth_data: list, embedder) -> dict:
    """Computes semantic verification scores against matching dataset ground truths.

    CAS = |{c : semantic_sim(c.holding, gt_holding) > CAS_SEMANTIC_THRESHOLD}| / |C_total|

    Args:
        predictions: List of prediction dicts with 'answer' key.
        ground_truth_data: List of ground truth dicts with 'answer' or 'holding_0' key.
        embedder: SentenceTransformer (Legal-BERT) for semantic scoring.

    Returns:
        Dict with keys: cas (float), n_correct (int), n_total (int).
    """
    correct = 0
    total = 0
    
    for pred, gt in zip(predictions, ground_truth_data):
        pred_holding = pred.get("answer", "")
        
        # Fallback handling to support both LegalBench 'answer' keys and CaseHOLD structures
        gt_holding = gt.get("answer", gt.get("holding_0", ""))
        
        if not pred_holding or not gt_holding: 
            continue
            
        total += 1
        p_vec = embedder.encode(pred_holding, convert_to_tensor=True)
        g_vec = embedder.encode(gt_holding, convert_to_tensor=True)
        
        if float(util.cos_sim(p_vec, g_vec)) > CAS_SEMANTIC_THRESHOLD: 
            correct += 1
            
    cas = round(correct / total, 4) if total > 0 else 0.0
    return {"cas": cas, "n_correct": correct, "n_total": total}