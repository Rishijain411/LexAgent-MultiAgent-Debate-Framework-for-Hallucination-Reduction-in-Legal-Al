# LexAgent v2.0 | Phase 4 | evaluation/__init__.py
"""Evaluation metrics for LexAgent v2.0.

Contains both standard metrics (HR, CAS) and novel metrics (DCR★, RHR★).
"""

from src.evaluation.hallucination_rate import compute_hallucination_rate
from src.evaluation.citation_accuracy import compute_cas
from src.evaluation.dcr_metric import compute_dcr
from src.evaluation.rhr_metric import compute_rhr
from src.evaluation.evaluator import LexAgentEvaluator

__all__ = [
    "compute_hallucination_rate",
    "compute_cas",
    "compute_dcr",
    "compute_rhr",
    "LexAgentEvaluator",
]
