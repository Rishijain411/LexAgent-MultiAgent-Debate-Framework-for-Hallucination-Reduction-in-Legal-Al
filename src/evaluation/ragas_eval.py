# LexAgent v2.0 | Phase 4 | ragas_eval.py
"""
RAGAS Evaluation Wrapper
=========================
Wraps LexAgent results into the format expected by the RAGAS library
for computing standard RAG evaluation metrics:
  - Faithfulness
  - Answer Relevancy
  - Context Precision

RAGAS (Retrieval Augmented Generation Assessment) provides widely-used
automatic evaluation metrics that complement LexAgent's novel metrics
(DCR, RHR) with established RAG quality measures.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_ragas_metrics(
    predictions: list,
    questions: list,
    contexts: list = None,
    ground_truths: list = None,
) -> dict:
    """Compute RAGAS metrics for a set of predictions.

    Wraps predictions into a HuggingFace Dataset and runs RAGAS evaluate().
    Falls back gracefully if RAGAS dependencies are unavailable.

    Args:
        predictions: List of prediction dicts with 'answer' key.
        questions: List of question strings.
        contexts: Optional list of context string lists (per question).
            If None, empty contexts are used.
        ground_truths: Optional list of ground truth answer strings.
            If None, questions are used as reference.

    Returns:
        Dict with RAGAS metric scores, or error info if computation fails.
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
        )
        from datasets import Dataset
    except ImportError as e:
        logger.warning("RAGAS dependencies not available: %s", e)
        return {
            "ragas_available": False,
            "error": str(e),
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
        }

    # Build RAGAS-compatible dataset
    answers = [p.get("answer", "") for p in predictions]

    # Contexts: list of lists (RAGAS expects List[List[str]])
    if contexts is None:
        contexts = [[""] for _ in predictions]

    # Ground truths
    if ground_truths is None:
        ground_truths = questions  # Use questions as fallback reference

    data = {
        "question": questions[:len(answers)],
        "answer": answers,
        "contexts": contexts[:len(answers)],
        "ground_truth": ground_truths[:len(answers)],
    }

    try:
        dataset = Dataset.from_dict(data)

        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
        )

        scores = {
            "ragas_available": True,
            "faithfulness": round(float(result.get("faithfulness", 0)), 4),
            "answer_relevancy": round(float(result.get("answer_relevancy", 0)), 4),
            "context_precision": round(float(result.get("context_precision", 0)), 4),
        }

        logger.info(
            "RAGAS metrics: faithfulness=%.4f, relevancy=%.4f, precision=%.4f",
            scores["faithfulness"],
            scores["answer_relevancy"],
            scores["context_precision"],
        )
        return scores

    except Exception as e:
        logger.warning("RAGAS evaluation failed: %s", e)
        return {
            "ragas_available": False,
            "error": str(e),
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
        }
