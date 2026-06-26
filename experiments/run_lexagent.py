# LexAgent v2.0 | Phase 4 | run_lexagent.py
"""
Run Full LexAgent v2.0 DVA+ on 200 LegalBench Questions
=========================================================
Executes the complete DVA+ Protocol pipeline on all 200 LegalBench
evaluation questions. Saves full state including debate_history,
citation_confidence_report, ddc_decision per result.

Reports DCR★ alongside HR and CAS for the paper.
Batch processing (50 per batch) with intermediate saves to Google Drive.

Results saved to: DRIVE_BASE/results/LexAgent_DVA+_results.json
=========================================================
"""

import json
import os
import sys
import time
from typing import List, Tuple

from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import DRIVE_BASE
from src.evaluation.evaluator import LexAgentEvaluator
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _serialize_result(result: dict) -> dict:
    """Serialize a LexAgent result state dict for JSON storage.

    Converts CitationRecord objects and other non-serializable types
    to dicts/primitives.

    Args:
        result: Raw LexAgent invoke() result state dict.

    Returns:
        JSON-serializable dict.
    """
    serialized = {}
    for key, value in result.items():
        # Skip the LLM pipeline object
        if key == "llm":
            continue
        # Convert CitationRecord lists
        if key in ("prosecutor_citations", "defense_citations",
                    "judge_verified_citations", "judge_uncertain_citations"):
            serialized[key] = [
                c.to_dict() if hasattr(c, "to_dict") else c
                for c in (value or [])
            ]
        # Convert CorpusDocument lists
        elif key == "retrieved_passages":
            serialized[key] = [
                d.to_dict() if hasattr(d, "to_dict") else d
                for d in (value or [])
            ]
        else:
            try:
                json.dumps(value)  # Test serializability
                serialized[key] = value
            except (TypeError, ValueError):
                serialized[key] = str(value)

    return serialized


def _save_intermediate(
    results: list,
    save_dir: str,
    method_name: str = "LexAgent_DVA+",
) -> str:
    """Save intermediate results to Drive.

    Args:
        results: List of serialized result dicts.
        save_dir: Directory to save results.
        method_name: Method name for filename.

    Returns:
        Path to saved file.
    """
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f"{method_name}_results.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info("Saved %d LexAgent results → %s", len(results), filepath)
    return filepath


def run_lexagent_full(
    questions: List[Tuple[str, str]],
    lexagent_graph,
    evaluator: LexAgentEvaluator,
    save_dir: str = None,
    batch_size: int = 50,
) -> dict:
    """Run full LexAgent v2.0 DVA+ on all questions.

    Executes the complete 8-node pipeline for each question, saving
    debate_history, ccs_report, ddc_decision per result.

    Args:
        questions: List of (query, jurisdiction) tuples.
        lexagent_graph: Compiled LexAgent LangGraph.
        evaluator: LexAgentEvaluator instance.
        save_dir: Directory for saving results.
            Defaults to DRIVE_BASE/results/.
        batch_size: Questions per intermediate save (default: 50).

    Returns:
        Dict with evaluation metrics and raw results.
    """
    if save_dir is None:
        save_dir = os.path.join(DRIVE_BASE, "results")

    print(f"\n{'═' * 50}")
    print("Running LexAgent v2.0 DVA+ Protocol")
    print(f"{'═' * 50}")

    raw_results = []       # Full state dicts for evaluate_lexagent
    serialized_results = []  # Serialized for JSON storage
    start_time = time.time()

    for i, (q, j) in enumerate(tqdm(questions, desc="LexAgent DVA+")):
        try:
            result = lexagent_graph.invoke({
                "query": q,
                "jurisdiction": j,
                "debate_round": 0,
                "debate_history": [],
                "memory_cache_hit": False,
                "high_risk_citations": [],
            })

            raw_results.append(result)
            serialized_results.append(_serialize_result(result))

            # Log debate info
            ddc = result.get("ddc_decision", "N/A")
            avg_ccs = result.get("avg_ccs", 0)
            cache_hit = result.get("memory_cache_hit", False)
            logger.info(
                "Q%d: DDC=%s, avg_CCS=%.3f, cache_hit=%s",
                i + 1, ddc, avg_ccs, cache_hit,
            )

        except Exception as e:
            logger.warning("LexAgent failed on question %d: %s", i, e)
            # Store a minimal error result
            error_result = {
                "query": q,
                "jurisdiction": j,
                "final_answer": f"Error: {e}",
                "judge_verified_citations": [],
                "prosecutor_citations": [],
                "defense_concede": False,
                "ddc_decision": "ERROR",
                "avg_ccs": 0.0,
            }
            raw_results.append(error_result)
            serialized_results.append(error_result)

        # Intermediate save
        if (i + 1) % batch_size == 0:
            _save_intermediate(serialized_results, save_dir)
            elapsed = time.time() - start_time
            logger.info(
                "LexAgent: %d/%d complete (%.1fs elapsed)",
                i + 1, len(questions), elapsed,
            )

    # Final save
    _save_intermediate(serialized_results, save_dir)

    # Evaluate with all metrics (including DCR★)
    metrics = evaluator.evaluate_lexagent(raw_results)

    elapsed = time.time() - start_time
    print(f"\n{'═' * 50}")
    print(f"LexAgent v2.0 DVA+ Results:")
    print(f"  HR  = {metrics['hr']:.4f}")
    print(f"  CAS = {metrics['cas']:.4f}")
    print(f"  DCR = {metrics['dcr']:.4f} ({metrics['dcr_interpretation']})")
    print(f"  Time: {elapsed:.1f}s ({elapsed/len(questions):.1f}s/question)")
    print(f"{'═' * 50}\n")

    return {
        "metrics": metrics,
        "raw_results": raw_results,
        "serialized_results": serialized_results,
    }
