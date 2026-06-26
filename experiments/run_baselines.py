# LexAgent v2.0 | Phase 4 | run_baselines.py
"""
Run All 4 Baselines on 200 LegalBench Questions
==================================================
Executes B1 (Zero-Shot), B2 (Naive RAG), B3 (Self-Consistency), and
B4 (CoT RAG) on the same 200 LegalBench questions used for LexAgent.

All baselines use the IDENTICAL:
  - Mistral-7B-Instruct-v0.3 NF4 4-bit model
  - ChromaDB corpus and Legal-BERT embedder
  - 200 LegalBench evaluation questions

Batch processing (50 per batch) with intermediate saves to Google Drive
for Colab runtime safety.

Results saved to: DRIVE_BASE/results/{method}_results.json
==================================================
"""

import json
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import DRIVE_BASE
from src.baselines.zero_shot import zero_shot_answer
from src.baselines.naive_rag import naive_rag_answer
from src.baselines.self_consistency_rag import self_consistency_answer
from src.baselines.cot_rag import cot_rag_answer
from src.evaluation.evaluator import LexAgentEvaluator
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_legalbench_questions(
    dataset_path: str = None,
) -> List[Tuple[str, str]]:
    """Load 200 LegalBench questions as (query, jurisdiction) tuples.

    Args:
        dataset_path: Path to legalbench_dataset.json.
            Defaults to DRIVE_BASE/legalbench_dataset.json.

    Returns:
        List of (query_text, jurisdiction) tuples.
    """
    if dataset_path is None:
        dataset_path = os.path.join(DRIVE_BASE, "legalbench_dataset.json")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = []
    for sample in data:
        # LegalBench samples have various text fields depending on subtask
        query = sample.get("text", sample.get("question", ""))

        # Assign jurisdiction based on subtask content
        subtask = sample.get("subtask", "")
        if "india" in subtask.lower():
            jurisdiction = "India"
        elif "state" in subtask.lower():
            jurisdiction = "US_State"
        else:
            jurisdiction = "US_Federal"

        if query:
            questions.append((query, jurisdiction))

    logger.info("Loaded %d LegalBench questions from %s", len(questions), dataset_path)
    return questions[:200]  # Cap at 200


def _save_intermediate(
    predictions: list,
    method_name: str,
    save_dir: str,
) -> str:
    """Save intermediate results to Drive for Colab safety.

    Args:
        predictions: List of prediction dicts to save.
        method_name: Method name for filename.
        save_dir: Directory to save results.

    Returns:
        Path to saved file.
    """
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, f"{method_name}_results.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    logger.info("Saved %d results → %s", len(predictions), filepath)
    return filepath


def _print_results_table(all_results: dict):
    """Print a formatted comparison table of all baseline results.

    Args:
        all_results: Dict mapping method_name → evaluation results dict.
    """
    print("\n" + "═" * 60)
    print("BASELINE COMPARISON RESULTS")
    print("═" * 60)
    print(LexAgentEvaluator.format_results_table(all_results))
    print("═" * 60 + "\n")


def run_all_baselines(
    questions: List[Tuple[str, str]],
    llm,
    retriever,
    embedder,
    evaluator: LexAgentEvaluator,
    save_dir: str = None,
    batch_size: int = 50,
) -> dict:
    """Run all 4 baselines on LegalBench questions.

    Processes questions in batches with intermediate saves to Drive.
    Reports HR and CAS per method after completion.

    Args:
        questions: List of (query, jurisdiction) tuples.
        llm: LangChain HuggingFacePipeline (Mistral-7B NF4).
        retriever: HybridRetriever instance.
        embedder: SentenceTransformer (Legal-BERT) for self-consistency.
        evaluator: LexAgentEvaluator instance.
        save_dir: Directory for saving results.
            Defaults to DRIVE_BASE/results/.
        batch_size: Questions per intermediate save (default: 50).

    Returns:
        Dict mapping method_name → evaluation results dict.
    """
    if save_dir is None:
        save_dir = os.path.join(DRIVE_BASE, "results")

    # Define baseline methods
    methods: Dict[str, Callable] = {
        "B1_zero_shot": lambda q, j: zero_shot_answer(q, j, llm),
        "B2_naive_rag": lambda q, j: naive_rag_answer(q, j, llm, retriever),
        "B3_self_consistency": lambda q, j: self_consistency_answer(
            q, j, llm, retriever, embedder
        ),
        "B4_cot_rag": lambda q, j: cot_rag_answer(q, j, llm, retriever),
    }

    all_results = {}

    for method_name, fn in methods.items():
        print(f"\n{'═' * 50}")
        print(f"Running {method_name}...")
        print(f"{'═' * 50}")

        preds = []
        start_time = time.time()

        for i, (q, j) in enumerate(tqdm(questions, desc=method_name)):
            try:
                result = fn(q, j)
                preds.append(result)
            except Exception as e:
                logger.warning(
                    "%s failed on question %d: %s", method_name, i, e
                )
                preds.append({
                    "answer": f"Error: {e}",
                    "citations": [],
                    "method": method_name,
                })

            # Intermediate save every batch_size questions
            if (i + 1) % batch_size == 0:
                _save_intermediate(preds, method_name, save_dir)
                logger.info(
                    "%s: %d/%d complete (%.1fs elapsed)",
                    method_name, i + 1, len(questions),
                    time.time() - start_time,
                )

        # Final save
        _save_intermediate(preds, method_name, save_dir)

        # Evaluate
        metrics = evaluator.evaluate(method_name, preds)
        all_results[method_name] = metrics

        elapsed = time.time() - start_time
        print(
            f"{method_name}: HR={metrics['hr']:.4f} | "
            f"CAS={metrics['cas']:.4f} | "
            f"Time={elapsed:.1f}s"
        )

    # Print summary table
    _print_results_table(all_results)

    # Save summary
    summary_path = os.path.join(save_dir, "baselines_summary.json")
    summary_serializable = {}
    for method, result in all_results.items():
        summary_serializable[method] = {
            k: v for k, v in result.items()
            if k not in ("raw_hr", "raw_cas")  # Skip large nested dicts
        }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_serializable, f, indent=2)
    logger.info("Summary saved → %s", summary_path)

    return all_results
