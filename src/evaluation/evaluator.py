# LexAgent v2.0 | Phase 4 | evaluator.py
"""
Master Evaluator — Unified Evaluation Orchestrator
====================================================
Runs all metrics (HR, CAS, DCR★, RHR★) for a given method and returns
a unified results dictionary. Provides both baseline-compatible and
LexAgent-specific evaluation methods.

Usage:
    evaluator = LexAgentEvaluator(known_cases, casehold_data, embedder)
    baseline_results = evaluator.evaluate("B1_zero_shot", predictions)
    lexagent_results = evaluator.evaluate_lexagent(results)
====================================================
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.evaluation.hallucination_rate import compute_hallucination_rate
from src.evaluation.citation_accuracy import compute_cas
from src.evaluation.dcr_metric import compute_dcr
from src.evaluation.rhr_metric import compute_rhr
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LexAgentEvaluator:
    """Master evaluator orchestrating all LexAgent v2.0 metrics.

    Provides a unified interface for evaluating both baselines and
    LexAgent results with the same metrics, ensuring fair comparison.

    Attributes:
        known_cases: Set of real case names from the corpus.
        casehold_data: List of CaseHOLD ground truth dicts.
        embedder: SentenceTransformer (Legal-BERT) for CAS computation.
    """

    def __init__(self, known_cases: set, casehold_data: list, embedder):
        """Initialize the master evaluator.

        Args:
            known_cases: Set of real case name strings (from known_cases.pkl).
            casehold_data: List of CaseHOLD ground truth dicts for CAS.
            embedder: SentenceTransformer (Legal-BERT) for semantic scoring.
        """
        self.known_cases = known_cases
        self.casehold_data = casehold_data
        self.embedder = embedder
        logger.info(
            "LexAgentEvaluator initialized: %d known cases, %d CaseHOLD samples",
            len(known_cases), len(casehold_data),
        )

    def evaluate(self, method_name: str, predictions: list) -> dict:
        """Evaluate a method using standard metrics (HR + CAS).

        Suitable for all baselines and LexAgent. For LexAgent-specific
        novel metrics (DCR, RHR), use evaluate_lexagent() instead.

        Args:
            method_name: Name of the method (e.g., "B1_zero_shot").
            predictions: List of prediction dicts with 'answer' and
                'citations' keys.

        Returns:
            Unified results dict with all metric scores.
        """
        logger.info("Evaluating %s: %d predictions", method_name, len(predictions))

        # Hallucination Rate
        hr = compute_hallucination_rate(predictions, self.known_cases)

        # Citation Accuracy Score (use available CaseHOLD samples)
        cas = compute_cas(
            predictions,
            self.casehold_data[:len(predictions)],
            self.embedder,
        )

        return {
            "method": method_name,
            "hr": hr["hr"],
            "cas": cas["cas"],
            "n_fake": hr["n_fake"],
            "n_total_cites": hr["n_total"],
            "n_cas_correct": cas["n_correct"],
            "n_cas_total": cas["n_total"],
            "raw_hr": hr,
            "raw_cas": cas,
        }

    def evaluate_lexagent(self, results: list) -> dict:
        """Evaluate LexAgent results with ALL metrics including novel ones.

        Adds DCR★ and DCR interpretation to the standard HR + CAS metrics.
        For RHR★, use evaluate_rhr() separately (requires live graph).

        Args:
            results: List of LexAgent result state dicts (from graph.invoke()).

        Returns:
            Unified results dict including DCR.
        """
        # Convert LexAgent state dicts to baseline-compatible format
        predictions = []
        for r in results:
            citations = []
            for c in r.get("judge_verified_citations", []):
                if isinstance(c, dict):
                    citations.append({"case_name": c.get("case_name", "")})
                else:
                    citations.append({"case_name": getattr(c, "case_name", "")})
            predictions.append({
                "answer": r.get("final_answer", ""),
                "citations": citations,
            })

        base = self.evaluate("LexAgent_DVA+", predictions)

        # ★ NOVEL: Debate Convergence Rate
        dcr = compute_dcr(results)
        base["dcr"] = dcr["dcr"]
        base["dcr_interpretation"] = dcr["interpretation"]
        base["n_converged"] = dcr["n_converged"]

        logger.info(
            "LexAgent evaluation: HR=%.4f, CAS=%.4f, DCR=%.4f",
            base["hr"], base["cas"], dcr["dcr"],
        )

        return base

    def evaluate_rhr(
        self,
        query_pairs: list,
        lexagent_graph,
        jurisdiction: str = "US_Federal",
    ) -> dict:
        """★ NOVEL: Evaluate Re-Hallucination Rate.

        Requires a live LexAgent graph instance to run pairs of queries.
        Separated from evaluate_lexagent() because it requires additional
        graph invocations (2 per pair).

        Args:
            query_pairs: List of (original_query, similar_query) tuples.
            lexagent_graph: Compiled LexAgent LangGraph.
            jurisdiction: Default jurisdiction for queries.

        Returns:
            RHR results dict.
        """
        return compute_rhr(
            query_pairs, lexagent_graph, self.known_cases, jurisdiction
        )

    @staticmethod
    def format_results_table(all_results: dict) -> str:
        """Format evaluation results as a readable table string.

        Args:
            all_results: Dict mapping method_name → results dict.

        Returns:
            Formatted table string for printing.
        """
        header = f"{'Method':<25} {'HR':>8} {'CAS':>8} {'#Fake':>8} {'#Cites':>8}"
        separator = "─" * len(header)
        lines = [separator, header, separator]

        for method, results in all_results.items():
            lines.append(
                f"{method:<25} "
                f"{results['hr']:>8.4f} "
                f"{results['cas']:>8.4f} "
                f"{results['n_fake']:>8d} "
                f"{results['n_total_cites']:>8d}"
            )

        lines.append(separator)
        return "\n".join(lines)
