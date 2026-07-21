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

    def evaluate_lexagent(self, results: list[dict]) -> dict:
        """Processes raw LangGraph state histories into a unified format for metric scoring.

        Handles three citation sources from the DVA+ pipeline:
          1. prosecutor_citations — Prosecutor's proposed citations
          2. defense_citations   — Defense's counter-citations
          3. judge_verified_citations — Judge's final verified set (cache-hit results)

        For memory cache-hit results, only judge_verified_citations exist.
        All three pools are merged and deduplicated by case_name before scoring.

        Args:
            results: List of raw LangGraph state dicts from run_lexagent_full().

        Returns:
            Unified metrics dict with hr, cas, dcr, dcr_interpretation,
            and cache_hit_count.
        """
        formatted_predictions = []
        cache_hit_count = 0

        for r in results:
            seen_names = set()
            extracted_citations = []

            # Track cache hits (these skip debate, so only judge_verified_citations
            # are populated — they carry the verified citations from the prior session)
            if r.get("memory_cache_hit", False):
                cache_hit_count += 1

            # Source 1: Debate-round citations (prosecutor + defense)
            proposed_records = (
                r.get("prosecutor_citations", []) +
                r.get("defense_citations", [])
            )
            # Source 2: Judge-verified citations (populated on cache hits and
            # after judge completes even in non-cache paths)
            verified_records = r.get("judge_verified_citations", [])

            for record in proposed_records + verified_records:
                if isinstance(record, dict):
                    name = record.get("case_name", "")
                else:
                    name = getattr(record, "case_name", "")

                name = name.strip()
                if name and name not in seen_names:
                    seen_names.add(name)
                    extracted_citations.append({"case_name": name})

            formatted_predictions.append({
                "answer": r.get("final_answer", ""),
                "citations": extracted_citations,
            })

        # Run primary evaluation
        base = self.evaluate("LexAgent_DVA+", formatted_predictions)

        # Calculate novel debate convergence metrics
        dcr_data = compute_dcr(results)
        base["dcr"] = dcr_data["dcr"]
        base["dcr_interpretation"] = dcr_data["interpretation"]
        base["cache_hit_count"] = cache_hit_count

        logger.info(
            "LexAgent evaluation: HR=%.4f, CAS=%.4f, DCR=%.4f, cache_hits=%d",
            base["hr"], base["cas"], base["dcr"], cache_hit_count,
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
