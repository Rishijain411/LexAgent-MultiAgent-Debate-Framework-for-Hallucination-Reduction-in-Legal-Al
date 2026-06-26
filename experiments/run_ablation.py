# LexAgent v2.0 | Phase 4 | run_ablation.py
"""
Ablation Study — 4 Variants Removing One Novel Component Each
================================================================
  A1: w/o Defense node (Prosecutor → CCE → Reflection → DDC → Judge)
  A2: w/o CCE (skip CCE node; avg_ccs=1.0, empty CCS report)
  A3: w/o Adaptive Memory (replace with stateless pass-throughs)
  A4: w/o DDC (replace with fixed 1-round termination)

Each variant builds a MODIFIED LangGraph and runs on the same 200
LegalBench questions. Results are compared against full LexAgent DVA+
to validate each novel component's contribution.

Results saved to: DRIVE_BASE/results/ablation_{variant}_results.json
================================================================
"""

import json
import os
import sys
import time
from typing import List, Tuple

from tqdm import tqdm
from langgraph.graph import StateGraph, END

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import DRIVE_BASE
from src.agents.state import LexAgentState
from src.agents.prosecutor_agent import prosecutor_node
from src.agents.defense_agent import defense_node
from src.agents.reflection_agent import reflection_node
from src.agents.judge_agent import judge_node
from src.novel.cce import CitationConfidenceEngine, make_cce_node
from src.novel.ddc import DynamicDebateController, make_ddc_node
from src.novel.adaptive_memory import AdaptiveMemory, make_memory_nodes
from src.graph.lexagent_graph import (
    _make_retrieve_node,
    _make_inject_llm_node,
    _route_after_memory_check,
    _route_after_ddc,
)
from src.evaluation.evaluator import LexAgentEvaluator
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════
# ABLATION-SPECIFIC STUB NODES
# ══════════════════════════════════════════════════════

def _stub_defense_node(state: LexAgentState) -> dict:
    """A1 stub: Skip Defense entirely. No challenges, auto-concede."""
    return {
        "defense_argument": "",
        "defense_citations": [],
        "defense_challenges": [],
        "defense_concede": True,
        "challenge_strength": 0.0,
    }


def _make_stub_cce_node():
    """A2 stub: CCE returns empty report with avg_ccs=1.0."""
    def stub_cce_node(state: LexAgentState) -> dict:
        return {
            "citation_confidence_report": {},
            "avg_ccs": 1.0,  # All citations appear verified
        }
    return stub_cce_node


def _make_stub_memory_nodes():
    """A3 stub: Stateless memory — no caching, no risk tracking."""
    def stub_memory_check(state: LexAgentState) -> dict:
        return {
            "memory_cache_hit": False,
            "high_risk_citations": [],
        }

    def stub_memory_store(state: LexAgentState) -> dict:
        return {}

    return stub_memory_check, stub_memory_store


def _make_stub_ddc_node():
    """A4 stub: DDC always terminates after round 0 (fixed 1 round)."""
    def stub_ddc_node(state: LexAgentState) -> dict:
        return {
            "ddc_decision": "TERMINATE",
            "ddc_reason": "Ablation A4: fixed 1-round termination",
        }
    return stub_ddc_node


# ══════════════════════════════════════════════════════
# ABLATION GRAPH BUILDER
# ══════════════════════════════════════════════════════

def build_ablation_graph(
    variant: str,
    llm,
    hybrid_retriever,
    cce: CitationConfidenceEngine,
    ddc: DynamicDebateController,
    memory: AdaptiveMemory,
    embedder,
):
    """Build a modified LangGraph for an ablation variant.

    Each variant removes exactly one novel component while keeping
    all others intact, enabling isolated contribution measurement.

    Args:
        variant: One of "A1_no_defense", "A2_no_cce", "A3_no_memory",
            "A4_no_ddc".
        llm: LangChain HuggingFacePipeline.
        hybrid_retriever: Initialized HybridRetriever.
        cce: Initialized CitationConfidenceEngine.
        ddc: Initialized DynamicDebateController.
        memory: Initialized AdaptiveMemory.
        embedder: SentenceTransformer (Legal-BERT).

    Returns:
        Compiled LangGraph for the ablation variant.

    Raises:
        ValueError: If variant is not recognized.
    """
    # Determine which nodes to use based on variant
    if variant == "A1_no_defense":
        # Skip defense: use stub that auto-concedes
        defense_fn = _stub_defense_node
        cce_fn = make_cce_node(cce)
        ddc_fn = make_ddc_node(ddc)
        mem_check, mem_store = make_memory_nodes(memory, embedder)

    elif variant == "A2_no_cce":
        # CCE returns empty report, avg_ccs=1.0
        defense_fn = defense_node
        cce_fn = _make_stub_cce_node()
        ddc_fn = make_ddc_node(ddc)
        mem_check, mem_store = make_memory_nodes(memory, embedder)

    elif variant == "A3_no_memory":
        # Replace memory nodes with stateless stubs
        defense_fn = defense_node
        cce_fn = make_cce_node(cce)
        ddc_fn = make_ddc_node(ddc)
        mem_check, mem_store = _make_stub_memory_nodes()

    elif variant == "A4_no_ddc":
        # DDC always terminates after round 0
        defense_fn = defense_node
        cce_fn = make_cce_node(cce)
        ddc_fn = _make_stub_ddc_node()
        mem_check, mem_store = make_memory_nodes(memory, embedder)

    else:
        raise ValueError(
            f"Unknown ablation variant: {variant}. "
            f"Expected: A1_no_defense, A2_no_cce, A3_no_memory, A4_no_ddc"
        )

    # Build the graph (same structure as full LexAgent)
    builder = StateGraph(LexAgentState)

    builder.add_node("memory_check",  mem_check)
    builder.add_node("retrieve",      _make_retrieve_node(hybrid_retriever))
    builder.add_node("inject_llm",    _make_inject_llm_node(llm))
    builder.add_node("prosecutor",    prosecutor_node)
    builder.add_node("defense",       defense_fn)
    builder.add_node("cce",           cce_fn)
    builder.add_node("reflection",    reflection_node)
    builder.add_node("ddc",           ddc_fn)
    builder.add_node("judge",         judge_node)
    builder.add_node("memory_store",  mem_store)

    # Entry point
    builder.set_entry_point("memory_check")

    # Conditional: cache hit → END, else → retrieve
    builder.add_conditional_edges(
        "memory_check",
        _route_after_memory_check,
        {"cache_hit": END, "proceed": "retrieve"},
    )

    # Linear flow
    builder.add_edge("retrieve",    "inject_llm")
    builder.add_edge("inject_llm",  "prosecutor")
    builder.add_edge("prosecutor",  "defense")
    builder.add_edge("defense",     "cce")
    builder.add_edge("cce",         "reflection")
    builder.add_edge("reflection",  "ddc")

    # DDC conditional routing
    builder.add_conditional_edges(
        "ddc",
        _route_after_ddc,
        {"CONTINUE": "retrieve", "TERMINATE": "judge"},
    )

    # Post-verdict flow
    builder.add_edge("judge",        "memory_store")
    builder.add_edge("memory_store", END)

    compiled = builder.compile()
    logger.info("Ablation graph compiled: variant=%s", variant)
    return compiled


# ══════════════════════════════════════════════════════
# ABLATION RUNNER
# ══════════════════════════════════════════════════════

def _serialize_result(result: dict) -> dict:
    """Serialize an ablation result for JSON storage."""
    serialized = {}
    for key, value in result.items():
        if key == "llm":
            continue
        if key in ("prosecutor_citations", "defense_citations",
                    "judge_verified_citations", "judge_uncertain_citations"):
            serialized[key] = [
                c.to_dict() if hasattr(c, "to_dict") else c
                for c in (value or [])
            ]
        elif key == "retrieved_passages":
            serialized[key] = [
                d.to_dict() if hasattr(d, "to_dict") else d
                for d in (value or [])
            ]
        else:
            try:
                json.dumps(value)
                serialized[key] = value
            except (TypeError, ValueError):
                serialized[key] = str(value)
    return serialized


def run_ablation(
    variant: str,
    questions: List[Tuple[str, str]],
    ablation_graph,
    evaluator: LexAgentEvaluator,
    save_dir: str = None,
    batch_size: int = 50,
) -> dict:
    """Run a single ablation variant on all questions.

    Args:
        variant: Ablation variant name (e.g., "A1_no_defense").
        questions: List of (query, jurisdiction) tuples.
        ablation_graph: Compiled ablation LangGraph.
        evaluator: LexAgentEvaluator instance.
        save_dir: Directory for saving results.
        batch_size: Questions per intermediate save.

    Returns:
        Dict with evaluation metrics and raw results.
    """
    if save_dir is None:
        save_dir = os.path.join(DRIVE_BASE, "results")

    print(f"\n{'═' * 50}")
    print(f"Running Ablation: {variant}")
    print(f"{'═' * 50}")

    raw_results = []
    serialized_results = []
    start_time = time.time()

    for i, (q, j) in enumerate(tqdm(questions, desc=f"Ablation {variant}")):
        try:
            result = ablation_graph.invoke({
                "query": q,
                "jurisdiction": j,
                "debate_round": 0,
                "debate_history": [],
                "memory_cache_hit": False,
                "high_risk_citations": [],
            })
            raw_results.append(result)
            serialized_results.append(_serialize_result(result))

        except Exception as e:
            logger.warning("Ablation %s failed on Q%d: %s", variant, i, e)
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

        if (i + 1) % batch_size == 0:
            filepath = os.path.join(save_dir, f"ablation_{variant}_results.json")
            os.makedirs(save_dir, exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(serialized_results, f, indent=2)

    # Final save
    filepath = os.path.join(save_dir, f"ablation_{variant}_results.json")
    os.makedirs(save_dir, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(serialized_results, f, indent=2)

    # Evaluate
    metrics = evaluator.evaluate_lexagent(raw_results)
    metrics["method"] = f"Ablation_{variant}"

    elapsed = time.time() - start_time
    print(
        f"\nAblation {variant}: HR={metrics['hr']:.4f} | "
        f"CAS={metrics['cas']:.4f} | DCR={metrics['dcr']:.4f} | "
        f"Time={elapsed:.1f}s"
    )

    return {
        "metrics": metrics,
        "raw_results": raw_results,
        "serialized_results": serialized_results,
    }


def run_all_ablations(
    questions: List[Tuple[str, str]],
    llm,
    hybrid_retriever,
    cce: CitationConfidenceEngine,
    ddc: DynamicDebateController,
    memory: AdaptiveMemory,
    embedder,
    evaluator: LexAgentEvaluator,
    save_dir: str = None,
    batch_size: int = 50,
) -> dict:
    """Run all 4 ablation variants.

    Args:
        questions: List of (query, jurisdiction) tuples.
        llm: LangChain HuggingFacePipeline.
        hybrid_retriever: Initialized HybridRetriever.
        cce: Initialized CitationConfidenceEngine.
        ddc: Initialized DynamicDebateController.
        memory: Initialized AdaptiveMemory.
        embedder: SentenceTransformer (Legal-BERT).
        evaluator: LexAgentEvaluator instance.
        save_dir: Directory for saving results.
        batch_size: Questions per intermediate save.

    Returns:
        Dict mapping variant_name → evaluation results.
    """
    if save_dir is None:
        save_dir = os.path.join(DRIVE_BASE, "results")

    variants = ["A1_no_defense", "A2_no_cce", "A3_no_memory", "A4_no_ddc"]
    all_results = {}

    for variant in variants:
        graph = build_ablation_graph(
            variant, llm, hybrid_retriever, cce, ddc, memory, embedder
        )
        result = run_ablation(
            variant, questions, graph, evaluator, save_dir, batch_size
        )
        all_results[variant] = result["metrics"]

    # Print comparison table
    print(f"\n{'═' * 60}")
    print("ABLATION STUDY RESULTS")
    print(f"{'═' * 60}")
    print(LexAgentEvaluator.format_results_table(all_results))
    print(f"{'═' * 60}\n")

    # Save summary
    summary_path = os.path.join(save_dir, "ablation_summary.json")
    summary = {v: {k: val for k, val in m.items()
                   if k not in ("raw_hr", "raw_cas")}
                for v, m in all_results.items()}
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return all_results
