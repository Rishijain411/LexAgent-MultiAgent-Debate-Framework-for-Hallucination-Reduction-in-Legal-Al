# LexAgent v2.0 | Phase 3 | lexagent_graph.py
"""
LexAgent v2.0 — LangGraph StateGraph
Full 8-node DVA+ Protocol pipeline.

Node flow:
  memory_check → retrieve → inject_llm → prosecutor → defense → cce → reflection → ddc
    ├─ CONTINUE → retrieve (Round 2 with reflection_queries)
    └─ TERMINATE → judge → memory_store → END

  memory_check also short-circuits to END on cache hit.

★ NOVEL: The DDC conditional edge enables the DVA+ Protocol's adaptive
loop — the first citation-quality-driven debate termination in legal QA.
"""

import os
import sys
from typing import Any

from langgraph.graph import StateGraph, END

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.agents.state import LexAgentState
from src.agents.prosecutor_agent import prosecutor_node
from src.agents.defense_agent import defense_node
from src.agents.reflection_agent import reflection_node
from src.agents.judge_agent import judge_node
from src.novel.cce import CitationConfidenceEngine, make_cce_node
from src.novel.ddc import DynamicDebateController, make_ddc_node
from src.novel.adaptive_memory import AdaptiveMemory, make_memory_nodes
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_lexagent_graph(
    llm: Any,
    hybrid_retriever: Any,
    cce: CitationConfidenceEngine,
    ddc: DynamicDebateController,
    memory: AdaptiveMemory,
    embedder: Any,
):
    """Build the complete LexAgent v2.0 DVA+ StateGraph.

    Creates a LangGraph compiled graph with all 8 nodes and the
    DVA+ Protocol's adaptive loop (DDC-controlled).

    Phase 3 upgrade: accepts real CCE, DDC, and AdaptiveMemory instances
    instead of stubs, enabling full DVA+ Protocol functionality.

    Args:
        llm: LangChain HuggingFacePipeline (Mistral-7B NF4).
        hybrid_retriever: Initialized HybridRetriever instance.
        cce: Initialized CitationConfidenceEngine instance.
        ddc: Initialized DynamicDebateController instance.
        memory: Initialized AdaptiveMemory instance.
        embedder: SentenceTransformer (Legal-BERT) for memory operations.

    Returns:
        Compiled LangGraph ready for .invoke() calls.
    """
    # ── Create node functions from novel components ─────
    memory_check_node, memory_store_node = make_memory_nodes(memory, embedder)
    cce_node_fn = make_cce_node(cce)
    ddc_node_fn = make_ddc_node(ddc)

    builder = StateGraph(LexAgentState)

    # ── Register all 10 nodes ───────────────────────────
    builder.add_node("memory_check",  memory_check_node)    # ★ NOVEL (Phase 3)
    builder.add_node("retrieve",      _make_retrieve_node(hybrid_retriever))
    builder.add_node("inject_llm",    _make_inject_llm_node(llm))
    builder.add_node("prosecutor",    prosecutor_node)
    builder.add_node("defense",       defense_node)
    builder.add_node("cce",           cce_node_fn)           # ★ NOVEL (Phase 3)
    builder.add_node("reflection",    reflection_node)       # ★ NOVEL
    builder.add_node("ddc",           ddc_node_fn)           # ★ NOVEL (Phase 3)
    builder.add_node("judge",         judge_node)
    builder.add_node("memory_store",  memory_store_node)     # ★ NOVEL (Phase 3)

    # ── Entry point ─────────────────────────────────────
    builder.set_entry_point("memory_check")

    # ── Conditional: cache hit → END, else → retrieve ───
    builder.add_conditional_edges(
        "memory_check",
        _route_after_memory_check,
        {"cache_hit": END, "proceed": "retrieve"}
    )

    # ── Linear flow through debate pipeline ─────────────
    builder.add_edge("retrieve",    "inject_llm")
    builder.add_edge("inject_llm",  "prosecutor")
    builder.add_edge("prosecutor",  "defense")
    builder.add_edge("defense",     "cce")
    builder.add_edge("cce",         "reflection")
    builder.add_edge("reflection",  "ddc")

    # ── ★ NOVEL: DDC conditional routing ────────────────
    # CONTINUE → loops back to retrieve for Round 2 with reflection_queries
    # TERMINATE → sends to Judge for final verdict
    builder.add_conditional_edges(
        "ddc",
        _route_after_ddc,
        {"CONTINUE": "retrieve", "TERMINATE": "judge"}
    )

    # ── Post-verdict flow ───────────────────────────────
    builder.add_edge("judge",        "memory_store")
    builder.add_edge("memory_store", END)

    compiled = builder.compile()
    logger.info("LexAgent v2.0 DVA+ graph compiled (Phase 3): "
                "10 nodes, 2 conditional edges, full CCE+DDC+AM")
    return compiled


# ══════════════════════════════════════════════════════
# ROUTING FUNCTIONS
# ══════════════════════════════════════════════════════

def _route_after_memory_check(state: LexAgentState) -> str:
    """Route based on Adaptive Memory cache hit.

    Returns:
        "cache_hit" to short-circuit to END, "proceed" to enter debate.
    """
    if state.get("memory_cache_hit", False):
        logger.info("Memory cache hit — skipping debate pipeline")
        return "cache_hit"
    return "proceed"


def _route_after_ddc(state: LexAgentState) -> str:
    """★ NOVEL: Dynamic Debate Controller routing.

    CONTINUE: injects reflection_queries into the next retrieve call (Round 2).
    TERMINATE: sends accumulated debate history to Judge for final verdict.

    Returns:
        "CONTINUE" or "TERMINATE"
    """
    decision = state.get("ddc_decision", "TERMINATE")
    logger.info("DDC decision: %s — %s", decision, state.get("ddc_reason", ""))
    return decision


# ══════════════════════════════════════════════════════
# NODE FACTORY FUNCTIONS
# ══════════════════════════════════════════════════════

def _make_inject_llm_node(llm: Any):
    """Create a node that injects the LLM pipeline into state.

    This avoids serialization issues with passing the LLM as part
    of the initial invoke dict. The LLM is injected via closure.
    """
    def inject_llm_node(state: LexAgentState) -> dict:
        return {"llm": llm}
    return inject_llm_node


def _make_retrieve_node(hybrid_retriever: Any):
    """Create the hybrid retrieval node.

    On Round 0: retrieves using the original query.
    On Round 1+: ★ NOVEL — augments query with reflection_queries
    generated by the Reflection Agent, enabling targeted evidence
    retrieval for the DVA+ adaptive loop.

    Args:
        hybrid_retriever: Initialized HybridRetriever.

    Returns:
        LangGraph node function.
    """
    def retrieve_node(state: LexAgentState) -> dict:
        query = state["query"]
        jurisdiction = state.get("jurisdiction", "")
        current_round = state.get("debate_round", 0)

        if current_round > 0 and state.get("reflection_queries"):
            # ★ NOVEL: Reflection-guided retrieval augmentation
            # Append top-2 reflection queries to original query
            augmented = query + " " + " ".join(
                state["reflection_queries"][:2]
            )
            logger.info(
                "Round %d: augmented query with %d reflection queries",
                current_round, min(len(state["reflection_queries"]), 2)
            )
            results = hybrid_retriever.retrieve(augmented, jurisdiction)
        else:
            results = hybrid_retriever.retrieve(query, jurisdiction)

        entity_map = hybrid_retriever.get_entity_map(results)

        logger.info("Retrieved %d passages (%d entity map entries)",
                    len(results), len(entity_map))

        return {
            "retrieved_passages": results,
            "entity_map":         entity_map,
            "debate_round":       current_round,
        }

    return retrieve_node
