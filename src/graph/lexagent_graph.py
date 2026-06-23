# LexAgent v2.0 | Phase 2 | lexagent_graph.py
"""
LexAgent v2.0 — LangGraph StateGraph
Full 8-node DVA+ Protocol pipeline.

Node flow:
  memory_check → retrieve → prosecutor → defense → cce → reflection → ddc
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
from src.novel.cce import cce_node
from src.novel.ddc import ddc_node
from src.novel.adaptive_memory import memory_check_node, memory_store_node
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_lexagent_graph(llm: Any, hybrid_retriever: Any):
    """Build the complete LexAgent v2.0 DVA+ StateGraph.

    Creates a LangGraph compiled graph with all 8 nodes and the
    DVA+ Protocol's adaptive loop (DDC-controlled).

    Args:
        llm: LangChain HuggingFacePipeline (Mistral-7B NF4).
        hybrid_retriever: Initialized HybridRetriever instance.

    Returns:
        Compiled LangGraph ready for .invoke() calls.
    """
    builder = StateGraph(LexAgentState)

    # ── Register all 9 nodes ────────────────────────────
    builder.add_node("memory_check",  memory_check_node)
    builder.add_node("retrieve",      _make_retrieve_node(hybrid_retriever))
    builder.add_node("inject_llm",    _make_inject_llm_node(llm))
    builder.add_node("prosecutor",    prosecutor_node)
    builder.add_node("defense",       defense_node)
    builder.add_node("cce",           cce_node)            # ★ NOVEL (stub Phase 2)
    builder.add_node("reflection",    reflection_node)      # ★ NOVEL
    builder.add_node("ddc",           ddc_node)             # ★ NOVEL (stub Phase 2)
    builder.add_node("judge",         judge_node)
    builder.add_node("memory_store",  memory_store_node)    # ★ NOVEL (stub Phase 2)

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
    logger.info("LexAgent v2.0 DVA+ graph compiled: 10 nodes, 2 conditional edges")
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
