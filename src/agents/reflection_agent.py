# LexAgent v2.0 | Phase 2 | reflection_agent.py
"""
★ NOVEL COMPONENT: Reflection Agent
=====================================
LexAgent v2.0 introduces the Reflection Agent — a Self-RAG-style gap identification
mechanism embedded within adversarial legal debate.

After each debate round, the Reflection Agent:
  1. Reviews both sides' arguments for logical gaps
  2. Identifies unaddressed legal premises
  3. Generates targeted retrieval queries to fill evidence gaps
  4. Produces an argument quality score (reflection_score)

This is the FIRST system to combine Self-RAG-style reflection with adversarial
legal debate. PROCLAIM (2026) uses progressive retrieval but not structured
gap analysis from argument content. LexAgent's Reflection Agent feeds into
the Dynamic Debate Controller (DDC) to decide whether a second round is needed.

Key outputs:
  - reflection_gaps:    list of unaddressed legal premises
  - reflection_queries: targeted retrieval queries for Round 2 (if DDC decides CONTINUE)
  - reflection_score:   0.0-1.0 overall argument quality assessment

No prior legal QA system (Chatlaw 2026, PROCLAIM 2026, Falkor-IRAC 2026,
HalluGraph 2026) integrates reflection-based gap analysis with adversarial
debate. This is one of LexAgent v2.0's five novelty claims.
=====================================
"""

import json
from src.agents.state import LexAgentState
from src.agents.prompts import SYSTEM_REFLECTION, USER_REFLECTION
from src.agents.prosecutor_agent import _invoke_llm, _safe_parse_json
from src.utils.logger import get_logger

logger = get_logger(__name__)


def reflection_node(state: LexAgentState) -> dict:
    """★ NOVEL: Reflection Agent node.

    Self-RAG-style gap detection within adversarial legal debate.
    Identifies unaddressed legal premises and generates targeted
    retrieval queries for Round 2 (if DDC decides to CONTINUE).

    This node runs AFTER Prosecutor, Defense, and CCE to leverage
    both the debate arguments and citation confidence scores.

    Reads: query, prosecutor_argument, defense_argument,
           citation_confidence_report, debate_round, llm
    Writes: reflection_gaps, reflection_queries, reflection_score,
            debate_history
    """
    logger.info("Reflection node: analyzing debate quality for round %d",
                state.get("debate_round", 0))

    # Build CCE summary for the prompt
    cce_summary = _build_cce_summary(state)

    # Build prompt
    prompt = SYSTEM_REFLECTION + "\n\n" + USER_REFLECTION.format(
        query=state["query"],
        prosecutor_argument=state.get("prosecutor_argument", ""),
        defense_argument=state.get("defense_argument", ""),
        cce_report_summary=cce_summary,
    )

    # Invoke LLM
    raw = _invoke_llm(state["llm"], prompt)
    parsed = _safe_parse_json(raw, fallback_key="gaps")

    # Extract outputs
    gaps = parsed.get("gaps", [])
    if isinstance(gaps, str):
        gaps = [gaps]

    queries = parsed.get("targeted_queries", [])
    if isinstance(queries, str):
        queries = [queries]

    quality = 0.5
    try:
        quality = float(parsed.get("argument_quality", 0.5))
        quality = min(max(quality, 0.0), 1.0)
    except (ValueError, TypeError):
        pass

    # Append to debate_history (accumulate, never reset)
    history = list(state.get("debate_history", []))
    history.append({
        "round":            state.get("debate_round", 0),
        "role":             "reflection",
        "gaps":             gaps,
        "targeted_queries": queries,
        "quality":          quality,
        "continue_debate":  parsed.get("continue_debate", False),
        "reason":           parsed.get("reason", ""),
    })

    logger.info("Reflection: %d gaps found, quality=%.2f, %d targeted queries",
                len(gaps), quality, len(queries))

    return {
        "reflection_gaps":    gaps,
        "reflection_queries": queries,
        "reflection_score":   quality,
        "debate_history":     history,
    }


def _build_cce_summary(state: LexAgentState) -> str:
    """Build a text summary of the CCE citation confidence report.

    Works with both the Phase 2 stub (placeholder CCS=0.5) and
    the full Phase 3 CCE implementation.

    Args:
        state: Current LexAgentState.

    Returns:
        Human-readable summary of citation confidence scores.
    """
    report = state.get("citation_confidence_report", {})

    if not report:
        # Phase 2 fallback: no CCE report available yet
        all_cites = (state.get("prosecutor_citations", []) +
                     state.get("defense_citations", []))
        return f"{len(all_cites)} citations made. CCE scores pending (Phase 3)."

    # Build summary from actual CCE report
    lines = []
    for cid, data in report.items():
        ccs = data.get("ccs", 0.0)
        tier = data.get("tier", "UNKNOWN")
        lines.append(f"  {cid}: CCS={ccs:.2f} [{tier}]")

    avg_ccs = state.get("avg_ccs", 0.5)
    header = f"Average CCS: {avg_ccs:.2f} | {len(report)} citations scored"
    return header + "\n" + "\n".join(lines)
