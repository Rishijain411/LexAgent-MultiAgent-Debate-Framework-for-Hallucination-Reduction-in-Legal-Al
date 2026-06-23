# LexAgent v2.0 | Phase 2 | judge_agent.py
"""
Judge Agent — DVA+ Protocol.

Senior Judge that adjudicates the legal debate using CCS-filtered citations.
Discards citations with CCS < 0.40 (LIKELY_FAKE from CCE), treats
CCS 0.40-0.75 as uncertain, and bases verdict only on VERIFIED citations.

Produces the final structured output consumed by Adaptive Memory and the
user-facing response.
"""

import json
from src.agents.state import LexAgentState
from src.agents.prompts import SYSTEM_JUDGE, USER_JUDGE
from src.agents.prosecutor_agent import _invoke_llm, _safe_parse_json
from src.data.corpus_schema import CitationRecord
from src.utils.logger import get_logger

logger = get_logger(__name__)


def judge_node(state: LexAgentState) -> dict:
    """LexAgent v2.0 — Judge Node.

    Adjudicates using CCS-filtered citations from the CCE report.
    DISCARD citations with CCS < 0.40 (LIKELY_FAKE).
    TREAT citations with CCS 0.40-0.75 as UNCERTAIN.
    Base verdict on VERIFIED citations (CCS >= 0.75) only.

    Reads: query, jurisdiction, debate_history, citation_confidence_report,
           reflection_gaps, reflection_score, llm
    Writes: judge_verdict, judge_confidence, judge_verified_citations,
            judge_uncertain_citations, judge_reasoning, final_answer,
            structured_output
    """
    logger.info("Judge node: rendering verdict for round %d",
                state.get("debate_round", 0))

    # Format debate history
    debate_history_str = json.dumps(
        state.get("debate_history", []), indent=2, default=str
    )

    # Format CCS report
    ccs_report = _format_ccs_report(state.get("citation_confidence_report", {}))

    # Format reflection summary
    reflection_summary = (
        f"Gaps: {state.get('reflection_gaps', [])}. "
        f"Quality: {state.get('reflection_score', 0.5):.2f}"
    )

    # Build prompt
    prompt = SYSTEM_JUDGE + "\n\n" + USER_JUDGE.format(
        query=state["query"],
        jurisdiction=state.get("jurisdiction", "US_Federal"),
        debate_history=debate_history_str,
        ccs_report=ccs_report,
        reflection_summary=reflection_summary,
    )

    # Invoke LLM
    raw = _invoke_llm(state["llm"], prompt)
    parsed = _safe_parse_json(raw, fallback_key="verdict")

    # Build verified citation records
    verified = []
    for c in parsed.get("verified_citations", []):
        try:
            verified.append(CitationRecord(
                case_name=str(c.get("case_name", "")),
                court=str(c.get("court", "")),
                year=int(c.get("year", 0)),
                holding=str(c.get("holding", "")),
                self_confidence=float(c.get("ccs", 0.0)),
                agent_source="judge"
            ))
        except (ValueError, TypeError) as e:
            logger.warning("Skipping malformed verified citation: %s (%s)", c, e)

    # Build uncertain citation records
    uncertain = []
    for c in parsed.get("uncertain_citations", []):
        try:
            uncertain.append(CitationRecord(
                case_name=str(c.get("case_name", "")),
                court="",
                year=0,
                holding=str(c.get("note", "")),
                self_confidence=float(c.get("ccs", 0.0)),
                agent_source="judge"
            ))
        except (ValueError, TypeError) as e:
            logger.warning("Skipping malformed uncertain citation: %s (%s)", c, e)

    # Extract final answer
    final_answer = parsed.get(
        "legal_holding",
        "Insufficient evidence for a verified answer."
    )

    # Parse confidence
    confidence = 0.0
    try:
        confidence = float(parsed.get("confidence", 0.0))
        confidence = min(max(confidence, 0.0), 1.0)
    except (ValueError, TypeError):
        pass

    logger.info("Judge: verdict='%s', confidence=%.2f, "
                "%d verified, %d uncertain citations",
                parsed.get("verdict", ""), confidence,
                len(verified), len(uncertain))

    return {
        "judge_verdict":              parsed.get("verdict", ""),
        "judge_confidence":           confidence,
        "judge_verified_citations":   verified,
        "judge_uncertain_citations":  uncertain,
        "judge_reasoning":            parsed.get("reasoning", ""),
        "final_answer":               final_answer,
        "structured_output": {
            "answer":                final_answer,
            "confidence":            confidence,
            "verdict":               parsed.get("verdict", ""),
            "verified_citations":    [c.to_dict() for c in verified],
            "uncertain_citations":   [c.to_dict() for c in uncertain],
            "rejected_citations":    parsed.get("rejected_citations", []),
            "debate_rounds":         state.get("debate_round", 0) + 1,
            "reasoning":             parsed.get("reasoning", ""),
        },
    }


def _format_ccs_report(report: dict) -> str:
    """Format the CCE citation confidence report for the Judge prompt.

    Args:
        report: Dict of {citation_id: {ccs, tier, evidence, ...}}.

    Returns:
        Human-readable CCS report string, or placeholder if no report.
    """
    if not report:
        return "CCE report not yet available (Phase 3)"

    lines = []
    for cid, data in report.items():
        ccs = data.get("ccs", 0.0)
        tier = data.get("tier", "UNKNOWN")
        evidence = data.get("evidence", "")[:100]
        lines.append(f"  {cid}: CCS={ccs:.2f} [{tier}]"
                     + (f" — {evidence}" if evidence else ""))
    return "\n".join(lines)
