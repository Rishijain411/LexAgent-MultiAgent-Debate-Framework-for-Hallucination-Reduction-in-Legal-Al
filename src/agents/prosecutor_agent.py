# LexAgent v2.0 | Phase 2 | prosecutor_agent.py
"""
Prosecutor Agent — DVA+ Protocol.

Generates the strongest evidence-based legal argument with per-citation
self-confidence scores. Self-confidence feeds directly into the Citation
Confidence Engine (CCE) in Phase 3.

Also provides shared helper functions used by all agent nodes:
  - _format_passages()   — formats CorpusDocument list for LLM context
  - _invoke_llm()        — LLM call wrapper with retry
  - _safe_parse_json()   — robust JSON parser for LLM output
"""

import json
import re
import time
from typing import List

from src.agents.state import LexAgentState
from src.agents.prompts import SYSTEM_PROSECUTOR, USER_PROSECUTOR
from src.data.corpus_schema import CorpusDocument, CitationRecord
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════
# SHARED HELPERS (used by all agent nodes)
# ══════════════════════════════════════════════════════

def _format_passages(passages: List[CorpusDocument], max_chars: int = 500) -> str:
    """Format retrieved passages for inclusion in LLM prompts.

    Args:
        passages: List of CorpusDocument from hybrid retrieval.
        max_chars: Maximum characters per passage (default 500).

    Returns:
        Numbered string of passage summaries.
    """
    if not passages:
        return "(No passages retrieved)"

    lines = []
    for i, doc in enumerate(passages, 1):
        case_label = f" [{doc.case_name}]" if doc.case_name else ""
        source_label = f" ({doc.source})" if doc.source else ""
        text_preview = doc.text[:max_chars].replace("\n", " ")
        lines.append(f"[{i}]{case_label}{source_label}: {text_preview}")

    return "\n".join(lines)


def _invoke_llm(llm, prompt: str, max_retries: int = 2) -> str:
    """Invoke the LLM pipeline with retry logic.

    Args:
        llm: LangChain HuggingFacePipeline instance.
        prompt: Full prompt string (system + user combined).
        max_retries: Number of retry attempts on failure.

    Returns:
        Raw LLM output string.
    """
    for attempt in range(max_retries + 1):
        try:
            result = llm.invoke(prompt)
            if isinstance(result, str):
                return result.strip()
            # Handle AIMessage or similar objects
            return str(result).strip()
        except Exception as e:
            logger.warning(
                "LLM invocation attempt %d/%d failed: %s",
                attempt + 1, max_retries + 1, e
            )
            if attempt < max_retries:
                time.sleep(1)
            else:
                logger.error("All LLM invocation attempts failed.")
                return "{}"
    return "{}"


def _safe_parse_json(raw: str, fallback_key: str = "text") -> dict:
    """Parse JSON from LLM output, handling common formatting issues.

    Handles:
      - ```json ... ``` fences
      - Trailing commas before closing braces/brackets
      - Leading/trailing whitespace and non-JSON preamble
      - Empty strings

    Args:
        raw: Raw LLM output string.
        fallback_key: Key to use if parsing fails entirely.

    Returns:
        Parsed dict, or {fallback_key: raw} on failure.
    """
    if not raw or not raw.strip():
        return {}

    text = raw.strip()

    # Strip markdown JSON fences: ```json ... ``` or ``` ... ```
    fence_pattern = r'```(?:json)?\s*([\s\S]*?)\s*```'
    fence_match = re.search(fence_pattern, text)
    if fence_match:
        text = fence_match.group(1).strip()

    # Try to extract JSON object from surrounding text
    # Find the first { and last }
    first_brace = text.find('{')
    last_brace = text.rfind('}')
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        text = text[first_brace:last_brace + 1]

    # Remove trailing commas before } or ]
    text = re.sub(r',\s*([}\]])', r'\1', text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.warning("JSON parse failed. Raw output: %s...", raw[:200])
        return {fallback_key: raw}


# ══════════════════════════════════════════════════════
# PROSECUTOR NODE
# ══════════════════════════════════════════════════════

def prosecutor_node(state: LexAgentState) -> dict:
    """LexAgent v2.0 — Prosecutor Node.

    Generates the strongest legal argument with per-citation self-confidence
    scores. Self-confidence feeds directly into CCE (Phase 3) for CCS
    computation.

    Reads: query, jurisdiction, retrieved_passages, high_risk_citations, llm
    Writes: prosecutor_argument, prosecutor_citations, debate_history
    """
    logger.info("Prosecutor node: generating argument for round %d",
                state.get("debate_round", 0))

    # Format context from retrieved passages
    context = _format_passages(state.get("retrieved_passages", []))
    high_risk = state.get("high_risk_citations", [])

    # Build prompt
    prompt = SYSTEM_PROSECUTOR + "\n\n" + USER_PROSECUTOR.format(
        query=state["query"],
        jurisdiction=state.get("jurisdiction", "US_Federal"),
        context=context,
        high_risk_citations=json.dumps(high_risk) if high_risk else "(none)"
    )

    # Invoke LLM
    raw = _invoke_llm(state["llm"], prompt)
    parsed = _safe_parse_json(raw, fallback_key="argument")

    # Build CitationRecord list
    citations = []
    for c in parsed.get("citations", []):
        try:
            citations.append(CitationRecord(
                case_name=str(c.get("case_name", "")),
                court=str(c.get("court", "")),
                year=int(c.get("year", 0)),
                holding=str(c.get("holding", "")),
                self_confidence=float(c.get("self_confidence", 0.5)),
                agent_source="prosecutor"
            ))
        except (ValueError, TypeError) as e:
            logger.warning("Skipping malformed citation: %s (%s)", c, e)

    # Append to debate_history (accumulate, never reset)
    history = list(state.get("debate_history", []))
    history.append({
        "round":     state.get("debate_round", 0),
        "role":      "prosecutor",
        "argument":  parsed.get("argument", ""),
        "citations": [c.to_dict() for c in citations],
        "overall_confidence": parsed.get("overall_confidence", 0.0)
    })

    logger.info("Prosecutor: %d citations, confidence=%.2f",
                len(citations), parsed.get("overall_confidence", 0.0))

    return {
        "prosecutor_argument":  parsed.get("argument", ""),
        "prosecutor_citations": citations,
        "debate_history":       history,
    }
