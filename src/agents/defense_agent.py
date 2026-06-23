# LexAgent v2.0 | Phase 2 | defense_agent.py
"""
Defense Agent — DVA+ Protocol.

Adversarially challenges the Prosecutor's argument and citations.
Produces challenge_strength (0.0-1.0) which feeds into the Dynamic
Debate Controller (DDC) in Phase 3 for termination decisions.
"""

import json
from src.agents.state import LexAgentState
from src.agents.prompts import SYSTEM_DEFENSE, USER_DEFENSE
from src.agents.prosecutor_agent import (
    _format_passages, _invoke_llm, _safe_parse_json
)
from src.data.corpus_schema import CitationRecord
from src.utils.logger import get_logger

logger = get_logger(__name__)


def defense_node(state: LexAgentState) -> dict:
    """LexAgent v2.0 — Defense Node.

    Adversarially challenges the Prosecutor's argument. Produces:
      - challenge_strength: feeds DDC termination logic (Phase 3)
      - defense_concede: if True, DDC auto-terminates
      - counter_citations: with self_confidence for CCE scoring

    Reads: query, prosecutor_argument, prosecutor_citations, retrieved_passages, llm
    Writes: defense_argument, defense_citations, defense_challenges,
            challenge_strength, defense_concede, debate_history
    """
    logger.info("Defense node: challenging Prosecutor for round %d",
                state.get("debate_round", 0))

    # Format context
    context = _format_passages(state.get("retrieved_passages", []))

    # Format Prosecutor's citations for the prompt
    pros_cites_str = json.dumps(
        [c.to_dict() for c in state.get("prosecutor_citations", [])],
        indent=2
    )

    # Build prompt
    prompt = SYSTEM_DEFENSE + "\n\n" + USER_DEFENSE.format(
        query=state["query"],
        prosecutor_argument=state.get("prosecutor_argument", ""),
        prosecutor_citations=pros_cites_str,
        context=context,
    )

    # Invoke LLM
    raw = _invoke_llm(state["llm"], prompt)
    parsed = _safe_parse_json(raw, fallback_key="counter_argument")

    # Build counter-citation list
    citations = []
    for c in parsed.get("counter_citations", []):
        try:
            citations.append(CitationRecord(
                case_name=str(c.get("case_name", "")),
                court=str(c.get("court", "")),
                year=int(c.get("year", 0)),
                holding=str(c.get("holding", "")),
                self_confidence=float(c.get("self_confidence", 0.5)),
                agent_source="defense"
            ))
        except (ValueError, TypeError) as e:
            logger.warning("Skipping malformed defense citation: %s (%s)", c, e)

    # Parse scalar fields
    challenge_strength = 0.0
    try:
        challenge_strength = float(parsed.get("challenge_strength", 0.0))
        challenge_strength = min(max(challenge_strength, 0.0), 1.0)
    except (ValueError, TypeError):
        pass

    concede = bool(parsed.get("concede", False))

    challenges = parsed.get("challenges", [])
    if isinstance(challenges, str):
        challenges = [challenges]

    # Append to debate_history (accumulate, never reset)
    history = list(state.get("debate_history", []))
    history.append({
        "round":              state.get("debate_round", 0),
        "role":               "defense",
        "counter_argument":   parsed.get("counter_argument", ""),
        "challenges":         challenges,
        "counter_citations":  [c.to_dict() for c in citations],
        "challenge_strength": challenge_strength,
        "concede":            concede,
        "concede_reason":     parsed.get("concede_reason", ""),
    })

    logger.info("Defense: %d challenges, strength=%.2f, concede=%s",
                len(challenges), challenge_strength, concede)

    return {
        "defense_argument":   parsed.get("counter_argument", ""),
        "defense_citations":  citations,
        "defense_challenges": challenges,
        "challenge_strength": challenge_strength,
        "defense_concede":    concede,
        "debate_history":     history,
    }
