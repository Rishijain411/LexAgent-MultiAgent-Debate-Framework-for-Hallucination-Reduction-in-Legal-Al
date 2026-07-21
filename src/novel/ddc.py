# LexAgent v2.0 | Phase 3 | ddc.py
"""
★ NOVEL COMPONENT: Dynamic Debate Controller (DDC)
====================================================
The DDC is LexAgent v2.0's adaptive debate termination mechanism.

NOVELTY: Instead of fixed debate rounds (as in PROCLAIM 2026 which uses
static max_rounds), the DDC dynamically decides whether to trigger a second
debate round based on three signals:
  1. avg_CCS score (citation quality signal from CCE)
  2. Number of reflection_gaps (evidence gap signal from Reflection Agent)
  3. challenge_strength (adversarial pressure signal from Defense Agent)

CONTINUE conditions (triggers second round, either path):
  Primary path — all must be true:
    - avg_CCS < DDC_CCS_CONTINUE_THRESH (0.60)    — citations are weak
    - len(reflection_gaps) >= DDC_MIN_GAPS_TO_CONTINUE (1) — gaps exist
    - debate_round < DDC_MAX_ROUNDS - 1 (< 1)     — budget allows
  Secondary path (adversarial pressure override):
    - challenge_strength > DDC_CHALLENGE_STRENGTH_THRESH (0.5) — strong challenge
    - len(reflection_gaps) >= DDC_MIN_GAPS_TO_CONTINUE (1) — gaps exist
    - debate_round < DDC_MAX_ROUNDS - 1 (< 1)     — budget allows

Both paths require the round budget check (enforced via hard stop above).

This is the first debate termination policy in legal QA that uses citation
quality signals. The ablation study (A4) in the paper directly validates
this component by replacing DDC with fixed 2 rounds.
====================================================
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from config import (
    DDC_MAX_ROUNDS, DDC_CCS_CONTINUE_THRESH, DDC_MIN_GAPS_TO_CONTINUE,
    DDC_CHALLENGE_STRENGTH_THRESH,
)
from src.agents.state import LexAgentState
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DynamicDebateController:
    """★ NOVEL: Citation-quality-driven debate termination.

    Decides whether to CONTINUE to a second debate round or TERMINATE
    and send to the Judge, based on CCE scores and Reflection Agent gaps.

    Decision logic:
      Hard stops (always TERMINATE):
        - Defense conceded
        - Maximum rounds reached
      CONTINUE if (Primary path):
        - avg_CCS < DDC_CCS_CONTINUE_THRESH AND gaps >= DDC_MIN_GAPS_TO_CONTINUE
      CONTINUE if (Secondary path):
        - challenge_strength > DDC_CHALLENGE_STRENGTH_THRESH AND gaps >= DDC_MIN_GAPS_TO_CONTINUE
      Default: TERMINATE
    """

    def decide(self, state: LexAgentState) -> tuple:
        """★ NOVEL: DDC decision logic.

        Evaluates three signals to decide debate continuation:
          1. avg_CCS from CCE (citation quality)
          2. reflection_gaps from Reflection Agent (evidence completeness)
          3. challenge_strength from Defense (adversarial pressure)

        Args:
            state: Current LexAgentState.

        Returns:
            Tuple of (decision, reason):
              - decision: "CONTINUE" or "TERMINATE"
              - reason: Human-readable explanation string.
        """
        avg_ccs         = state.get("avg_ccs", 1.0)
        gaps            = state.get("reflection_gaps", [])
        challenge_str   = state.get("challenge_strength", 0.0)
        current_round   = state.get("debate_round", 0)
        defense_concede = state.get("defense_concede", False)

        # ─── Hard stops ─────────────────────────────────
        if defense_concede:
            logger.info("DDC: Defense conceded — TERMINATE")
            return "TERMINATE", "Defense conceded — Prosecutor argument accepted"

        if current_round >= DDC_MAX_ROUNDS - 1:
            logger.info("DDC: Max rounds (%d) reached — TERMINATE", DDC_MAX_ROUNDS)
            return "TERMINATE", f"Maximum rounds ({DDC_MAX_ROUNDS}) reached"

        # ─── CONTINUE conditions ─────────────────────────
        weak_citations   = avg_ccs < DDC_CCS_CONTINUE_THRESH
        has_gaps         = len(gaps) >= DDC_MIN_GAPS_TO_CONTINUE
        strong_challenge = challenge_str > DDC_CHALLENGE_STRENGTH_THRESH

        if weak_citations and has_gaps:
            reason = (
                f"Round {current_round + 1}: avg_CCS={avg_ccs:.2f} < "
                f"{DDC_CCS_CONTINUE_THRESH} with {len(gaps)} unresolved "
                f"gap(s). Initiating Round 2 with reflection queries."
            )
            logger.info("DDC: CONTINUE — %s", reason)
            return "CONTINUE", reason

        if strong_challenge and has_gaps:
            reason = (
                f"Defense challenge_strength={challenge_str:.2f} with "
                f"{len(gaps)} gaps. Additional evidence needed."
            )
            logger.info("DDC: CONTINUE — %s", reason)
            return "CONTINUE", reason

        # ─── Default: terminate ──────────────────────────
        reason = (
            f"Sufficient evidence: avg_CCS={avg_ccs:.2f}, "
            f"gaps={len(gaps)}, round={current_round}"
        )
        logger.info("DDC: TERMINATE — %s", reason)
        return "TERMINATE", reason


def make_ddc_node(ddc: DynamicDebateController):
    """Factory: create a LangGraph DDC node from a DynamicDebateController.

    Args:
        ddc: Initialized DynamicDebateController instance.

    Returns:
        LangGraph node function.
    """
    def ddc_node(state: LexAgentState) -> dict:
        """★ NOVEL: Dynamic Debate Controller node.

        Routes to second debate round if citation quality is insufficient.
        Enables DVA+ Protocol's adaptive loop (not possible with fixed rounds).

        On CONTINUE: increments debate_round so retrieve_node uses
        reflection_queries for targeted Round 2 retrieval.

        Reads: avg_ccs, reflection_gaps, challenge_strength, debate_round,
               defense_concede
        Writes: ddc_decision, ddc_reason, debate_round (if CONTINUE)
        """
        decision, reason = ddc.decide(state)

        updates = {
            "ddc_decision": decision,
            "ddc_reason":   reason,
        }

        # If CONTINUE: increment debate_round so retrieve_node uses reflection_queries
        if decision == "CONTINUE":
            updates["debate_round"] = state.get("debate_round", 0) + 1

        return updates
    return ddc_node
