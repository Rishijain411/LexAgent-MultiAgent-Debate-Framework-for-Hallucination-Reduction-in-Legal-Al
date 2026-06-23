# LexAgent v2.0 | Phase 2 | state.py
"""
LangGraph TypedDict state definition for the DVA+ Protocol.

Every node in the LexAgent v2.0 pipeline reads from and writes to this
shared state. Fields are grouped by pipeline stage for clarity.
"""

from typing import TypedDict, List, Optional, Any
from src.data.corpus_schema import CorpusDocument, CitationRecord


class LexAgentState(TypedDict):
    """Complete state schema for the LexAgent v2.0 DVA+ pipeline.

    This TypedDict is shared across all 8 LangGraph nodes:
      memory_check → retrieve → prosecutor → defense → cce → reflection → ddc → judge → memory_store

    Fields are grouped by the pipeline stage that primarily writes them.
    """

    # ── LLM PIPELINE (injected at invoke time) ───────
    llm:                    Any              # LangChain HuggingFacePipeline

    # ── INPUT ────────────────────────────────────────
    query:                  str
    jurisdiction:           str              # "US_Federal" | "US_State" | "India"

    # ── RETRIEVAL ────────────────────────────────────
    retrieved_passages:     List[CorpusDocument]
    entity_map:             dict             # {case_name: CorpusDocument} from HybridRetriever

    # ── DEBATE ROUND TRACKING ────────────────────────
    debate_round:           int              # current round (0-indexed, max DDC_MAX_ROUNDS-1)
    debate_history:         List[dict]       # accumulates ALL rounds for Judge

    # ── PROSECUTOR ───────────────────────────────────
    prosecutor_argument:    str
    prosecutor_citations:   List[CitationRecord]  # includes self_confidence per citation

    # ── DEFENSE ──────────────────────────────────────
    defense_argument:       str
    defense_citations:      List[CitationRecord]
    defense_challenges:     List[str]        # specific challenges to Prosecutor
    defense_concede:        bool             # True if Defense concedes
    challenge_strength:     float            # 0.0-1.0 (feeds DDC)

    # ── REFLECTION AGENT (★ NOVEL) ───────────────────
    reflection_gaps:        List[str]        # unaddressed legal premises
    reflection_queries:     List[str]        # targeted retrieval queries for Round 2
    reflection_score:       float            # 0.0-1.0 argument quality assessment

    # ── CCE OUTPUT (★ NOVEL) ─────────────────────────
    citation_confidence_report: dict         # {citation_id: {ccs, tier, evidence, ...}}
    avg_ccs:                float            # mean CCS across all citations this round
    high_risk_citations:    List[str]        # cases flagged from Adaptive Memory

    # ── DDC DECISION (★ NOVEL) ───────────────────────
    ddc_decision:           str              # "CONTINUE" | "TERMINATE"
    ddc_reason:             str              # explanation string

    # ── JUDGE ────────────────────────────────────────
    judge_verdict:          str
    judge_confidence:       float
    judge_verified_citations:   List[CitationRecord]
    judge_uncertain_citations:  List[CitationRecord]
    judge_reasoning:        str

    # ── ADAPTIVE MEMORY (★ NOVEL) ────────────────────
    memory_cache_hit:       bool             # True if query resolved from cache
    cached_answer:          Optional[str]    # populated if cache hit

    # ── FINAL OUTPUT ─────────────────────────────────
    final_answer:           str
    structured_output:      dict
