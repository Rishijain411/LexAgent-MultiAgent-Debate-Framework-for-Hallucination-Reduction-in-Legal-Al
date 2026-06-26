# LexAgent v2.0 | Phase 4 | gradio_app.py
"""
LexAgent v2.0 Gradio Demo — DVA+ Protocol
============================================
Interactive web interface for LexAgent v2.0.
Deploys on HuggingFace Spaces (free, permanent URL for paper).

Features:
  - Legal question input + jurisdiction selector
  - Verified answer with citation confidence report (★ novel)
  - Color-coded CCS tiers (VERIFIED/UNCERTAIN/LIKELY_FAKE)
  - Debug panel showing DVA+ Protocol internals
  - 3 example queries (US Federal, US State, India)

Launch: python demo/gradio_app.py
  → share=True gives a public URL for paper reviewers
============================================
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _format_ccs_html(report: dict) -> str:
    """Format CCS citation confidence report as styled HTML table.

    Color-codes each citation by its CCS tier:
      VERIFIED    → green  (#E1F5EE)
      UNCERTAIN   → amber  (#FAEEDA)
      LIKELY_FAKE → red    (#FCEBEB)

    Args:
        report: Citation confidence report dict from CCE node.
            Keys are citation IDs, values contain 'ccs' and 'tier'.

    Returns:
        HTML string with a styled table, or message if no citations.
    """
    if not report:
        return (
            '<div style="padding:16px;color:#888;font-style:italic;">'
            "No citations were made in this response."
            "</div>"
        )

    tier_colors = {
        "VERIFIED": "#E1F5EE",
        "UNCERTAIN": "#FAEEDA",
        "LIKELY_FAKE": "#FCEBEB",
    }

    tier_icons = {
        "VERIFIED": "✅",
        "UNCERTAIN": "⚠️",
        "LIKELY_FAKE": "❌",
    }

    rows = ""
    for cid, data in report.items():
        tier = data.get("tier", "UNCERTAIN")
        ccs = data.get("ccs", 0.0)
        color = tier_colors.get(tier, "white")
        icon = tier_icons.get(tier, "")
        best_match = data.get("best_match", "—")

        rows += (
            f'<tr style="background:{color}">'
            f"<td>{cid}</td>"
            f"<td><strong>{ccs:.3f}</strong></td>"
            f"<td>{icon} {tier}</td>"
            f"<td>{best_match}</td>"
            f"</tr>"
        )

    return (
        '<table style="width:100%;border-collapse:collapse;font-size:14px;">'
        '<thead><tr style="background:#f5f5f5;font-weight:bold;">'
        "<th style='padding:8px;text-align:left;'>Citation</th>"
        "<th style='padding:8px;text-align:left;'>CCS ★</th>"
        "<th style='padding:8px;text-align:left;'>Status</th>"
        "<th style='padding:8px;text-align:left;'>Best Match</th>"
        "</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table>"
    )


def _format_debate_html(result: dict) -> str:
    """Format debate history as styled HTML for the debug panel.

    Args:
        result: LexAgent invoke() result state dict.

    Returns:
        HTML string summarizing the debate flow.
    """
    history = result.get("debate_history", [])
    if not history:
        return "<p>No debate history recorded.</p>"

    html_parts = []
    for entry in history:
        role = entry.get("role", "unknown").capitalize()
        rnd = entry.get("round", 0) + 1
        n_cites = len(entry.get("citations", []))
        conf = entry.get("overall_confidence", 0)
        arg_preview = entry.get("argument", "")[:200]

        role_color = "#2196F3" if role == "Prosecutor" else "#FF5722"
        html_parts.append(
            f'<div style="margin:4px 0;padding:8px;border-left:3px solid {role_color};">'
            f"<strong>Round {rnd} — {role}</strong> "
            f"({n_cites} citations, conf={conf:.2f})<br>"
            f'<span style="color:#666;font-size:13px;">{arg_preview}...</span>'
            f"</div>"
        )

    return "".join(html_parts)


def create_demo(lexagent_graph, known_cases: set = None):
    """Create the Gradio Blocks demo for LexAgent v2.0.

    Args:
        lexagent_graph: Compiled LexAgent LangGraph.
        known_cases: Optional set of known case names (for display).

    Returns:
        Gradio Blocks demo instance.
    """
    import gradio as gr

    def run_query(query: str, jurisdiction: str):
        """Execute LexAgent DVA+ pipeline and format outputs.

        Args:
            query: User's legal question.
            jurisdiction: Selected jurisdiction.

        Returns:
            Tuple of (answer, ccs_html, debate_html, debug_info).
        """
        if not query.strip():
            return (
                "Please enter a legal question.",
                "",
                "",
                "",
            )

        try:
            result = lexagent_graph.invoke({
                "query": query,
                "jurisdiction": jurisdiction,
                "debate_round": 0,
                "debate_history": [],
                "memory_cache_hit": False,
                "high_risk_citations": [],
            })
        except Exception as e:
            logger.error("LexAgent invoke failed: %s", e)
            return (
                f"Error: {e}",
                "",
                "",
                f"Error during processing: {e}",
            )

        # Final answer
        answer = result.get("final_answer", "No verified answer available.")

        # CCS Report (★ Novel)
        ccs_report = result.get("citation_confidence_report", {})
        ccs_html = _format_ccs_html(ccs_report)

        # Debate History
        debate_html = _format_debate_html(result)

        # Debug info
        structured = result.get("structured_output", {})
        n_rounds = structured.get("debate_rounds", 1)
        ddc_decision = result.get("ddc_decision", "N/A")
        cache_hit = result.get("memory_cache_hit", False)
        avg_ccs = result.get("avg_ccs", 0)
        judge_conf = result.get("judge_confidence", 0)
        n_verified = len(result.get("judge_verified_citations", []))
        n_uncertain = len(result.get("judge_uncertain_citations", []))
        n_gaps = len(result.get("reflection_gaps", []))

        debug = (
            f"═══ DVA+ Protocol Summary ═══\n"
            f"Debate rounds:     {n_rounds}\n"
            f"DDC decision:      {ddc_decision}\n"
            f"  Reason:          {result.get('ddc_reason', 'N/A')}\n"
            f"Cache hit:         {cache_hit}\n"
            f"Avg CCS (★):       {avg_ccs:.3f}\n"
            f"Judge confidence:  {judge_conf:.3f}\n"
            f"Verified cites:    {n_verified}\n"
            f"Uncertain cites:   {n_uncertain}\n"
            f"Reflection gaps:   {n_gaps}\n"
            f"Challenge strength:{result.get('challenge_strength', 0):.3f}"
        )

        return answer, ccs_html, debate_html, debug

    # ── Build Gradio UI ──────────────────────────────────
    with gr.Blocks(
        title="LexAgent v2.0 — Verified Legal QA",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            "# ⚖️ LexAgent v2.0\n"
            "**DVA+ Protocol** — Adversarial Multi-Agent Legal QA "
            "with Citation Confidence Scoring\n\n"
            "Enter a legal question below. LexAgent will retrieve relevant "
            "case law, run a Prosecutor–Defense debate, verify all citations "
            "with the Citation Confidence Engine (★ novel), and deliver a "
            "verified answer."
        )

        with gr.Row():
            with gr.Column(scale=3):
                query_input = gr.Textbox(
                    label="Legal Question",
                    placeholder=(
                        "e.g. Can a landlord evict a tenant without "
                        "notice in California?"
                    ),
                    lines=2,
                )
            with gr.Column(scale=1):
                juris_input = gr.Dropdown(
                    ["US_Federal", "US_State", "India"],
                    label="Jurisdiction",
                    value="US_Federal",
                )

        submit_btn = gr.Button(
            "Run LexAgent DVA+ ↗",
            variant="primary",
        )

        # Output sections
        answer_out = gr.Textbox(
            label="✅ Verified Answer",
            lines=5,
            interactive=False,
        )

        with gr.Row():
            with gr.Column():
                ccs_out = gr.HTML(
                    label="Citation Confidence Report (★ Novel metric)",
                )
            with gr.Column():
                debate_out = gr.HTML(
                    label="Debate Flow",
                )

        debug_out = gr.Textbox(
            label="🔍 Debug: DVA+ Protocol Internals",
            lines=10,
            interactive=False,
        )

        # Example queries (including India for multi-jurisdiction)
        gr.Examples(
            [
                [
                    "Can a landlord evict a tenant without notice in California?",
                    "US_State",
                ],
                [
                    "What are the conditions for anticipatory bail in India?",
                    "India",
                ],
                [
                    "Does the Fourth Amendment apply to private actors?",
                    "US_Federal",
                ],
            ],
            inputs=[query_input, juris_input],
        )

        # Wire up the submit button
        submit_btn.click(
            run_query,
            inputs=[query_input, juris_input],
            outputs=[answer_out, ccs_out, debate_out, debug_out],
        )

    return demo


if __name__ == "__main__":
    import pickle
    from config import CHROMA_CORPUS_PATH, KNOWN_CASES_PATH
    from src.models.load_model import load_mistral_7b, load_embedder
    from src.retrieval.dense_retriever import DenseRetriever
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.novel.cce import CitationConfidenceEngine
    from src.novel.ddc import DynamicDebateController
    from src.novel.adaptive_memory import AdaptiveMemory
    from src.graph.lexagent_graph import build_lexagent_graph
    import chromadb

    print("Loading components...")

    # Load model + embedder
    model, tokenizer, llm = load_mistral_7b()
    embedder = load_embedder()

    # Load ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_CORPUS_PATH)
    collection = client.get_or_create_collection("legal_corpus")

    # Load known cases
    with open(KNOWN_CASES_PATH, "rb") as f:
        known_cases = pickle.load(f)

    # Build retrievers
    dense = DenseRetriever(collection, embedder)
    bm25 = BM25Retriever.load_index()
    hybrid = HybridRetriever(dense, bm25)

    # Novel components
    cce = CitationConfidenceEngine(collection, embedder, KNOWN_CASES_PATH)
    ddc = DynamicDebateController()
    memory = AdaptiveMemory()

    # Build graph
    graph = build_lexagent_graph(llm, hybrid, cce, ddc, memory, embedder)

    # Create and launch demo
    demo = create_demo(graph, known_cases)
    demo.launch(share=True)  # share=True for public URL
