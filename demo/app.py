"""Gradio demo: paste or upload a contract, get highlighted clauses, risks and a summary.

  python demo/app.py          (needs the local LLM server to be running, see README)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import gradio as gr  # noqa: E402

from contract_review.llm import LLM  # noqa: E402
from contract_review.pipeline import run_multiagent  # noqa: E402

COLORS = {"Low": "#9bd49b", "Medium": "#f5d76e", "High": "#f19a9a"}
LLM_CLIENT = LLM()


def review(text: str, file):
    if file is not None:
        text = Path(file if isinstance(file, str) else file.name).read_text(encoding="utf-8", errors="ignore")
    if not text or not text.strip():
        return [], [], "Please paste a contract or upload a .txt file.", ""
    res = run_multiagent(LLM_CLIENT, text)

    segments, pos = [], 0
    for c in sorted(res["clauses"], key=lambda c: c["start"]):
        if c["start"] < pos:
            continue
        if c["start"] > pos:
            segments.append((text[pos:c["start"]], None))
        segments.append((text[c["start"]:c["end"]], c.get("risk", "Medium")))
        pos = c["end"]
    segments.append((text[pos:], None))

    table = [[c["type"], c.get("risk", ""), c.get("reason", ""), c["text"][:300]] for c in res["clauses"]]
    summary = res.get("summary", "")
    risks = "\n".join(f"- {r}" for r in res.get("main_risks", []))
    stats = (f"{res['usage']['calls']:.0f} LLM calls, "
             f"{res['usage']['prompt_tokens'] + res['usage']['completion_tokens']:.0f} tokens, "
             f"{res['wall_seconds']:.0f} s")
    return segments, table, f"{summary}\n\nMain risks:\n{risks}", stats


with gr.Blocks(title="Contract Review Agents") as app:
    gr.Markdown("# Multi-agent contract review\nClause Finder -> Risk Assessor -> Verifier -> Summarizer")
    with gr.Row():
        box = gr.Textbox(lines=12, label="Contract text")
        upload = gr.File(label="or upload .txt", file_types=[".txt"])
    go = gr.Button("Review")
    highlighted = gr.HighlightedText(label="Clauses in the contract (colour = risk)", color_map=COLORS)
    clauses_table = gr.Dataframe(headers=["Type", "Risk", "Reason", "Clause"], label="Findings")
    summary_box = gr.Textbox(label="Summary", lines=6)
    stats_box = gr.Textbox(label="Cost / speed")
    go.click(review, [box, upload], [highlighted, clauses_table, summary_box, stats_box])

if __name__ == "__main__":
    app.launch()
