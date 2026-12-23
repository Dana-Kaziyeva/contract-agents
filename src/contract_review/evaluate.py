"""Command line entry point.

  python -m contract_review.evaluate run   --data data/CUAD_v1/CUAD_v1.json --systems baseline multiagent ablation
  python -m contract_review.evaluate score --data data/CUAD_v1/CUAD_v1.json
  python -m contract_review.evaluate risk-sample --n 30
  python -m contract_review.evaluate revise --review reports/x.json --notes "We changed ..."

`run` checkpoints one JSON file per contract and system, so it can be stopped and resumed,
and several teammates can split the work by running different systems or --offset/--limit slices
against the same shared results folder.
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Dict, List

from . import config
from .data import load_cuad, split_contracts
from .llm import LLM
from .metrics import contract_counts, prf, score_system
from .pipeline import RUNNERS, SYSTEMS


def _safe(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", title)[:150]


def _result_path(out: Path, system: str, title: str) -> Path:
    return out / system / (_safe(title) + ".json")


def _get_split(args) -> List[dict]:
    contracts = load_cuad(args.data)
    split = split_contracts(contracts, n_dev=args.n_dev, n_test=args.n_test, seed=args.seed,
                            max_chars=args.max_chars)
    chosen = split[args.split]
    end = args.offset + args.limit if args.limit else None
    return chosen[args.offset:end]


def cmd_run(args) -> None:
    out = Path(args.out)
    llm = LLM()
    contracts = _get_split(args)
    for system in args.systems:
        runner = RUNNERS[system]
        for i, c in enumerate(contracts, 1):
            path = _result_path(out, system, c["title"])
            if path.exists():
                continue
            print(f"[{system}] {i}/{len(contracts)} {c['title'][:70]} ({len(c['text'])} chars)", flush=True)
            try:
                res = runner(llm, c["text"])
            except Exception as err:  # keep going; a failed contract is simply rerun next time
                print("  failed:", err, flush=True)
                continue
            res["title"] = c["title"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1), encoding="utf-8")


def _load_results(out: Path, system: str, titles: List[str]) -> List[dict]:
    results = []
    for t in titles:
        p = _result_path(out, system, t)
        if p.exists():
            results.append(json.loads(p.read_text(encoding="utf-8")))
    return results


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def cmd_score(args) -> None:
    out = Path(args.out)
    contracts = _get_split(args)
    gold = {c["title"]: c["gold"] for c in contracts}
    titles = list(gold)

    scores: Dict[str, dict] = {}
    for system in SYSTEMS:
        results = _load_results(out, system, titles)
        if results:
            scores[system] = score_system(results, gold)
    if not scores:
        print("No results found. Run the `run` command first.")
        return
    (out / "metrics.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")

    lines = ["# Results", "",
             "| System | Contracts | Precision | Recall | F1 | Invented (raw) | Invented (final) | "
             "LLM calls / contract | Tokens / contract | Seconds / contract |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s, m in scores.items():
        o, c = m["overall"], m["per_contract"]
        lines.append(f"| {s} | {m['n_contracts']} | {_fmt(o['precision'])} | {_fmt(o['recall'])} | "
                     f"{_fmt(o['f1'])} | {_fmt(m['invented_rate_raw'])} | {_fmt(m['invented_rate_final'])} | "
                     f"{c['calls']:.1f} | {c['tokens']:.0f} | {c['wall_seconds']:.1f} |")

    lines += ["", "## F1 per clause type", "", "| Clause type | " + " | ".join(scores) + " |",
              "|---|" + "---|" * len(scores)]
    for t in config.CLAUSE_TYPES:
        row = " | ".join(_fmt(m["per_type"].get(t, {}).get("f1", 0.0)) for m in scores.values())
        lines.append(f"| {t} | {row} |")

    if "baseline" in scores and "multiagent" in scores:
        b, m = scores["baseline"], scores["multiagent"]
        ok = (m["overall"]["f1"] > b["overall"]["f1"]
              and m["invented_rate_final"] < b["invented_rate_final"])
        lines += ["", f"Success criterion (multi-agent beats baseline on both F1 and invented-text rate): "
                      f"**{'MET' if ok else 'NOT MET'}**",
                  "", "Note: `Invented (raw)` is the share of quotes the first agent produced that are not in the "
                      "contract; `Invented (final)` is measured on the clauses in the final report."]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    _plots(scores, out)


def _plots(scores: Dict[str, dict], out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    types = list(config.CLAUSE_TYPES)
    width = 0.8 / len(scores)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for k, (s, m) in enumerate(scores.items()):
        xs = [i + k * width for i in range(len(types))]
        ax.bar(xs, [m["per_type"].get(t, {}).get("f1", 0.0) for t in types], width, label=s)
    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(types))])
    ax.set_xticklabels(types, rotation=35, ha="right")
    ax.set_ylabel("F1 (Jaccard >= 0.5)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "f1_per_type.png", dpi=150)
    plt.close(fig)


def cmd_risk_sample(args) -> None:
    """Export a random sample of multi-agent clauses to CSV for manual risk-rating review."""
    out = Path(args.out)
    rows = []
    for p in sorted((out / "multiagent").glob("*.json")):
        res = json.loads(p.read_text(encoding="utf-8"))
        for c in res["clauses"]:
            rows.append({"contract": res["title"], "type": c["type"], "clause": c["text"][:1500],
                         "model_risk": c.get("risk", ""), "model_reason": c.get("reason", ""),
                         "human_risk": "", "agree (y/n)": ""})
    random.Random(config.SEED).shuffle(rows)
    rows = rows[:args.n]
    path = out / "risk_sample.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["contract", "type", "clause", "model_risk",
                                               "model_reason", "human_risk", "agree (y/n)"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}; fill in human_risk and agree, then compute agreement")


def cmd_review(args) -> None:
    """The product: review one contract (.txt) and write a short report (Markdown + JSON),
    or render reports for already computed multi-agent results with --from-results."""
    from .pipeline import run_multiagent
    from .report import render_markdown
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.from_results:
        paths = sorted((Path(args.from_results) / "multiagent").glob("*.json"))[:args.n]
        for p in paths:
            res = json.loads(p.read_text(encoding="utf-8"))
            (out / (p.stem + ".md")).write_text(render_markdown(res["title"], res), encoding="utf-8")
        print(f"wrote {len(paths)} reports to {out}")
        return
    path = Path(args.file)
    text = path.read_text(encoding="utf-8", errors="ignore")
    res = run_multiagent(LLM(), text)
    (out / (path.stem + ".json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
    report = render_markdown(path.stem, res)
    (out / (path.stem + ".md")).write_text(report, encoding="utf-8")
    print(report)


def cmd_revise(args) -> None:
    from .report import render_markdown
    from .revision import base_stem, revise
    review_path = Path(args.review)
    review = json.loads(review_path.read_text(encoding="utf-8"))
    notes = Path(args.notes_file).read_text(encoding="utf-8") if args.notes_file else (args.notes or "")
    if not notes.strip():
        raise SystemExit("Give the lawyer's notes with --notes or --notes-file.")
    res = revise(LLM(), review, notes)
    out = Path(args.out) if args.out else review_path.parent
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{base_stem(review_path.stem)}_v{res['version']}"
    (out / (stem + ".json")).write_text(json.dumps(res, indent=1), encoding="utf-8")
    report = render_markdown(base_stem(review_path.stem), res)
    (out / (stem + ".md")).write_text(report, encoding="utf-8")
    print(report)


def cmd_funnel(args) -> None:
    """Where is recall lost? Compares what the first agent found (raw quotes) with the final report."""
    out = Path(args.out)
    contracts = _get_split(args)
    gold = {c["title"]: c["gold"] for c in contracts}
    keys = ("n_pred", "n_pred_ok", "n_gold", "n_gold_ok")
    rows = []
    per_type: Dict[str, Dict[str, Dict[str, int]]] = {}
    for system in SYSTEMS:
        results = _load_results(out, system, list(gold))
        for stage in ("first agent (raw quotes)", "final report"):
            tot = {k: 0 for k in keys}
            for res in results:
                clauses = ([{"type": r["type"], "text": r["quote"]} for r in res["raw_quotes"]]
                           if stage.startswith("first") else res["clauses"])
                for ctype, c in contract_counts(clauses, gold[res["title"]]).items():
                    for k in keys:
                        tot[k] += c[k]
                    agg = per_type.setdefault(system, {}).setdefault(stage, {}).setdefault(ctype, 0)
                    per_type[system][stage][ctype] = agg + c["n_gold_ok"]
            if results:
                m = prf(**tot)
                rows.append((system, stage, len(results), m))
    lines = ["| System | Stage | Contracts | Predictions | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|"]
    for system, stage, n, m in rows:
        lines.append(f"| {system} | {stage} | {n} | {m['n_pred']} | {_fmt(m['precision'])} | "
                     f"{_fmt(m['recall'])} | {_fmt(m['f1'])} |")
    n_gold_by_type = {t: sum(len(g[t]) for g in gold.values()) for t in config.CLAUSE_TYPES}
    if "multiagent" in per_type:
        lines += ["", "Recall per clause type (multi-agent): gold clauses matched by the first agent vs the final report", "",
                  "| Clause type | gold | first agent | final report |", "|---|---|---|---|"]
        for t in config.CLAUSE_TYPES:
            g = max(n_gold_by_type[t], 1)
            a = per_type["multiagent"]["first agent (raw quotes)"].get(t, 0) / g
            b = per_type["multiagent"]["final report"].get(t, 0) / g
            lines.append(f"| {t} | {n_gold_by_type[t]} | {_fmt(a)} | {_fmt(b)} |")
    print("\n".join(lines))


def cmd_debug(args) -> None:
    """Print the raw model answers of the Clause Finder and the single-agent prompt on the first chunks."""
    from . import agents
    from .data import chunk_text
    llm = LLM()
    contract = _get_split(args)[0]
    print("contract:", contract["title"], "| gold counts:",
          {t: len(g) for t, g in contract["gold"].items() if g})
    for ch in chunk_text(contract["text"])[:args.chunks]:
        user = f"Contract text:\n\"\"\"\n{ch.text}\n\"\"\""
        for name, system in (("FINDER", agents.FINDER_SYSTEM), ("BASELINE", agents.BASELINE_SYSTEM)):
            print(f"\n===== {name} | chunk {ch.start}-{ch.end} =====")
            print(llm.chat(system, user)[:1500])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data", default="data/CUAD_v1/CUAD_v1.json")
        p.add_argument("--out", default="results")
        p.add_argument("--split", choices=["dev", "test", "tune"], default="test")
        p.add_argument("--n-dev", type=int, default=config.N_DEV)
        p.add_argument("--n-test", type=int, default=config.N_TEST)
        p.add_argument("--seed", type=int, default=config.SEED)
        p.add_argument("--max-chars", type=int, default=None, help="skip contracts longer than this")
        p.add_argument("--offset", type=int, default=0)
        p.add_argument("--limit", type=int, default=0, help="0 = all")

    p_run = sub.add_parser("run", help="run systems on the split (resumable)")
    common(p_run)
    p_run.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    p_run.set_defaults(fn=cmd_run)

    p_score = sub.add_parser("score", help="compute metrics, summary.md and plots")
    common(p_score)
    p_score.set_defaults(fn=cmd_score)

    p_rev = sub.add_parser("review", help="review one contract and write a short report")
    p_rev.add_argument("--file", help="contract as a .txt file")
    p_rev.add_argument("--from-results", help="results folder: render reports from saved multi-agent results")
    p_rev.add_argument("--n", type=int, default=5, help="how many saved results to render")
    p_rev.add_argument("--out", default="reports")
    p_rev.set_defaults(fn=cmd_review)

    p_revise = sub.add_parser("revise", help="update a review with the lawyer's notes (agent 5)")
    p_revise.add_argument("--review", required=True, help="review JSON written by the review command")
    p_revise.add_argument("--notes", help="the lawyer's notes as text")
    p_revise.add_argument("--notes-file", help="the lawyer's notes as a .txt file")
    p_revise.add_argument("--out", default=None, help="folder for the new report (default: next to the review)")
    p_revise.set_defaults(fn=cmd_revise)

    p_fun = sub.add_parser("funnel", help="where is recall lost: first agent vs final report")
    common(p_fun)
    p_fun.set_defaults(fn=cmd_funnel)

    p_dbg = sub.add_parser("debug", help="show raw model answers for the first chunks")
    common(p_dbg)
    p_dbg.add_argument("--chunks", type=int, default=3)
    p_dbg.set_defaults(fn=cmd_debug)

    p_risk = sub.add_parser("risk-sample", help="export clauses for manual risk review")
    p_risk.add_argument("--out", default="results")
    p_risk.add_argument("--n", type=int, default=30)
    p_risk.set_defaults(fn=cmd_risk_sample)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
