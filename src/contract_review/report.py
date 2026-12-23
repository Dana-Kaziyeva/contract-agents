"""Turns a multi-agent result into the short review report described in the proposal:
summary, main risks, and each key clause with its risk rating and the exact contract text."""
from typing import Dict, List

_RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def render_markdown(title: str, result: Dict) -> str:
    clauses: List[dict] = sorted(result.get("clauses", []),
                                 key=lambda c: (_RISK_ORDER.get(c.get("risk"), 3), c.get("start", 0)))
    counts = {r: sum(1 for c in clauses if c.get("risk") == r) for r in _RISK_ORDER}
    version = result.get("version", 1)
    heading = f"# Contract review: {title}" + (f" (version {version})" if version > 1 else "")
    lines = [heading, "", "## Summary", "", result.get("summary") or "(no summary)", ""]
    changes = result.get("changes")
    if changes is not None:
        lines += _changes_section(result, counts)
    risks = result.get("main_risks") or []
    if risks:
        lines += ["## Main risks", ""] + [f"- {r}" for r in risks] + [""]
    lines += ["## Key clauses", "",
              f"{len(clauses)} clause(s) found: {counts['High']} high, {counts['Medium']} medium, "
              f"{counts['Low']} low risk.", ""]
    for c in clauses:
        if c.get("source") == "lawyer":
            where = "changed by the lawyer"
        else:
            where = f"characters {c['start']}-{c['end']}" if "start" in c else "position unknown"
        flag = "" if c.get("reason_verified", True) is not False else " (risk reason not confirmed by the Verifier)"
        lines += [f"### {c['type']} - {c.get('risk', '?')} risk",
                  f"*Why:* {c.get('reason') or 'n/a'}{flag}",
                  f"*Location:* {where}", "",
                  "> " + c["text"].strip().replace("\n", "\n> "), ""]
    usage = result.get("usage", {})
    lines += ["---",
              f"{usage.get('calls', 0):.0f} LLM calls, "
              f"{usage.get('prompt_tokens', 0) + usage.get('completion_tokens', 0):.0f} tokens, "
              f"{result.get('wall_seconds', 0):.0f} s. " + _footer(clauses)]
    return "\n".join(lines)


def _footer(clauses: List[dict]) -> str:
    if any(c.get("source") == "lawyer" for c in clauses):
        return ("Quotes from the contract were checked against the contract text; "
                "clauses marked 'changed by the lawyer' come from the lawyer's notes.")
    return "Every quote above was checked against the contract text."


def _changes_section(result: Dict, counts: Dict[str, int]) -> List[str]:
    changes = result.get("changes") or []
    lines = [f"## Lawyer's changes (version {result.get('version', 2)})", ""]
    if result.get("notes"):
        lines += ["*Notes:* " + result["notes"].replace("\n", " "), ""]
    if not changes:
        return lines + ["No change from the notes could be matched to the review; the summary is unchanged.", ""]
    lines += ["| Change | Clause type | Risk before | Risk after | What changed |", "|---|---|---|---|---|"]
    for ch in changes:
        lines.append(f"| {ch['action']} | {ch['type']} | {ch.get('old_risk') or '-'} | "
                     f"{ch.get('new_risk') or '-'} | {ch.get('note', '')} |")
    prev = result.get("previous_counts") or {}
    if prev:
        lines += ["", "Risk counts before -> after: " + ", ".join(
            f"{r} {prev.get(r, 0)} -> {counts.get(r, 0)}" for r in ("High", "Medium", "Low"))]
    if result.get("previous_summary"):
        lines += ["", "*Previous summary:* " + result["previous_summary"]]
    return lines + [""]
