"""Turns a multi-agent result into the short review report described in the proposal:
summary, main risks, and each key clause with its risk rating and the exact contract text."""
from typing import Dict, List

_RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def render_markdown(title: str, result: Dict) -> str:
    clauses: List[dict] = sorted(result.get("clauses", []),
                                 key=lambda c: (_RISK_ORDER.get(c.get("risk"), 3), c.get("start", 0)))
    counts = {r: sum(1 for c in clauses if c.get("risk") == r) for r in _RISK_ORDER}
    lines = [f"# Contract review: {title}", "",
             "## Summary", "", result.get("summary") or "(no summary)", ""]
    risks = result.get("main_risks") or []
    if risks:
        lines += ["## Main risks", ""] + [f"- {r}" for r in risks] + [""]
    lines += ["## Key clauses", "",
              f"{len(clauses)} clause(s) found: {counts['High']} high, {counts['Medium']} medium, "
              f"{counts['Low']} low risk.", ""]
    for c in clauses:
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
              f"{result.get('wall_seconds', 0):.0f} s. Every quote above was checked against the contract text."]
    return "\n".join(lines)
