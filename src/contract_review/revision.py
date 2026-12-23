import copy
import re
import time
from typing import Dict, List

from . import agents, config
from .llm import LLM

OTHER = "Other"

REVISION_SYSTEM = f"""You update a contract review after a lawyer changed the contract.
You get the current list of clauses, each with an id, and the lawyer's notes about the changes.
For every change the notes describe, return one action:
- "modify": an existing clause was changed. Give its id and the new clause text.
- "remove": an existing clause was deleted from the contract. Give its id.
- "add": a new clause was added. Give its type and its text.
Allowed types: {", ".join(config.CLAUSE_TYPES)}, {OTHER}.
Rules:
- Use only what the notes say. Never invent changes.
- If the notes give the exact new wording, copy it. Otherwise write one plain sentence that states the new rule.
- Do not return actions for clauses the notes do not mention.
- "note" is a few words saying what the lawyer changed.
Answer with JSON only:
{{"changes": [{{"action": "modify|remove|add", "id": <number or null>, "type": "<clause type>", "text": "<new clause text>", "note": "<short>"}}]}}"""


def _listing(clauses: List[dict]) -> str:
    return "\n\n".join(f"[{i}] Type: {c['type']} (risk {c.get('risk', '?')})\nClause: {c['text'][:800]}"
                       for i, c in enumerate(clauses))


def _type(value) -> str:
    v = str(value or "").strip()
    return agents._canon_type(v) or OTHER


def _id(value, n: int):
    try:
        i = int(value)
    except (TypeError, ValueError):
        return None
    return i if 0 <= i < n else None


def revision_agent(llm: LLM, clauses: List[dict], notes: str) -> List[dict]:
    user = f"Current clauses:\n{_listing(clauses) or '(none)'}\n\nLawyer's notes:\n\"\"\"\n{notes.strip()}\n\"\"\""
    out = llm.chat_json(REVISION_SYSTEM, user)
    actions, used = [], set()
    for item in agents._items(out, "changes"):
        action = str(item.get("action", "")).strip().lower()
        text = str(item.get("text") or "").strip()
        note = str(item.get("note") or "").strip()
        if action in ("modify", "remove"):
            i = _id(item.get("id"), len(clauses))
            if i is None or i in used or (action == "modify" and not text):
                continue
            used.add(i)
            actions.append({"action": action, "id": i, "text": text, "note": note})
        elif action == "add" and text:
            actions.append({"action": "add", "type": _type(item.get("type")), "text": text, "note": note})
    return actions


def apply_changes(clauses: List[dict], actions: List[dict]):
    by_id = {a["id"]: a for a in actions if "id" in a}
    updated, to_rate, changes = [], [], []
    for i, c in enumerate(clauses):
        a = by_id.get(i)
        if a is None:
            updated.append(c)
            continue
        change = {"action": a["action"], "type": c["type"], "note": a["note"],
                  "old_text": c["text"], "old_risk": c.get("risk", "")}
        if a["action"] == "remove":
            change["new_risk"] = "removed"
        else:
            new = {"type": c["type"], "text": a["text"], "source": "lawyer"}
            updated.append(new)
            to_rate.append(new)
            change["new_text"], change["clause"] = a["text"], new
        changes.append(change)
    for a in actions:
        if a["action"] == "add":
            new = {"type": a["type"], "text": a["text"], "source": "lawyer"}
            updated.append(new)
            to_rate.append(new)
            changes.append({"action": "add", "type": a["type"], "note": a["note"], "old_text": "",
                            "old_risk": "", "new_text": a["text"], "clause": new})
    return updated, to_rate, changes


def revise(llm: LLM, review: Dict, notes: str, workers: int = config.WORKERS) -> Dict:
    t0, before = time.time(), llm.snapshot()
    clauses = copy.deepcopy(review.get("clauses", []))
    actions = revision_agent(llm, clauses, notes)
    updated, to_rate, changes = apply_changes(clauses, actions)
    if to_rate:
        agents.risk_assessor(llm, to_rate, workers)
    for ch in changes:
        clause = ch.pop("clause", None)
        if clause is not None:
            ch["new_risk"] = clause.get("risk", "")
    if changes:
        report = agents.summarizer(llm, updated, changes)
    else:
        report = {"summary": review.get("summary", ""), "main_risks": review.get("main_risks", [])}
    result = {k: v for k, v in review.items() if k not in ("raw_quotes",)}
    result.update(report)
    result.update({
        "clauses": updated,
        "version": review.get("version", 1) + 1,
        "notes": notes.strip(),
        "changes": changes,
        "previous_summary": review.get("summary", ""),
        "previous_counts": risk_counts(review.get("clauses", [])),
        "history": review.get("history", []) + [{"version": review.get("version", 1),
                                                 "summary": review.get("summary", ""),
                                                 "notes": review.get("notes", "")}],
        "usage": llm.usage_since(before),
        "wall_seconds": time.time() - t0,
    })
    return result


def risk_counts(clauses: List[dict]) -> Dict[str, int]:
    return {r: sum(1 for c in clauses if c.get("risk") == r) for r in agents.RISK_LEVELS[::-1]}


def base_stem(stem: str) -> str:
    return re.sub(r"_v\d+$", "", stem)
