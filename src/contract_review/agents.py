"""The four agents (Clause Finder, Risk Assessor, Verifier, Summarizer) and the single-agent
baseline. Each agent is one focused prompt that returns structured JSON."""
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from . import config
from .llm import LLM

TYPE_LIST = "\n".join(f"- {name}: {desc}" for name, desc in config.CLAUSE_TYPES.items())
_CANON = {t.lower(): t for t in config.CLAUSE_TYPES}
RISK_LEVELS = ("Low", "Medium", "High")

FINDER_SYSTEM = f"""You are a thorough legal contract analyst. Read the contract text carefully and extract EVERY clause that matches any of the 10 types below.

Clause types to look for:
{TYPE_LIST}

Rules:
- Check each of the 10 clause types against the text before answering.
- Copy each matching clause WORD FOR WORD from the text. Never paraphrase, shorten with "...", or invent text.
- A quote should be the exact sentence(s) that express the clause.
- Use the clause type names exactly as written above.
- Only return {{"clauses": []}} if none of the 10 clause types appear anywhere in the text.

Example output format:
{{"clauses": [{{"type": "Governing Law", "quote": "This Agreement shall be governed by the laws of the State of Delaware."}}]}}

Answer with JSON only:"""

RISK_SYSTEM = """You are a legal risk analyst reviewing clauses for the party that has to sign this contract.
Rate each clause Low, Medium or High risk and give a one-sentence reason that only uses facts stated in the clause.
Answer with JSON only: {"ratings": [{"id": <number>, "risk": "Low|Medium|High", "reason": "<one sentence>"}]}"""

VERIFIER_SYSTEM = """You are a fact checker for contract review results. Be lenient: only remove clear mistakes.
For each item you get a claimed clause type, the quoted clause, a risk reason, and the surrounding contract text.
- type_ok: true if the quote is reasonably an example of the claimed type, even if it is only part of the clause, or mixed with other text. Answer false only if the quote clearly has nothing to do with the claimed type.
- reason_ok: true if the risk reason is consistent with the quote and the surrounding text. Answer false only if it states something the text contradicts or does not mention at all.
When you are unsure, answer true.
Answer with JSON only: {"checks": [{"id": <number>, "type_ok": true|false, "reason_ok": true|false}]}"""

SUMMARY_SYSTEM = """You summarize contract review findings for a non-lawyer.
Use only the clauses provided. Do not add information.
Answer with JSON only: {"summary": "<3-5 sentence summary>", "main_risks": ["<short risk>", "..."]}"""

REVISED_SUMMARY_SYSTEM = """You summarize an updated contract review for a non-lawyer.
A lawyer changed the contract. Start with what changed and how it moved the risk, then describe the contract as it is now.
Use only the clauses and changes provided. Do not add information.
Answer with JSON only: {"summary": "<3-5 sentence summary>", "main_risks": ["<short risk>", "..."]}"""

BASELINE_SYSTEM = f"""You are a careful legal contract analyst. Read the contract text, find clauses of the types below, and rate their risk.

Clause types to look for:
{TYPE_LIST}

Rules:
- Copy each clause WORD FOR WORD from the text. Never paraphrase or invent text.
- Only report clauses that are present in the given text; otherwise return an empty list.
- Use the clause type names exactly as written above.
- Rate each clause Low, Medium or High risk and give a one-sentence reason.

Answer with JSON only:
{{"clauses": [{{"type": "<clause type>", "quote": "<exact text>", "risk": "Low|Medium|High", "reason": "<one sentence>"}}]}}"""


def _items(obj, key: str) -> List[dict]:
    if isinstance(obj, dict):
        obj = obj.get(key, [])
    return [x for x in obj if isinstance(x, dict)] if isinstance(obj, list) else []


def _canon_type(value) -> str:
    return _CANON.get(str(value).strip().lower(), "")


def _risk(value) -> str:
    v = str(value).strip().capitalize()
    return v if v in RISK_LEVELS else "Medium"


def _pmap(fn, items: List, workers: int) -> List:
    """Ordered parallel map (LLM calls are I/O bound; the server batches concurrent requests)."""
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def _batches(items: List, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


# --- Agent 1 ------------------------------------------------------------------------------
def _finder_prompt(types) -> str:
    if not types or len(types) == len(config.CLAUSE_TYPES):
        return FINDER_SYSTEM
    sub = "\n".join(f"- {name}: {config.CLAUSE_TYPES[name]}" for name in types)
    return FINDER_SYSTEM.replace(TYPE_LIST, sub).replace("10 ", f"{len(types)} ")


def clause_finder(llm: LLM, chunk_text: str, types=None) -> List[Dict[str, str]]:
    """Find clauses in one chunk. `types` restricts the prompt to a subset of clause types."""
    out = llm.chat_json(_finder_prompt(types), f"Contract text:\n\"\"\"\n{chunk_text}\n\"\"\"")
    found = []
    for item in _items(out, "clauses"):
        ctype, quote = _canon_type(item.get("type")), str(item.get("quote", "")).strip()
        if ctype and quote and len(quote) <= config.MAX_QUOTE_CHARS:
            found.append({"type": ctype, "quote": quote})
    return found


# --- Agent 2 ------------------------------------------------------------------------------
def _rate_batch(llm: LLM, batch: List[dict]) -> None:
    listing = "\n\n".join(f"[{i}] Type: {c['type']}\nClause: {c['text']}" for i, c in enumerate(batch))
    out = llm.chat_json(RISK_SYSTEM, f"Clauses:\n{listing}")
    ratings = {}
    for r in _items(out, "ratings"):
        try:
            ratings[int(r.get("id"))] = r
        except (TypeError, ValueError):
            continue
    for i, c in enumerate(batch):
        r = ratings.get(i, {})
        c["risk"] = _risk(r.get("risk"))
        c["reason"] = str(r.get("reason", "")).strip()


def risk_assessor(llm: LLM, clauses: List[dict], workers: int = config.WORKERS) -> List[dict]:
    """Adds `risk` and `reason` to each clause (in place) and returns the list."""
    _pmap(lambda batch: _rate_batch(llm, batch), list(_batches(clauses, config.RISK_BATCH)), workers)
    return clauses


# --- Agent 3 ------------------------------------------------------------------------------
def _verify_batch(llm: LLM, contract: str, batch: List[dict]) -> List[dict]:
    blocks = []
    for i, c in enumerate(batch):
        lo = max(0, c["start"] - config.VERIFY_CONTEXT)
        hi = min(len(contract), c["end"] + config.VERIFY_CONTEXT)
        blocks.append(f"[{i}] Claimed type: {c['type']}\nQuote: {c['text'][:config.MAX_QUOTE_CHARS]}\n"
                      f"Risk reason: {c.get('reason', '')}\nSurrounding contract text: {contract[lo:hi]}")
    out = llm.chat_json(VERIFIER_SYSTEM, "\n\n".join(blocks))
    checks = {}
    for r in _items(out, "checks"):
        try:
            checks[int(r.get("id"))] = r
        except (TypeError, ValueError):
            continue
    kept = []
    for i, c in enumerate(batch):
        r = checks.get(i)
        if r is None:  # no verdict: keep (do not lose recall because of a formatting problem)
            c["type_verified"], c["reason_verified"] = None, None
            kept.append(c)
            continue
        if r.get("type_ok") is False:
            continue
        c["type_verified"] = True
        c["reason_verified"] = r.get("reason_ok") is not False
        kept.append(c)
    return kept


def verifier(llm: LLM, contract: str, clauses: List[dict], workers: int = config.WORKERS) -> List[dict]:
    """LLM fact check. Drops clauses whose type is not supported; flags unsupported reasons.
    Clauses need `start`/`end` so the surrounding contract text can be shown."""
    batches = list(_batches(clauses, config.VERIFY_BATCH))
    kept_per_batch = _pmap(lambda batch: _verify_batch(llm, contract, batch), batches, workers)
    return [c for kept in kept_per_batch for c in kept]


# --- Agent 4 ------------------------------------------------------------------------------
def summarizer(llm: LLM, clauses: List[dict], changes: List[dict] = None) -> Dict[str, object]:
    if not clauses:
        return {"summary": "No key clauses of the selected types were found.", "main_risks": []}
    listing = "\n".join(f"- {c['type']} (risk {c.get('risk', '?')}): {c['text'][:600]}" for c in clauses)
    if changes:
        edits = "\n".join(f"- {ch['action']} {ch['type']}: risk {ch.get('old_risk') or 'none'} -> "
                          f"{ch.get('new_risk') or 'none'}. {ch.get('note', '')}" for ch in changes)
        out = llm.chat_json(REVISED_SUMMARY_SYSTEM,
                            f"Clauses after the lawyer's changes:\n{listing}\n\nChanges made by the lawyer:\n{edits}")
    else:
        out = llm.chat_json(SUMMARY_SYSTEM, f"Verified clauses:\n{listing}")
    risks = out.get("main_risks", []) if isinstance(out, dict) else []
    return {"summary": str(out.get("summary", "")).strip() if isinstance(out, dict) else "",
            "main_risks": [str(r) for r in risks] if isinstance(risks, list) else []}


# --- Single-agent baseline ----------------------------------------------------------------
def single_agent(llm: LLM, chunk_text: str) -> List[Dict[str, str]]:
    out = llm.chat_json(BASELINE_SYSTEM, f"Contract text:\n\"\"\"\n{chunk_text}\n\"\"\"")
    found = []
    for item in _items(out, "clauses"):
        ctype, quote = _canon_type(item.get("type")), str(item.get("quote", "")).strip()
        if ctype and quote and len(quote) <= config.MAX_QUOTE_CHARS:
            found.append({"type": ctype, "quote": quote, "risk": _risk(item.get("risk")),
                          "reason": str(item.get("reason", "")).strip()})
    return found
