"""Orchestrators: multi-agent system, single-agent baseline, and the ablation
(single agent + Verifier only). Agents exchange plain JSON-like dicts."""
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from . import agents, config
from .data import chunk_text
from .llm import LLM
from .verify import ContractIndex, merge_clauses

SYSTEMS = ("baseline", "multiagent", "ablation")


def _map(fn, items: List, workers: int) -> List:
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def _flatten(lists: List[List]) -> List:
    return [x for sub in lists for x in sub]


def _dedupe_exact(items: List[dict]) -> List[dict]:
    """Baseline-level de-duplication: identical (type, whitespace-normalized quote) only."""
    seen, out = set(), []
    for it in items:
        key = (it["type"], " ".join(it["quote"].lower().split()))
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _finish(system: str, clauses: List[dict], raw: List[dict], index: ContractIndex, llm: LLM,
            before: Dict[str, float], t0: float, n_chunks: int, extra: dict = None) -> dict:
    n_final_invented = sum(1 for c in clauses if index.locate(c["text"]) is None)
    result = {
        "system": system,
        "clauses": clauses,
        "raw_quotes": raw,
        "n_raw": len(raw),
        "n_raw_invented": sum(1 for r in raw if not r["found"]),
        "n_final": len(clauses),
        "n_final_invented": n_final_invented,
        "n_chunks": n_chunks,
        "wall_seconds": time.time() - t0,
        "usage": llm.usage_since(before),
    }
    result.update(extra or {})
    return result


def _locate_all(found: List[dict], index: ContractIndex) -> List[dict]:
    """Attach the contract span to each raw quote (`found` False if it is not in the contract)."""
    raw = []
    for f in found:
        span = index.locate(f["quote"])
        item = dict(f, found=span is not None)
        if span:
            item["start"], item["end"] = span
        raw.append(item)
    return raw


def run_multiagent(llm: LLM, text: str, workers: int = config.WORKERS) -> dict:
    t0, before = time.time(), llm.snapshot()
    index = ContractIndex(text)
    chunks = chunk_text(text)

    # 1) Clause Finder on every overlapping chunk
    jobs = [(ch, group) for ch in chunks for group in config.finder_groups()]
    found = _flatten(_map(lambda job: agents.clause_finder(llm, job[0].text, job[1]), jobs, workers))
    raw = _locate_all(found, index)

    # code check (invented quotes dropped) + merge duplicates from overlapping chunks
    located = [dict(type=r["type"], start=r["start"], end=r["end"]) for r in raw if r["found"]]
    clauses = merge_clauses(located)
    for c in clauses:
        c["text"] = text[c["start"]:c["end"]]

    # 2) Risk Assessor   3) Verifier   4) Summarizer
    agents.risk_assessor(llm, clauses, workers)
    clauses = agents.verifier(llm, text, clauses, workers)
    report = agents.summarizer(llm, clauses)
    return _finish("multiagent", clauses, raw, index, llm, before, t0, len(chunks), report)


def _baseline_clauses(llm: LLM, text: str, index: ContractIndex, workers: int):
    chunks = chunk_text(text)
    found = _flatten(_map(lambda ch: agents.single_agent(llm, ch.text), chunks, workers))
    raw = _locate_all(found, index)
    unique = _dedupe_exact(raw)
    clauses = [{"type": r["type"], "text": r["quote"], "risk": r["risk"], "reason": r["reason"],
                **({"start": r["start"], "end": r["end"]} if r["found"] else {})} for r in unique]
    return chunks, raw, clauses


def run_baseline(llm: LLM, text: str, workers: int = config.WORKERS) -> dict:
    """One agent, one prompt per chunk, no fact-checking: whatever the model says is the answer."""
    t0, before = time.time(), llm.snapshot()
    index = ContractIndex(text)
    chunks, raw, clauses = _baseline_clauses(llm, text, index, workers)
    return _finish("baseline", clauses, raw, index, llm, before, t0, len(chunks))


def run_ablation(llm: LLM, text: str, workers: int = config.WORKERS) -> dict:
    """Single agent + Verifier only: does fact-checking alone help?"""
    t0, before = time.time(), llm.snapshot()
    index = ContractIndex(text)
    chunks, raw, clauses = _baseline_clauses(llm, text, index, workers)
    checked = [c for c in clauses if "start" in c]            # code check drops invented quotes
    clauses = agents.verifier(llm, text, checked, workers)             # LLM check
    return _finish("ablation", clauses, raw, index, llm, before, t0, len(chunks))


RUNNERS = {"baseline": run_baseline, "multiagent": run_multiagent, "ablation": run_ablation}
