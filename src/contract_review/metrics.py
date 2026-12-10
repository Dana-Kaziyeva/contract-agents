"""Clause-finding metrics: word-level Jaccard >= 0.5 match (same rule as the CUAD paper),
precision / recall / F1, invented-text rate, and cost / speed."""
import re
from typing import Dict, List

from . import config


def words(text: str) -> set:
    return set(re.findall(r"\w+", text.lower()))


def jaccard(a: str, b: str) -> float:
    wa, wb = words(a), words(b)
    if not wa and not wb:
        return 1.0
    return len(wa & wb) / len(wa | wb)


def _matches(text: str, others: List[str], thr: float) -> bool:
    return any(jaccard(text, o) >= thr for o in others)


def contract_counts(clauses: List[dict], gold: Dict[str, List[str]],
                    thr: float = config.JACCARD_THRESHOLD) -> Dict[str, Dict[str, int]]:
    """Per clause type: n_pred, n_pred_ok (predictions matching a gold span),
    n_gold, n_gold_ok (gold spans matched by a prediction)."""
    counts = {}
    for ctype, gold_texts in gold.items():
        preds = [c["text"] for c in clauses if c["type"] == ctype]
        counts[ctype] = {
            "n_pred": len(preds),
            "n_pred_ok": sum(_matches(p, gold_texts, thr) for p in preds),
            "n_gold": len(gold_texts),
            "n_gold_ok": sum(_matches(g, preds, thr) for g in gold_texts),
        }
    return counts


def prf(n_pred: int, n_pred_ok: int, n_gold: int, n_gold_ok: int) -> Dict[str, float]:
    p = n_pred_ok / n_pred if n_pred else 0.0
    r = n_gold_ok / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1,
            "n_pred": n_pred, "n_gold": n_gold}


def score_system(results: List[dict], gold_by_title: Dict[str, Dict[str, List[str]]]) -> dict:
    """Aggregate per-contract results of one system into micro-averaged metrics."""
    per_type: Dict[str, Dict[str, int]] = {}
    totals = {"n_pred": 0, "n_pred_ok": 0, "n_gold": 0, "n_gold_ok": 0}
    inv = {"n_raw": 0, "n_raw_invented": 0, "n_final": 0, "n_final_invented": 0}
    cost = {"calls": 0.0, "tokens": 0.0, "llm_seconds": 0.0, "wall_seconds": 0.0}

    for res in results:
        counts = contract_counts(res["clauses"], gold_by_title[res["title"]])
        for ctype, c in counts.items():
            agg = per_type.setdefault(ctype, {k: 0 for k in totals})
            for k, v in c.items():
                agg[k] += v
                totals[k] += v
        for k in inv:
            inv[k] += res[k]
        u = res["usage"]
        cost["calls"] += u["calls"]
        cost["tokens"] += u["prompt_tokens"] + u["completion_tokens"]
        cost["llm_seconds"] += u["llm_seconds"]
        cost["wall_seconds"] += res["wall_seconds"]

    n = max(len(results), 1)
    return {
        "n_contracts": len(results),
        "overall": prf(**totals),
        "per_type": {t: prf(**c) for t, c in per_type.items()},
        "invented_rate_raw": inv["n_raw_invented"] / inv["n_raw"] if inv["n_raw"] else 0.0,
        "invented_rate_final": inv["n_final_invented"] / inv["n_final"] if inv["n_final"] else 0.0,
        "per_contract": {k: v / n for k, v in cost.items()},
    }
