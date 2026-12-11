"""Code-level fact checking: is a quote really in the contract? (no LLM involved)"""
from typing import Dict, List, Optional, Tuple

from . import config

try:  # optional but recommended: tolerates tiny OCR / whitespace / punctuation differences
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover
    fuzz = None

_PUNCT = {"‘": "'", "’": "'", "“": '"', "”": '"',
          "–": "-", "—": "-", " ": " "}


def normalize(text: str) -> Tuple[str, List[int]]:
    """Lower-case, unify quotes/dashes and collapse whitespace.
    Returns the normalized string and, for each of its characters, the index in `text`."""
    out: List[str] = []
    idx: List[int] = []
    prev_space = True  # also drops leading whitespace
    for i, ch in enumerate(text):
        ch = _PUNCT.get(ch, ch)
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                idx.append(i)
            prev_space = True
            continue
        prev_space = False
        for c in ch.lower():
            out.append(c)
            idx.append(i)
    return "".join(out), idx


class ContractIndex:
    """Pre-normalized contract so many quotes can be located cheaply."""

    def __init__(self, text: str):
        self.text = text
        self.norm, self.map = normalize(text)

    def locate(self, quote: str, fuzzy: bool = True) -> Optional[Tuple[int, int]]:
        """Return (start, end) character span of `quote` in the original contract, or None."""
        q, _ = normalize(quote)
        q = q.strip()
        if len(q) < config.MIN_QUOTE_CHARS:
            return None
        pos = self.norm.find(q)
        if pos >= 0:
            return self._span(pos, pos + len(q))
        if fuzzy and fuzz is not None:
            aln = fuzz.partial_ratio_alignment(q, self.norm, score_cutoff=config.FUZZY_CUTOFF)
            if aln is not None and aln.dest_end > aln.dest_start:
                return self._span(aln.dest_start, aln.dest_end)
        return None

    def _span(self, start: int, end: int) -> Tuple[int, int]:
        return self.map[start], self.map[end - 1] + 1


def _overlap(a: dict, b: dict) -> float:
    inter = min(a["end"], b["end"]) - max(a["start"], b["start"])
    shorter = min(a["end"] - a["start"], b["end"] - b["start"])
    return inter / shorter if inter > 0 and shorter > 0 else 0.0


def merge_clauses(clauses: List[dict]) -> List[dict]:
    """Merge duplicates found in overlapping chunks: same type and >=50% span overlap.
    The longer of two overlapping spans is kept (a union could grow past the annotated clause)."""
    by_type: Dict[str, List[dict]] = {}
    for c in clauses:
        by_type.setdefault(c["type"], []).append(c)
    merged: List[dict] = []
    for items in by_type.values():
        items.sort(key=lambda c: c["start"])
        cur: Optional[dict] = None
        for c in items:
            if cur is not None and _overlap(cur, c) >= 0.5:
                if c["end"] - c["start"] > cur["end"] - cur["start"]:  # keep the longer span, never the union
                    cur = dict(c)
            else:
                if cur is not None:
                    merged.append(cur)
                cur = dict(c)
        if cur is not None:
            merged.append(cur)
    merged.sort(key=lambda c: (c["start"], c["type"]))
    return merged
