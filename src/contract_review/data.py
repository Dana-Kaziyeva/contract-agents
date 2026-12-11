"""CUAD loading, gold lists, dev/test split and overlapping chunking."""
import json
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import config


@dataclass
class Chunk:
    start: int
    end: int
    text: str


def load_cuad(path: str, types: Optional[List[str]] = None) -> List[dict]:
    """Read CUAD_v1.json and return [{"title", "text", "gold": {type: [exact clause text]}}]."""
    types = list(types or config.CLAUSE_TYPES)
    wanted = {t.lower(): t for t in types}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    contracts = []
    for doc in raw["data"]:
        para = doc["paragraphs"][0]
        gold: Dict[str, List[str]] = {t: [] for t in types}
        for qa in para["qas"]:
            category = qa["id"].rsplit("__", 1)[-1].strip().lower()
            if category not in wanted or qa.get("is_impossible"):
                continue
            seen = set()
            for ans in qa["answers"]:
                text = ans["text"].strip()
                if text and text not in seen:
                    seen.add(text)
                    gold[wanted[category]].append(text)
        contracts.append({"title": doc["title"], "text": para["context"], "gold": gold})
    return contracts


def split_contracts(contracts: List[dict], n_dev: int = config.N_DEV, n_test: int = config.N_TEST,
                    seed: int = config.SEED, max_chars: Optional[int] = None,
                    n_tune: int = config.N_TUNE) -> Dict[str, List[dict]]:
    """Seeded, reproducible dev/test split. `max_chars` skips very long contracts (compute budget)."""
    pool = sorted(contracts, key=lambda c: c["title"])
    if max_chars:
        pool = [c for c in pool if len(c["text"]) <= max_chars]
    random.Random(seed).shuffle(pool)
    return {"dev": pool[:n_dev], "test": pool[n_dev:n_dev + n_test],
            "tune": pool[n_dev + n_test:n_dev + n_test + n_tune]}


def chunk_text(text: str, size: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP) -> List[Chunk]:
    """Overlapping chunks that prefer to end on a line or word boundary. Offsets index into `text`."""
    if size <= overlap:
        raise ValueError("chunk size must be larger than the overlap")
    chunks: List[Chunk] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            lo = start + int(size * 0.8)
            cut = text.rfind("\n", lo, end)
            if cut == -1:
                cut = text.rfind(" ", lo, end)
            if cut != -1:
                end = cut
        chunks.append(Chunk(start, end, text[start:end]))
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks
