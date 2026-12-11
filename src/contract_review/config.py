"""Central configuration. Everything can be overridden with environment variables so that
teammates on Colab, Ollama or a local vLLM server can use the same code unchanged."""
import os

# --- LLM (open-source model served locally through an OpenAI-compatible endpoint) ---------
# vLLM default: http://localhost:8000/v1   |   Ollama: http://localhost:11434/v1
API_BASE = os.environ.get("LLM_API_BASE", "http://localhost:8000/v1")
MODEL_NAME = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct-AWQ")
TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", "1500"))
JSON_MODE = os.environ.get("LLM_JSON_MODE", "1") == "1"
REQUEST_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "300"))
WORKERS = int(os.environ.get("LLM_WORKERS", "8"))  # parallel requests (vLLM batches them)
CACHE_DIR = os.environ.get("LLM_CACHE_DIR", "results/llm_cache")

# --- Chunking (characters; roughly 4 characters per token) --------------------------------
CHUNK_CHARS = int(os.environ.get("CHUNK_CHARS", "9000"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "1200"))

# Clause Finder: number of prompts per chunk; the clause types are split between them (1 = a single prompt).
# More groups (e.g. 2) usually find more clauses with a small model, at the price of more LLM calls.
FINDER_GROUPS = int(os.environ.get("FINDER_GROUPS", "1"))

# --- Verification --------------------------------------------------------------------------
FUZZY_CUTOFF = 90        # rapidfuzz partial-ratio needed to accept a near-verbatim quote
MIN_QUOTE_CHARS = 15     # shorter "quotes" are ignored
VERIFY_CONTEXT = 400     # characters of surrounding contract text shown to the Verifier
VERIFY_BATCH = 5
RISK_BATCH = 12
MAX_QUOTE_CHARS = 2500   # longer quotes are not clause text, they are chunk dumps

# --- Evaluation ----------------------------------------------------------------------------
JACCARD_THRESHOLD = 0.5  # same match rule as the CUAD paper
SEED = 42
N_DEV = 10
N_TEST = 100
N_TUNE = 30   # extra contracts (outside dev and test) used to tune prompts without touching test

# ~10 CUAD categories used in this project (names as in CUAD_v1.json) with short descriptions
CLAUSE_TYPES = {
    "Termination For Convenience": "A party may terminate the agreement without cause, e.g. by giving notice.",
    "Renewal Term": "How long the agreement renews for, automatic renewal, or notice needed to stop renewal.",
    "Cap On Liability": "A limit or cap on a party's liability (an amount or a formula).",
    "Uncapped Liability": "A party's liability is explicitly unlimited or excluded from a cap for some matters.",
    "Governing Law": "Which jurisdiction's law governs the agreement.",
    "Non-Compete": "A party is restricted from competing with the other party.",
    "Exclusivity": "Exclusive dealing or exclusive rights, or a duty to deal only with the other party.",
    "Anti-Assignment": "Assignment or transfer of the agreement needs consent or is restricted.",
    "Change Of Control": "Rights, consent or termination triggered by a merger, acquisition or change of control.",
    "Audit Rights": "A party may audit or inspect the other party's books and records.",
}


def finder_groups():
    """Clause type names split into FINDER_GROUPS interleaved groups."""
    names = list(CLAUSE_TYPES)
    n = max(1, min(FINDER_GROUPS, len(names)))
    return [names[i::n] for i in range(n)]
