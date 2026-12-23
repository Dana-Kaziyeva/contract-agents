# contract-agents

Multi-agent LLM system for legal contract review on the CUAD dataset (SIS project).

Four agents, each with one job, orchestrated by plain Python passing JSON:

1. **Clause Finder** - finds ~10 clause types per overlapping chunk and quotes them word for word.
2. **Risk Assessor** - rates each clause Low / Medium / High with a reason.
3. **Verifier** - checks quotes and reasons against the contract (code string matching first, then an LLM check).
4. **Summarizer** - short summary and main risks.
5. **Revision Agent** - works with a lawyer after the review: reads the lawyer's notes about what was changed in
   the contract, updates the clause list, re-rates only the changed clauses (reuses the Risk Assessor) and writes a
   new summary (reuses the Summarizer) that says what changed and how the risk moved.

Compared with a **single-agent baseline** (same model, same chunks, one prompt) and an **ablation**
(single agent + Verifier only). Only open-source models are used: an open-weights LLM served locally
through an OpenAI-compatible endpoint (vLLM on a Colab GPU, or Ollama locally). No hosted APIs.

## Layout
```
src/contract_review/  config.py  data.py  llm.py  agents.py  verify.py  pipeline.py  metrics.py  evaluate.py
notebooks/colab_run.ipynb   Colab runner (GPU, vLLM, shared Drive cache)
demo/app.py                 Gradio demo
tests/test_core.py          unit tests (no LLM needed)
```

## Product: contract review report
`python -m contract_review.evaluate review --file contract.txt` runs the four agents and writes a short
report (`reports/<name>.md` and `.json`): summary, main risks, and every key clause with its risk rating and
exact contract text. `--from-results results` renders reports from saved multi-agent results without any LLM.
`python -m contract_review.evaluate revise --review reports/contract.json --notes "We changed ..."` is the lawyer
loop: it writes `reports/contract_v2.md` / `.json`. Run it again on `contract_v2.json` for a third round.
Clauses changed by the lawyer are marked as such in the report: they come from the notes, not from the contract,
so the string check does not apply to them. There is no CUAD evaluation for this step (CUAD has no amendments).
The single-agent baseline and the ablation exist only to evaluate the product, as planned in the proposal.

## Metrics
- Clause finding: precision / recall / F1, match = word Jaccard >= 0.5 (CUAD paper rule), micro-averaged and per type.
- Invented-text rate: share of quotes not found in the contract. `raw` = what the first agent produced,
  `final` = what is in the final report (the multi-agent code check removes invented quotes, so `final` is 0 by design;
  `raw` shows what the Verifier prevents). Near-verbatim quotes (fuzzy score >= 90) count as found.
- Cost and speed: LLM calls, tokens, seconds per contract (cached calls still report their original cost).
- Success = multi-agent beats the baseline on both F1 and invented-text rate (`results/summary.md`).
- CUAD has no risk labels: `risk-sample` exports a CSV for manual rating of ~30 clauses.

## Run (Colab, recommended for the group)
1. Everyone opens `notebooks/colab_run.ipynb` in Colab (GPU runtime), sets `REPO_URL`, mounts the shared Drive folder.
2. The notebook downloads CUAD to the shared folder, starts vLLM with `Qwen2.5-7B-Instruct-AWQ`, runs tests and the pipeline.
3. Results are checkpointed per contract in the shared folder; split work with `--systems`, `--offset`, `--limit`.

## Run (local)
```bash
pip install -r requirements.txt
# serve any open model with an OpenAI-compatible API, e.g. Ollama:
#   ollama pull qwen2.5:7b-instruct
export LLM_API_BASE=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b-instruct
export PYTHONPATH=src
python -m pytest -q tests
python -m contract_review.evaluate run   --data data/CUAD_v1/CUAD_v1.json --split test
python -m contract_review.evaluate score --data data/CUAD_v1/CUAD_v1.json --split test
python demo/app.py
```
Data: download `CUAD_v1.zip` (CC BY 4.0, https://zenodo.org/records/4595826) into `data/` (git-ignored).

## Scoring without a GPU
All LLM responses are cached on disk (`results/llm_cache`, in Drive on Colab). With that folder copied to a local
machine, `run` and `score` replay everything from the cache without a model server, as long as prompts, model
name and settings are unchanged. New or changed prompts need a GPU (CPU-only inference of a 7B model is far too slow).

## Notes
- Prompts were meant to be tuned on the `dev` split only; the `test` split is seeded and fixed.
- Reference only (not a like-for-like comparison): CUAD DeBERTa-xlarge, 47.8% AUPR, 44.0% precision at 80% recall.
- All settings can be overridden by environment variables (see `config.py`).
