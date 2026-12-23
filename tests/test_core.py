import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from contract_review import config  # noqa: E402
from contract_review.data import chunk_text  # noqa: E402
from contract_review.llm import parse_json  # noqa: E402
from contract_review.metrics import contract_counts, jaccard, prf  # noqa: E402
from contract_review.verify import ContractIndex, merge_clauses  # noqa: E402

CONTRACT = ("This Agreement is made today.\n"
            "Either party may end this Agreement with 30 days' written notice.\n"
            "This Agreement shall be governed by the laws of the State of New York.\n") * 40


def test_chunk_offsets_round_trip_and_overlap():
    chunks = chunk_text(CONTRACT, size=500, overlap=100)
    assert chunks[0].start == 0 and chunks[-1].end == len(CONTRACT)
    for ch in chunks:
        assert CONTRACT[ch.start:ch.end] == ch.text
    for a, b in zip(chunks, chunks[1:]):
        assert b.start < a.end  # overlap


def test_jaccard():
    assert jaccard("a b c d", "a b c d") == 1.0
    assert jaccard("a b", "c d") == 0.0
    assert abs(jaccard("a b c", "a b d") - 0.5) < 1e-9


def test_locate_exact_and_whitespace_tolerant():
    idx = ContractIndex("Hello   world.\nThis is the   clause text that matters here.")
    span = idx.locate("this is the clause text that matters here")
    assert span is not None
    assert idx.text[span[0]:span[1]].startswith("This is the")
    assert idx.locate("completely invented sentence which is absent", fuzzy=False) is None


def test_merge_clauses_overlapping_same_type():
    a = {"type": "Governing Law", "start": 0, "end": 100}
    b = {"type": "Governing Law", "start": 50, "end": 160}
    c = {"type": "Audit Rights", "start": 0, "end": 100}
    merged = merge_clauses([a, b, c])
    assert len(merged) == 2
    gl = [m for m in merged if m["type"] == "Governing Law"][0]
    assert (gl["start"], gl["end"]) == (50, 160)  # the longer span is kept, not the union


def test_metrics_perfect_and_invented_predictions():
    gold = {"Governing Law": ["governed by the laws of New York"], "Audit Rights": []}
    perfect = [{"type": "Governing Law", "text": "governed by the laws of New York"}]
    counts = contract_counts(perfect, gold)["Governing Law"]
    assert prf(**counts)["f1"] == 1.0
    wrong = [{"type": "Governing Law", "text": "totally different words here"}]
    assert prf(**contract_counts(wrong, gold)["Governing Law"])["f1"] == 0.0


def test_parse_json_variants():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": [1, 2]} hope it helps') == {"a": [1, 2]}
    assert parse_json("not json", default={"x": 0}) == {"x": 0}


def test_pipeline_with_fake_llm():
    from contract_review.pipeline import run_baseline, run_multiagent

    class FakeLLM:
        def __init__(self):
            self.n = 0

        def snapshot(self):
            return {"calls": self.n, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0,
                    "llm_seconds": 0.0}

        def usage_since(self, before):
            now = self.snapshot()
            return {k: now[k] - before[k] for k in now}

        def chat_json(self, system, user):
            self.n += 1
            if "fact checker" in system:
                return {"checks": [{"id": i, "type_ok": True, "reason_ok": True} for i in range(5)]}
            if "risk analyst" in system:
                return {"ratings": [{"id": i, "risk": "High", "reason": "r"} for i in range(12)]}
            if "summarize" in system:
                return {"summary": "ok", "main_risks": ["x"]}
            return {"clauses": [
                {"type": "Governing Law", "quote": "governed by the laws of the State of New York",
                 "risk": "Low", "reason": "r"},
                {"type": "Audit Rights", "quote": "an invented sentence that is not in the contract"}]}

    res = run_multiagent(FakeLLM(), CONTRACT, workers=1)
    assert res["n_raw_invented"] > 0 and res["n_final_invented"] == 0
    assert all(c["type"] == "Governing Law" for c in res["clauses"])
    base = run_baseline(FakeLLM(), CONTRACT, workers=1)
    assert base["n_final_invented"] > 0
    assert set(config.CLAUSE_TYPES) >= {c["type"] for c in base["clauses"]}


def test_report_renders_clauses_and_summary():
    from contract_review.report import render_markdown
    res = {"summary": "Short summary.", "main_risks": ["Auto-renewal"],
           "clauses": [{"type": "Renewal Term", "text": "The term renews automatically.", "start": 5, "end": 35,
                        "risk": "High", "reason": "Auto-renews", "reason_verified": True},
                       {"type": "Governing Law", "text": "New York law governs.", "start": 40, "end": 61,
                        "risk": "Low", "reason": "Standard", "reason_verified": False}],
           "usage": {"calls": 3, "prompt_tokens": 10, "completion_tokens": 5}, "wall_seconds": 2}
    md = render_markdown("demo", res)
    assert md.index("Renewal Term") < md.index("Governing Law")  # high risk first
    assert "Short summary." in md and "> The term renews automatically." in md
    assert "not confirmed" in md


def test_parallel_batches_keep_order():
    from contract_review import agents

    class L:
        def chat_json(self, system, user):
            if "fact checker" in system:
                n = user.count("Claimed type:")
                return {"checks": [{"id": i, "type_ok": True, "reason_ok": True} for i in range(n)]}
            n = user.count("Type:")
            return {"ratings": [{"id": i, "risk": "Low", "reason": "r"} for i in range(n)]}

    clauses = [{"type": "Governing Law", "text": f"clause {i}", "start": i * 10, "end": i * 10 + 5}
               for i in range(30)]
    agents.risk_assessor(L(), clauses, workers=4)
    kept = agents.verifier(L(), "x" * 400, clauses, workers=4)
    assert [c["text"] for c in kept] == [f"clause {i}" for i in range(30)]


def test_all_modules_import():
    import importlib
    for name in ("agents", "config", "data", "evaluate", "llm", "metrics", "pipeline", "report", "revision", "verify"):
        importlib.import_module(f"contract_review.{name}")


def test_finder_groups_split_all_types_once():
    from contract_review import agents
    old = config.FINDER_GROUPS
    try:
        config.FINDER_GROUPS = 2
        groups = config.finder_groups()
        assert sorted(sum(groups, [])) == sorted(config.CLAUSE_TYPES)
        prompt = agents._finder_prompt(groups[0])
        assert "5 types" in prompt and groups[1][0] not in prompt
        config.FINDER_GROUPS = 1
        assert agents._finder_prompt(None) is agents.FINDER_SYSTEM
    finally:
        config.FINDER_GROUPS = old


def test_revision_agent_modify_remove_add_and_rerate():
    from contract_review.report import render_markdown
    from contract_review.revision import base_stem, revise

    class L:
        def __init__(self):
            self.n = 0
            self.prompts = []

        def snapshot(self):
            return {"calls": self.n, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0,
                    "llm_seconds": 0.0}

        def usage_since(self, before):
            now = self.snapshot()
            return {k: now[k] - before[k] for k in now}

        def chat_json(self, system, user):
            self.n += 1
            self.prompts.append(system)
            if "updated contract review" in system:
                return {"summary": "Now Kazakhstan law.", "main_risks": ["none"]}
            if "You update a contract review" in system:
                return {"changes": [
                    {"action": "modify", "id": 0, "type": "Governing Law",
                     "text": "This Agreement is governed by the laws of the Republic of Kazakhstan.",
                     "note": "Kazakhstan law"},
                    {"action": "remove", "id": 1, "note": "jury waiver deleted"},
                    {"action": "add", "type": "cap on liability", "text": "Liability is capped at fees paid.",
                     "note": "new cap"},
                    {"action": "modify", "id": 99, "text": "bad id"},
                    {"action": "remove", "id": 0}]}
            if "risk analyst" in system:
                n = user.count("Type:")
                return {"ratings": [{"id": i, "risk": "Low", "reason": "r"} for i in range(n)]}
            raise AssertionError(system)

    review = {"title": "demo", "summary": "Delaware law.", "main_risks": ["jury"],
              "clauses": [{"type": "Governing Law", "text": "governed by Delaware law", "start": 0, "end": 24,
                           "risk": "Medium", "reason": "r"},
                          {"type": "Governing Law", "text": "waives trial by jury", "start": 30, "end": 50,
                           "risk": "High", "reason": "r"},
                          {"type": "Audit Rights", "text": "may audit the books", "start": 60, "end": 79,
                           "risk": "Low", "reason": "r"}]}
    llm = L()
    res = revise(llm, review, "We moved to Kazakhstan law, deleted the jury waiver, added a liability cap.",
                 workers=1)
    assert res["version"] == 2 and res["summary"] == "Now Kazakhstan law."
    assert [c["type"] for c in res["clauses"]] == ["Governing Law", "Audit Rights", "Cap On Liability"]
    assert res["clauses"][1]["risk"] == "Low" and res["clauses"][1]["start"] == 60
    assert [(c["action"], c["old_risk"], c["new_risk"]) for c in res["changes"]] == [
        ("modify", "Medium", "Low"), ("remove", "High", "removed"), ("add", "", "Low")]
    assert review["clauses"][0]["text"] == "governed by Delaware law"
    assert llm.n == 3
    md = render_markdown("demo", res)
    assert "(version 2)" in md and "Lawyer's changes" in md and "changed by the lawyer" in md
    assert "Previous summary:* Delaware law." in md
    assert base_stem("my_contract_v3") == "my_contract" and base_stem("my_contract") == "my_contract"
