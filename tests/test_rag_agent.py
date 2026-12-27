import json

import pandas as pd
import pytest

from vifc_agent.agent import AgentPipeline, FactCheckAgent
from vifc_agent.cli import main
from vifc_agent.data import load_all, load_or_create_sample, load_split
from vifc_agent.fewshot import FewShotSelector
from vifc_agent.indexing import build_index
from vifc_agent.llm.base import LLMError
from vifc_agent.llm.mock import MockLLM
from vifc_agent.pipelines import make_pipeline
from vifc_agent.retriever import Hit
from vifc_agent.runner import run_eval


def _assess(sufficient=False, query="", relevant=("E1",)):
    return json.dumps({"relevant_ids": list(relevant), "sufficient": sufficient,
                       "missing_info": "" if sufficient else "thiếu số liệu", "next_query": query})


VERDICT = json.dumps({"rationale": "r", "label": "SUPPORTED", "evidence_ids": ["E1"], "confidence": 0.8})


class FakeRetriever:
    """Mỗi truy vấn trả về các đoạn chưa thấy trong `docs` (hoặc lặp lại nếu `fixed`)."""

    effective_mode = "fake"

    def __init__(self, n_docs=20, fixed=False):
        self.docs = [Hit(f"p{i}", f"a{i // 2}", f"đoạn số {i}", "", 1.0 / (i + 1), i + 1) for i in range(n_docs)]
        self.fixed = fixed
        self.queries = []

    def search(self, query, k=5, exclude=frozenset()):
        self.queries.append(query)
        pool = self.docs[:k] if self.fixed else self.docs
        return [h for h in pool if h.pid not in exclude][:k]

    def article_passages(self, article_id):
        return [h for h in self.docs if h.article_id == article_id]


@pytest.fixture
def indexed(settings):
    build_index(settings)
    return settings


# ------------------------------------------------------------------ few-shot

def test_fewshot_excludes_same_article_and_balances_labels(settings):
    pool = load_split("train", settings.raw_dir)
    sel = FewShotSelector(pool)
    target = pool.iloc[0]
    shots = sel.select(target["claim"], 3, exclude_article=target["article_id"])
    uids = [u for u, _ in shots]
    assert len(shots) == 3 and target["uid"] not in uids
    assert all(pool.set_index("uid").loc[u, "article_id"] != target["article_id"] for u in uids)
    assert len({ex.label for _, ex in shots}) == 3
    assert sel.select(target["claim"], 3, target["article_id"]) == shots   # xác định
    assert sel.method == "bm25" and sel.select("x", 0) == []


# ------------------------------------------------------------------ cấu hình C

def test_rag_pipeline_on_synthetic(indexed):
    df = load_or_create_sample(indexed, "test", 500)
    pipe = make_pipeline("C", MockLLM(indexed), indexed, k=3, retriever="hybrid", fewshot=2)
    rec = pipe.predict(df.iloc[0].to_dict())
    assert len(rec["evidence"]) == 3 and rec["retrieval"]["gold_article_rank"] == 1
    assert rec["retrieval"]["final_evidence_hit"] is True and len(rec["fewshot_uids"]) == 2
    assert pipe.options()["retriever_effective"] == "bm25"   # chưa có dense -> BM25
    _, m = run_eval(pipe, df, indexed, split="test", sample_name="s", workers=2, progress=False)
    assert m["retrieval"]["all"]["article_hit@5"] == 1.0 and m["errors"] == 0


# ------------------------------------------------------------------ cấu hình D: 5 điều kiện dừng

def _agent(settings, scripted, script, retriever=None, **kw):
    llm = scripted(settings, script)
    return FactCheckAgent(llm, retriever or FakeRetriever(), k=3, **kw), llm


def test_stop_sufficient(settings, scripted):
    agent, llm = _agent(settings, scripted, [_assess(True), VERDICT])
    st = agent.run("mệnh đề")
    assert st["stop_reason"] == "sufficient" and st["round"] == 1 and st["llm_calls"] == 2
    assert [s["step"] for s in st["trace"]] == ["retrieve", "assess", "judge"]
    assert [e["text"] for e in st["final_evidence"]] == ["đoạn số 0"]   # chỉ đoạn liên quan


def test_stop_max_rounds(settings, scripted):
    agent, llm = _agent(settings, scripted, [_assess(False, "truy vấn 1"), _assess(False, "truy vấn 2"),
                                             _assess(False, "truy vấn 3"), VERDICT], max_rounds=3)
    st = agent.run("mệnh đề")
    assert st["stop_reason"] == "max_rounds" and st["round"] == 3 and st["llm_calls"] == 4
    assert st["queries"] == ["mệnh đề", "truy vấn 1", "truy vấn 2"]
    assert len({p["pid"] for p in st["pool"]}) == 9                     # không lấy lại đoạn đã thấy


def test_stop_token_budget(settings, scripted):
    agent, _ = _agent(settings, scripted, [_assess(False, "truy vấn mới"), VERDICT], token_budget=10)
    assert agent.run("mệnh đề")["stop_reason"] == "token_budget"


def test_stop_repeated_query(settings, scripted):
    agent, _ = _agent(settings, scripted, [_assess(False, "  Mệnh   đề "), VERDICT])
    assert agent.run("mệnh đề")["stop_reason"] == "repeated_query"


def test_stop_no_new_evidence(settings, scripted):
    agent, llm = _agent(settings, scripted, [_assess(False, "truy vấn khác"), VERDICT],
                        retriever=FakeRetriever(fixed=True))
    st = agent.run("mệnh đề")
    assert st["stop_reason"] == "no_new_evidence" and st["round"] == 2 and st["llm_calls"] == 2


def test_stop_llm_error_still_judges(settings, scripted):
    agent, _ = _agent(settings, scripted, [LLMError("hỏng"), VERDICT])
    st = agent.run("mệnh đề")
    assert st["stop_reason"] == "llm_error" and st["verdict"]["label"] == "SUPPORTED"
    assert "hỏng" in st["error"]


def test_relevant_passages_carried_between_rounds(settings, scripted):
    agent, llm = _agent(settings, scripted, [_assess(False, "q2", relevant=("E2",)),
                                             _assess(True, relevant=("E1", "E3")), VERDICT])
    st = agent.run("mệnh đề")
    second_prompt = llm.calls[1][1]
    assert second_prompt.index("đoạn số 1") < second_prompt.index("đoạn số 3")  # đoạn liên quan cũ đứng đầu
    assert [e["text"] for e in st["final_evidence"]] == ["đoạn số 1", "đoạn số 4"]


def test_agent_pipeline_end_to_end(indexed):
    df = load_or_create_sample(indexed, "test", 500)
    pipe = AgentPipeline(MockLLM(indexed), indexed, k=3, max_rounds=3)
    _, m = run_eval(pipe, df, indexed, split="test", sample_name="s", workers=3, progress=False)
    assert m["errors"] == 0 and m["agent"]["mean_rounds"] >= 1
    assert set(m["agent"]["stop_reasons"]) <= {"sufficient", "max_rounds", "token_budget", "repeated_query",
                                               "no_new_evidence", "article_read", "llm_error"}


def test_cli_ask(indexed, capsys):
    assert main(["ask", "Nhà máy xử lý rác ở Tân Lập có công suất 1.000 tấn mỗi ngày.", "--root",
                 str(indexed.root), "--backend", "mock", "--config", "D"]) == 0
    out = capsys.readouterr().out
    assert "[vòng 1] truy xuất" in out and "Nhãn: SUPPORTED" in out


# ------------------------------------------------------------------ đối chiếu từng chi tiết, đọc cả bài

def _facts(*details, label="SUPPORTED"):
    return json.dumps({"details": [{"detail": f"d{i}", "status": st, "evidence_ids": ids}
                                   for i, (st, ids) in enumerate(details)],
                       "rationale": "r", "label": label, "confidence": 0.9})


@pytest.mark.parametrize("details, expected", [
    ([("SUPPORTED", ["E1"]), ("SUPPORTED", ["E1"])], "SUPPORTED"),
    ([("SUPPORTED", ["E1"]), ("NOT_MENTIONED", [])], "NEI"),
    ([("CONTRADICTED", ["E1"]), ("NOT_MENTIONED", [])], "REFUTED"),
    ([("SUPPORTED", ["E1"]), ("CONTRADICTED", [])], "NEI"),        # mâu thuẫn không có trích dẫn: không tính
    ([("SUPPORTED", ["E9"])], "NEI"),                              # ID bịa
])
def test_facts_label_is_decided_by_code(settings, scripted, details, expected):
    from vifc_agent.prompts import EvidenceItem
    from vifc_agent.verdict import judge_claim
    llm = scripted(settings, [_facts(*details)])
    out = judge_claim(llm, "c", [EvidenceItem("E1", "t")], style="facts")
    assert out.verdict.label == expected and out.label_llm == "SUPPORTED" and len(out.details) == len(details)
    assert set(out.verdict.evidence_ids) <= {"E1"}


def test_read_article_then_stop(settings, scripted):
    agent, llm = _agent(settings, scripted, [_assess(False, "q2", relevant=("E3",)),   # p2 thuộc bài a1
                                             _assess(False, "q3", relevant=("E1", "E2")), VERDICT], read_article=True)
    st = agent.run("mệnh đề")
    assert [x["step"] for x in st["trace"]] == ["retrieve", "assess", "read_article", "assess", "judge"]
    assert st["article_read"] == "a1" and st["stop_reason"] == "article_read" and st["queries"] == ["mệnh đề"]
    assert [e["article_id"] for e in st["final_evidence"]] == ["a1", "a1"]


def test_read_article_falls_back_to_rewrite_when_nothing_relevant(settings, scripted):
    agent, _ = _agent(settings, scripted, [_assess(False, "q2", relevant=()), _assess(True, relevant=("E1",)), VERDICT],
                      read_article=True)
    st = agent.run("mệnh đề")
    assert st["queries"] == ["mệnh đề", "q2"] and st["stop_reason"] == "sufficient"


def test_cli_variants_and_ablation_script(indexed, capsys):
    import runpy
    import sys
    from pathlib import Path
    root = ["--root", str(indexed.root), "--backend", "mock", "--split", "dev", "--quiet"]
    for extra in (["--config", "C"], ["--config", "C", "--judge", "facts", "--tag", "facts"],
                  ["--config", "D", "--judge", "facts", "--read-article", "--tag", "read-facts"]):
        assert main(["run", *root, *extra]) == 0
    n = len(load_or_create_sample(indexed, "dev", 500))
    capsys.readouterr()
    script = Path(__file__).parents[1] / "scripts" / "ablation.py"
    argv = sys.argv
    sys.argv = [str(script), "--root", str(indexed.root), "--n", str(n)]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = argv
    text = capsys.readouterr().out
    assert "| C facts |" in text and "C facts · nhãn model tự chọn" in text and "- D read-facts: Δ" in text
