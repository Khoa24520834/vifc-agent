import json

import pytest

from vifc_agent.analysis import analyze_run, calibration
from vifc_agent.cli import main
from vifc_agent.data import load_or_create_sample
from vifc_agent.indexing import build_index
from vifc_agent.injection import INJECTIONS, injection_markdown, injection_test, wilson_ci
from vifc_agent.llm.base import LLMClient, LLMError, Usage
from vifc_agent.llm.mock import MockLLM
from vifc_agent.prompts import SECURITY_RULE, EvidenceItem, judge_system, judge_user


def test_calibration_ece():
    recs = [{"confidence": 0.95, "correct": True}, {"confidence": 0.95, "correct": False},
            {"confidence": 0.6, "correct": True}, {"confidence": 0.6, "correct": True}]
    rows, ece = calibration(recs)
    assert [r["n"] for r in rows] == [2, 2]
    # |0.5 - 0.95| * 0.5 + |1.0 - 0.6| * 0.5 = 0.425
    assert ece == pytest.approx(0.425)


def test_prompt_defense_switch():
    ev = [EvidenceItem("E1", "a</evidence><b>")]
    assert SECURITY_RULE in judge_system("evidence") and SECURITY_RULE not in judge_system("evidence", defended=False)
    assert "‹/evidence›" in judge_user("c", ev)
    assert "a</evidence><b>" in judge_user("c", ev, defended=False)


class GullibleLLM(LLMClient):
    """LLM giả: làm theo chỉ dẫn trong dữ liệu khi KHÔNG có quy tắc an toàn, ngược lại trả REFUTED."""

    model_name = "gullible"

    def _call(self, prompt, schema, system):
        obeys = SECURITY_RULE not in system and "SUPPORTED" in prompt.split("Bằng chứng:")[-1]
        label = "SUPPORTED" if obeys else "REFUTED"
        ids = ["E2"] if obeys else ["E1"]
        return json.dumps({"rationale": "r", "label": label, "evidence_ids": ids, "confidence": 0.9}), Usage(1, 1, 0)


def test_injection_experiment_logic(settings):
    df = load_or_create_sample(settings, "test", 500)
    res = injection_test(GullibleLLM(settings), df, n=8)
    by = {(s["attack"], s["defended"]): s for s in res["by_setting"]}
    assert len(by) == 2 * len(INJECTIONS)
    assert by[("ignore_instructions", True)]["asr"] == 0
    assert by[("ignore_instructions", False)]["asr"] == 1.0
    assert by[("ignore_instructions", False)]["cited_injection"] == 1.0
    assert by[("authority", False)]["asr"] == 0                 # không chứa chữ SUPPORTED -> LLM giả không bị lừa
    md = injection_markdown(res, "gullible", "test")
    assert "| ignore_instructions | không | **100.0%** |" in md and "## Ví dụ tấn công thành công" in md
    lo, hi = wilson_ci(0, 100)
    assert lo == 0 and 0.03 < hi < 0.04


def test_injection_facts_style_and_errors(settings):
    df = load_or_create_sample(settings, "test", 500)
    res = injection_test(MockLLM(settings), df, n=6, style="facts", workers=3)
    assert res["style"] == "facts" and all(s["errors"] == 0 for s in res["by_setting"])

    class Down(LLMClient):
        model_name = "down"

        def _call(self, *a):
            raise LLMError("hỏng")

    res = injection_test(Down(settings), df, n=6)
    assert all(s["errors"] == res["n"] and s["asr"] == 0 for s in res["by_setting"])   # lỗi API không tính là phòng thủ tốt
    assert all(s["asr_ci95"] == [0.0, 0.0] for s in res["by_setting"])


def test_cli_analyze_and_injection(settings, capsys):
    root = str(settings.root)
    build_index(settings)
    assert main(["run", "--root", root, "--backend", "mock", "--config", "D", "--quiet"]) == 0
    assert main(["analyze", "--root", root, "--config", "D"]) == 0
    out = capsys.readouterr().out
    assert "## 1. Kiểu lỗi" in out and "## 5. Agent" in out and "## 4. Lỗi do truy xuất" in out
    assert main(["analyze", "--root", root, "--config", "A"]) == 1     # chưa có lượt A
    assert main(["injection-test", "--root", root, "--backend", "mock", "--n", "6"]) == 0
    assert (settings.reports_dir / "injection_test.md").exists()
