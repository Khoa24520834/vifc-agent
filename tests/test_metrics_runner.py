import json

import pytest

from vifc_agent.compare import comparable_runs, comparison_markdown, latest_runs
from vifc_agent.data import load_or_create_sample
from vifc_agent.llm.mock import MockLLM
from vifc_agent.metrics import (
    bootstrap_ci, classification_metrics, estimate_cost, latency_stats, macro_f1, paired_bootstrap,
)
from vifc_agent.pipelines import Pipeline, make_pipeline
from vifc_agent.runner import run_eval

S, R, N = "SUPPORTED", "REFUTED", "NEI"


def test_metrics_hand_computed():
    m = classification_metrics([S, S, S, R, R, N], [S, S, R, R, N, N])
    assert m["confusion"]["matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert m["per_label"][S]["f1"] == pytest.approx(0.8)
    assert m["per_label"][R]["f1"] == pytest.approx(0.5)
    assert m["per_label"][N]["f1"] == pytest.approx(0.6667, abs=1e-4)
    assert m["macro_f1"] == pytest.approx(0.6556, abs=1e-4)
    assert m["accuracy"] == pytest.approx(0.6667, abs=1e-4)
    assert m["weighted_f1"] == pytest.approx(0.6778, abs=1e-4)
    # nhãn không xuất hiện vẫn được tính (F1 = 0) trong macro-F1
    assert macro_f1([S, S], [S, S]) == pytest.approx(1 / 3)


def test_bootstrap_and_paired():
    y = [S, R, N] * 40
    pred = [S, R, N] * 30 + [S, S, S] * 10
    lo, hi = bootstrap_ci(y, pred, n_boot=300)
    point = macro_f1(y, pred)
    assert lo <= point <= hi
    same = paired_bootstrap(y, pred, pred, n_boot=200)
    assert same["delta_macro_f1"] == 0 and same["p_b_better"] == 0
    better = paired_bootstrap(y, pred, y, n_boot=200)
    assert better["delta_macro_f1"] > 0 and better["ci95"][0] > 0 and better["p_b_better"] == 1


def test_cost_and_latency():
    assert estimate_cost({"prompt_tokens": 1_000_000, "output_tokens": 500_000, "thinking_tokens": 500_000},
                         0.5, 3.0) == pytest.approx(3.5)
    assert estimate_cost({"prompt_tokens": 10}, None, 1.0) is None
    assert latency_stats([1.0, 2.0, 3.0, None])["p50"] == 2.0


def test_run_a_and_b_on_synthetic(settings):
    df = load_or_create_sample(settings, "test", 500)
    llm = MockLLM(settings)
    dir_a, m_a = run_eval(make_pipeline("A", llm, settings), df, settings, split="test",
                          sample_name="s", workers=2, progress=False)
    dir_b, m_b = run_eval(make_pipeline("B", llm, settings), df, settings, split="test",
                          sample_name="s", workers=2, progress=False)
    assert m_a["n"] == m_b["n"] == 12
    assert m_a["per_label"]["NEI"]["recall"] == 1.0           # mock không có kiến thức -> luôn NEI
    assert m_b["macro_f1"] > m_a["macro_f1"]
    recs = [json.loads(x) for x in (dir_b / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["uid"] for r in recs] == df["uid"].tolist()        # giữ đúng thứ tự mẫu
    assert recs[0]["evidence"][0]["id"] == "E1"
    assert "api_key" not in (dir_b / "config.json").read_text(encoding="utf-8")
    assert "Macro-F1" in (dir_b / "summary.md").read_text(encoding="utf-8")


def test_b_ctx_uses_whole_article(settings):
    df = load_or_create_sample(settings, "test", 500).head(3)
    _, m = run_eval(make_pipeline("B_ctx", MockLLM(settings), settings), df, settings, split="test",
                    sample_name="s", workers=1, progress=False)
    assert m["n"] == 3 and m["errors"] == 0


def test_pipeline_crash_is_recorded(settings):
    class Boom(Pipeline):
        name = "A"

        def predict(self, row):
            if row["uid"] in bad:
                raise RuntimeError("hỏng")
            return make_pipeline("A", self.llm, self.settings).predict(row)

    df = load_or_create_sample(settings, "test", 500).head(4)
    bad = set(df["uid"].head(2))  # một phần mệnh đề hỏng: vẫn ghi lại lỗi và chạy tiếp
    _, m = run_eval(Boom(MockLLM(settings), settings), df, settings, split="test", sample_name="s",
                    workers=2, progress=False)
    assert m["errors"] == 2 and m["n"] == 4


def test_compare_with_baseline(settings):
    df = load_or_create_sample(settings, "test", 500)
    llm = MockLLM(settings)
    # lượt chạy thử (--limit 10) có tên thư mục xếp trước lượt đủ mẫu (n10 < n12): không được làm gốc
    run_eval(make_pipeline("A", llm, settings), df.head(10), settings, split="test", sample_name="s",
             workers=1, progress=False)
    for cfg in ("A", "B"):
        run_eval(make_pipeline(cfg, llm, settings), df, settings, split="test", sample_name="s",
                 workers=1, progress=False)
    assert len(latest_runs(settings.runs_dir, "test")) == 3
    runs, skipped = comparable_runs(settings.runs_dir, "test")
    assert skipped == 1 and {m["n"] for _, m, _ in runs} == {12}
    md = comparison_markdown(runs, baseline="A", skipped=skipped)
    assert "| A |" in md and "| B |" in md and "So sánh cặp với cấu hình A" in md
    assert "khác tập mẫu" not in md and "bỏ qua 1 lượt chạy" in md
    assert "| mock-heuristic-v1 | 10 |" not in md
    # chọn cỡ mẫu khác bằng n: chỉ còn lượt chạy thử
    assert [m["n"] for _, m, _ in comparable_runs(settings.runs_dir, "test", n=10)[0]] == [10]

    # scripts/phase2_checks.py đọc được ba lượt A, B, B_ctx cùng cỡ mẫu và ghi danh sách ca khó
    import runpy
    import sys
    from pathlib import Path
    run_eval(make_pipeline("B_ctx", llm, settings), df, settings, split="test", sample_name="s",
             workers=1, progress=False)
    script = Path(__file__).resolve().parents[1] / "scripts" / "phase2_checks.py"
    argv = sys.argv
    sys.argv = [str(script), "--root", str(settings.root), "--n", str(len(df))]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = argv
    report = (settings.reports_dir / "hard_cases_B_Bctx.md").read_text(encoding="utf-8")
    assert report.startswith("# Mệnh đề cả B và B_ctx đều sai")

    # scripts/claim_only_baseline.py: huấn luyện trên train, chấm trên cùng mẫu, so từng mệnh đề với A
    script = script.with_name("claim_only_baseline.py")
    sys.argv = [str(script), "--root", str(settings.root), "--n", str(len(df))]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = argv
    report = (settings.reports_dir / "claim_only_baseline.md").read_text(encoding="utf-8")
    assert report.startswith("# Baseline chỉ nhìn mệnh đề")
    assert "Ma trận nhầm lẫn của A" in report and "đẩy mạnh nhất về mỗi nhãn" in report


def test_run_aborts_and_broken_runs_ignored(settings):
    """Lỗi hàng loạt (vd 403 theo vùng): dừng sớm, không lưu; lượt hỏng đã lưu từ bản cũ không được so sánh."""
    import json

    from vifc_agent.llm import LLMError
    from vifc_agent.runner import RunAborted, list_runs
    df = load_or_create_sample(settings, "test", 500)

    class Broken(MockLLM):
        calls = 0

        def generate(self, *a, **kw):
            Broken.calls += 1
            raise LLMError("OpenRouter lỗi 403: This model is not available in your region.")

    with pytest.raises(RunAborted, match="403"):
        run_eval(make_pipeline("B", Broken(settings), settings), df, settings, split="test", sample_name="s",
                 workers=1, progress=False)
    assert Broken.calls <= len(df) and list_runs(settings.runs_dir) == []

    run_dir, _ = run_eval(make_pipeline("B", MockLLM(settings), settings), df, settings, split="test",
                          sample_name="s", workers=1, progress=False)
    assert len(latest_runs(settings.runs_dir, "test")) == 1
    path = run_dir / "metrics.json"
    m = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(m | {"errors": m["n"]}), encoding="utf-8")
    assert latest_runs(settings.runs_dir, "test") == []


def test_compare_keeps_models_apart(settings):
    df = load_or_create_sample(settings, "test", 500)
    llm = MockLLM(settings)
    for name in ("model-x", "model-y"):
        s = settings.with_overrides(llm_backend="openrouter", openrouter_model=name)
        for cfg in ("A", "B"):
            run_eval(make_pipeline(cfg, llm, s), df, s, split="test", sample_name="s", workers=1, progress=False)
    runs, _ = comparable_runs(settings.runs_dir, "test", model="model-y")
    assert {m["settings"]["model"] for m, _, _ in runs} == {"model-y"} and len(runs) == 2
    md = comparison_markdown(comparable_runs(settings.runs_dir, "test")[0], baseline="B")
    base_part, cross_part = md.split("## Cùng cấu hình, khác model")
    assert "| A · model-x |" in base_part and "| A · model-y |" in base_part and "| B · " not in base_part
    assert "B · model-y so với model-x" in cross_part


def test_demo_cases_script(settings, capsys):
    import json
    import runpy
    import sys
    from pathlib import Path

    from vifc_agent.indexing import build_index
    build_index(settings)
    df = load_or_create_sample(settings, "test", 500)
    pipe = make_pipeline("D", MockLLM(settings), settings, retriever="bm25", judge="facts", read_article=True)
    run_dir, _ = run_eval(pipe, df, settings, split="test", sample_name="s", workers=1, progress=False, tag="read-facts")
    path = run_dir / "predictions.jsonl"      # mock chỉ tách 1 chi tiết: nhân đôi để qua bộ lọc
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    for r in recs:
        r["details"] = r["details"] * 2
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    script, argv = Path(__file__).parents[1] / "scripts" / "demo_cases.py", sys.argv
    sys.argv = [str(script), "--root", str(settings.root)]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = argv
    out = capsys.readouterr().out
    assert "- **test-" in out and "  - SUPPORTED:" in out
