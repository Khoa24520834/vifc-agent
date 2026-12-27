"""Chạy giao diện Streamlit ở chế độ headless (AppTest) với backend mock."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from vifc_agent.data import load_or_create_sample  # noqa: E402
from vifc_agent.indexing import build_index  # noqa: E402
from vifc_agent.llm.mock import MockLLM  # noqa: E402
from vifc_agent.pipelines import make_pipeline  # noqa: E402
from vifc_agent.runner import run_eval  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_check_and_results(settings, monkeypatch):
    build_index(settings)
    df = load_or_create_sample(settings, "test", 500)
    run_eval(make_pipeline("B", MockLLM(settings), settings), df, settings, split="test", sample_name="s",
             workers=1, progress=False)
    monkeypatch.setenv("VIFC_ROOT", str(settings.root))
    monkeypatch.setenv("LLM_BACKEND", "mock")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.selectbox(key="sample_choice").select_index(1).run()            # chọn mệnh đề mẫu đầu tiên
    assert at.text_area[0].value
    at.button(key="check_btn").click().run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Lý do" in text and "Vòng 1" in text      # có nhật ký agent (cấu hình D mặc định)
    assert "Chi tiết của mệnh đề" in at.dataframe[0].value.columns   # mặc định: đối chiếu từng chi tiết
    assert len(at.dataframe) >= 2                    # tab kết quả có bảng so sánh
