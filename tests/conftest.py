from __future__ import annotations

import pytest

from vifc_agent.config import Settings
from vifc_agent.data import write_synthetic
from vifc_agent.llm.base import LLMClient, Usage


@pytest.fixture
def settings(tmp_path, monkeypatch):
    for var in ("LLM_BACKEND", "GEMINI_API_KEY", "GEMINI_MODEL", "LLM_TEMPERATURE", "OPENROUTER_API_KEY",
                "OPENROUTER_MODEL", "OPENROUTER_REASONING_EFFORT", "OPENROUTER_PROVIDER_ORDER"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(root=tmp_path, llm_backend="mock", max_retries=2)
    write_synthetic(s.raw_dir)
    return s


class ScriptedLLM(LLMClient):
    """LLM giả cho test: trả lần lượt các phản hồi trong `script` (chuỗi JSON hoặc Exception)."""

    model_name = "scripted"

    def __init__(self, settings, script, **kw):
        super().__init__(settings, sleep=lambda _s: None, **kw)
        self.script = list(script)
        self.calls: list[tuple[str, str]] = []

    def _call(self, prompt, schema, system):
        self.calls.append((system, prompt))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item, Usage(10, 5, 0)


@pytest.fixture
def scripted():
    return ScriptedLLM
