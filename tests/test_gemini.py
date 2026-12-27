"""Kiểm thử backend Gemini bằng client giả (không gọi mạng)."""

import json
from types import SimpleNamespace

import pytest
from google.genai import errors

from vifc_agent.llm.base import InvalidOutputError, LLMError, TransientLLMError
from vifc_agent.llm.gemini import GeminiLLM
from vifc_agent.schemas import Verdict

GOOD = json.dumps({"rationale": "ok", "label": "REFUTED", "evidence_ids": [], "confidence": 0.7})


def _resp(text, p=100, c=20, t=30):
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason="STOP")],
                           usage_metadata=SimpleNamespace(prompt_token_count=p, candidates_token_count=c,
                                                          thoughts_token_count=t))


class FakeModels:
    def __init__(self, script):
        self.script = list(script)
        self.configs = []

    def generate_content(self, model, contents, config):
        self.configs.append(config)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _llm(settings, script):
    s = settings.with_overrides(llm_backend="gemini", gemini_model="gemini-test", thinking_level="low")
    models = FakeModels(script)
    return GeminiLLM(s, client=SimpleNamespace(models=models), sleep=lambda _s: None), models


def test_parses_text_and_usage(settings):
    llm, models = _llm(settings, [_resp(GOOD)])
    res = llm.generate("p", Verdict, system="s")
    assert res.parsed.label == "REFUTED"
    assert (res.usage.prompt_tokens, res.usage.output_tokens, res.usage.thinking_tokens) == (100, 20, 30)
    cfg = models.configs[0]
    assert cfg.response_json_schema["properties"]["label"]["enum"][0] == "SUPPORTED"
    assert cfg.thinking_config.thinking_level.value == "LOW"
    assert cfg.temperature is None  # để trống = mặc định model


def test_429_is_transient_and_retried(settings):
    err = errors.APIError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    llm, _ = _llm(settings, [err, _resp(GOOD)])
    assert llm.generate("p", Verdict, system="s").attempts == 2
    with pytest.raises(TransientLLMError):
        _llm(settings, [err])[0]._call("p", Verdict, "s")


def test_schema_rejection_falls_back(settings):
    err = errors.APIError(400, {"error": {"message": "Invalid JSON schema field", "status": "INVALID_ARGUMENT"}})
    llm, models = _llm(settings, [err, _resp(GOOD)])
    llm.generate("p", Verdict, system="s")
    assert llm.schema_mode == 1 and models.configs[1].response_schema is Verdict


def test_network_errors_are_transient(settings):
    import httpx
    llm, _ = _llm(settings, [httpx.ConnectError("down"), httpx.ReadTimeout("slow"), _resp(GOOD)])
    assert llm.generate("p", Verdict, system="s").attempts == 3
    with pytest.raises(LLMError, match="không xác định"):
        _llm(settings, [KeyError("bug")])[0]._call("p", Verdict, "s")


def test_auth_error_is_fatal(settings):
    err = errors.APIError(403, {"error": {"message": "API key not valid", "status": "PERMISSION_DENIED"}})
    llm, models = _llm(settings, [err, _resp(GOOD)])
    with pytest.raises(LLMError, match="403"):
        llm.generate("p", Verdict, system="s")
    assert len(models.configs) == 1


def test_empty_response_is_invalid_with_usage(settings):
    llm, _ = _llm(settings, [_resp(None, p=50, c=0, t=0)])
    with pytest.raises(InvalidOutputError) as ei:
        llm._call("p", Verdict, "s")
    assert ei.value.usage.prompt_tokens == 50


def test_missing_key_message(settings):
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM(settings.with_overrides(llm_backend="gemini"))


def test_key_never_in_repr(settings):
    s = settings.with_overrides(gemini_api_key="SECRET-123")
    assert "SECRET-123" not in repr(s)
