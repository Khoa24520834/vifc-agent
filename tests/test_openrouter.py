"""Kiểm thử backend OpenRouter bằng máy chủ giả (httpx.MockTransport), không gọi mạng."""

import json

import httpx
import pytest

from vifc_agent.config import Settings
from vifc_agent.llm.base import InvalidOutputError, LLMError
from vifc_agent.llm.factory import make_llm
from vifc_agent.llm.openrouter import OpenRouterLLM
from vifc_agent.schemas import Verdict, strict_json_schema

GOOD = {"rationale": "Số liệu khác.", "label": "REFUTED", "evidence_ids": ["E1"], "confidence": 0.8}


def completion(content=json.dumps(GOOD), prompt=120, completion_tokens=60, reasoning=40):
    return {"id": "gen-1", "provider": "Google AI Studio",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens,
                      "completion_tokens_details": {"reasoning_tokens": reasoning}, "cost": 0.0003}}


def error(code, message, **meta):
    return {"error": {"code": code, "message": message, "metadata": meta}}


class FakeServer:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body, headers = item if len(item) == 3 else (*item, {})
        return httpx.Response(status, json=body, headers=headers)

    def body(self, i=0) -> dict:
        return json.loads(self.requests[i].content)


def make(settings, replies, **overrides):
    params = {"llm_backend": "openrouter", "openrouter_api_key": "sk-or-test-123", "reasoning_effort": "low"}
    s = settings.with_overrides(**(params | overrides))
    server = FakeServer(replies)
    client = httpx.Client(base_url=s.openrouter_base_url, transport=httpx.MockTransport(server))
    slept: list[float] = []
    return OpenRouterLLM(s, http=client, sleep=slept.append), server, slept


def test_request_shape_and_usage(settings):
    llm, server, _ = make(settings, [(200, completion())])
    res = llm.generate("<claim>c</claim>", Verdict, system="sys")
    assert res.parsed.label == "REFUTED" and res.attempts == 1
    assert (res.usage.prompt_tokens, res.usage.output_tokens, res.usage.thinking_tokens) == (120, 20, 40)
    req = server.requests[0]
    assert req.url.path == "/api/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-or-test-123"
    body = server.body()
    assert body["model"] == "google/gemini-3.8-flash"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["schema"]["additionalProperties"] is False
    assert body["provider"] == {"require_parameters": True}
    assert body["reasoning"] == {"effort": "low", "exclude": True}
    assert "temperature" not in body                     # không gửi temperature khi để trống


def test_optional_fields(settings):
    llm, server, _ = make(settings, [(200, completion())], reasoning_effort="",
                          provider_order=("Google AI Studio", "Google Vertex"))
    llm.generate("p", Verdict, system="s")
    body = server.body()
    assert "reasoning" not in body
    assert body["provider"]["order"] == ["Google AI Studio", "Google Vertex"]


def test_strict_schema_marks_every_object():
    sch = strict_json_schema(Verdict)
    assert sch["additionalProperties"] is False and sch["required"] == list(sch["properties"])


def test_429_waits_for_retry_after(settings):
    llm, server, slept = make(settings, [(429, error(429, "Rate limit exceeded"), {"Retry-After": "7"}),
                                         (200, completion())])
    assert llm.generate("p", Verdict, system="s").attempts == 2
    assert slept and slept[0] >= 7


def test_provider_error_inside_200_is_retried(settings):
    llm, server, _ = make(settings, [(200, error(502, "Upstream error")), (200, completion())])
    assert llm.generate("p", Verdict, system="s").attempts == 2


def test_network_error_is_retried(settings):
    llm, server, _ = make(settings, [httpx.ConnectError("down"), (200, completion())])
    assert llm.generate("p", Verdict, system="s").attempts == 2


@pytest.mark.parametrize("status,needle", [(401, "khoá API sai"), (402, "hết credit"), (404, "OPENROUTER_MODEL")])
def test_fatal_errors_not_retried(settings, status, needle):
    llm, server, _ = make(settings, [(status, error(status, "nope")), (200, completion())])
    with pytest.raises(LLMError, match=needle):
        llm.generate("p", Verdict, system="s")
    assert len(server.requests) == 1


def test_402_with_retry_after_is_transient(settings):
    reply = (402, error(402, "in-flight budget", limit_source="openrouter_in_flight_budget"), {"Retry-After": "2"})
    llm, server, slept = make(settings, [reply, (200, completion())])
    assert llm.generate("p", Verdict, system="s").attempts == 2


def test_schema_rejection_downgrades_to_json_object(settings):
    llm, server, _ = make(settings, [(400, error(400, "Invalid schema for response_format 'Verdict'")),
                                     (200, completion())])
    llm.generate("p", Verdict, system="s")
    assert llm.schema_mode == 1
    second = server.body(1)
    assert second["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in second["messages"][0]["content"]


def test_no_endpoint_downgrades_then_prompt_only(settings):
    msg = "No endpoints found that can handle the requested parameters."
    llm, server, _ = make(settings, [(404, error(404, msg)), (404, error(404, msg)), (200, completion())])
    llm.generate("p", Verdict, system="s")
    assert llm.schema_mode == 2 and "response_format" not in server.body(2)


def test_no_endpoint_at_last_mode_gives_parameter_hint(settings):
    msg = "No endpoints found that can handle the requested parameters."
    llm, server, _ = make(settings, [(404, error(404, msg))] * 3 + [(200, completion())])
    with pytest.raises(LLMError, match="OPENROUTER_REASONING_EFFORT"):
        llm.generate("p", Verdict, system="s")
    assert len(server.requests) == 3                     # 3 chế độ, không thử lại vô ích


def test_empty_content_is_invalid_output(settings):
    llm, _, _ = make(settings, [(200, completion(content=None))])
    with pytest.raises(InvalidOutputError) as ei:
        llm._call("p", Verdict, "s")
    assert ei.value.usage.prompt_tokens == 120


def test_missing_key_and_repr(tmp_path):
    s = Settings(root=tmp_path, llm_backend="openrouter")
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        OpenRouterLLM(s)
    assert "sk-secret" not in repr(s.with_overrides(openrouter_api_key="sk-secret"))


def test_factory_and_settings_load(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("LLM_BACKEND=openrouter\nOPENROUTER_API_KEY=sk-x\n"
                                   "OPENROUTER_PROVIDER_ORDER=Google AI Studio, Google Vertex\n", encoding="utf-8")
    for var in ("LLM_BACKEND", "OPENROUTER_API_KEY", "OPENROUTER_PROVIDER_ORDER", "OPENROUTER_MODEL",
                "OPENROUTER_REASONING_EFFORT"):
        monkeypatch.delenv(var, raising=False)
    s = Settings.load(tmp_path)
    assert s.model_name == "google/gemini-3.8-flash"
    assert s.provider_order == ("Google AI Studio", "Google Vertex")
    llm = make_llm(s, use_cache=False)
    assert isinstance(llm, OpenRouterLLM) and llm.limiter is not None


def test_region_error_has_specific_hint(settings):
    llm, server, _ = make(settings, [(403, error(403, "This model is not available in your region."))])
    with pytest.raises(LLMError, match="VPN"):
        llm.generate("p", Verdict, system="s")


def test_output_cap_and_pinned_provider(settings):
    cut = completion(content='{"rationale": "aaaa', completion_tokens=4096, reasoning=0)
    cut["choices"][0]["finish_reason"] = "length"
    llm, server, _ = make(settings, [(200, cut), (200, completion())],
                          provider_order=("DeepSeek",), provider_fallbacks=False)
    res = llm.generate("p", Verdict, system="s")
    body = server.body()
    assert body["max_tokens"] == 4096
    assert body["provider"]["order"] == ["DeepSeek"] and body["provider"]["allow_fallbacks"] is False
    assert res.attempts == 2 and res.usage.output_tokens == 4096 + 20  # lượt bị cắt vẫn tính tiền
    default, _, _ = make(settings, [])
    assert "provider_fallbacks" not in default.cache_extra()           # cache cũ vẫn dùng được
