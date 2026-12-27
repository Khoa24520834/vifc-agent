import json

import pytest

from vifc_agent.llm.base import InvalidOutputError, LLMError, TransientLLMError, Usage, extract_json
from vifc_agent.llm.cache import LLMCache
from vifc_agent.llm.ratelimit import RateLimiter
from vifc_agent.schemas import Verdict, gemini_json_schema

GOOD = json.dumps({"rationale": "ok", "label": "SUPPORTED", "evidence_ids": ["e1"], "confidence": 0.9})


def test_cache_roundtrip(tmp_path):
    c = LLMCache(tmp_path / "c.sqlite")
    k = LLMCache.make_key("m", "sys", "prompt")
    assert c.get(k) is None
    c.put(k, model="m", tag="t", response="{}", prompt_tokens=3, output_tokens=2, thinking_tokens=1, latency=0.5)
    assert c.get(k)["prompt_tokens"] == 3 and len(c) == 1
    assert LLMCache.make_key("m", "sys", "prompt2") != k


def test_rate_limiter_spaces_calls():
    now = [0.0]
    slept = []
    rl = RateLimiter(60, clock=lambda: now[0], sleep=slept.append)  # 1 lượt/giây
    assert [rl.acquire() for _ in range(3)] == [0.0, 1.0, 2.0]
    assert slept == [1.0, 2.0]


def test_extract_json_from_fenced_text():
    assert extract_json('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json("trả lời: {\"a\": {\"b\": 2}} xong") == '{"a": {"b": 2}}'
    assert extract_json("không có") is None


def test_verdict_validators():
    v = Verdict.model_validate({"rationale": "x", "label": "not enough info", "evidence_ids": "e1, E2",
                                "confidence": 85})
    assert v.label == "NEI" and v.evidence_ids == ["E1", "E2"] and v.confidence == 0.85


def test_json_schema_is_flat_and_required():
    sch = gemini_json_schema(Verdict)
    assert "$defs" not in json.dumps(sch) and "title" not in sch
    assert sch["required"] == ["rationale", "label", "evidence_ids", "confidence"]
    assert sch["properties"]["label"]["enum"] == ["SUPPORTED", "REFUTED", "NEI"]


def test_retry_on_transient_then_success(settings, scripted):
    llm = scripted(settings, [TransientLLMError("429"), GOOD])
    res = llm.generate("p", Verdict, system="s")
    assert res.parsed.label == "SUPPORTED" and res.attempts == 2 and not res.cached


def test_repair_invalid_json(settings, scripted):
    llm = scripted(settings, ["không phải json", '```json\n' + GOOD + '\n```'])
    res = llm.generate("p", Verdict, system="s")
    assert res.parsed.evidence_ids == ["E1"]
    assert "Chỉ trả về MỘT đối tượng JSON" in llm.calls[1][1]


def test_give_up_records_error_and_usage(settings, scripted):
    llm = scripted(settings, ["x", "y", "z"])
    with pytest.raises(LLMError) as ei:
        llm.generate("p", Verdict, system="s", tag="judge")
    assert ei.value.usage == Usage(30, 15, 0)
    snap = llm.tracker.snapshot()
    assert snap["errors"] == 1 and snap["billed"]["prompt_tokens"] == 30


def test_fatal_error_not_retried(settings, scripted):
    llm = scripted(settings, [LLMError("401 sai khoá"), GOOD])
    with pytest.raises(LLMError):
        llm.generate("p", Verdict, system="s")
    assert len(llm.calls) == 1


def test_cache_hit_skips_call(settings, scripted):
    cache = LLMCache(settings.cache_dir / "c.sqlite")
    llm = scripted(settings, [GOOD], cache=cache)
    first = llm.generate("p", Verdict, system="s")
    second = llm.generate("p", Verdict, system="s")
    assert not first.cached and second.cached and len(llm.calls) == 1
    assert second.usage == first.usage
    snap = llm.tracker.snapshot()
    assert snap["calls"] == 2 and snap["cached"] == 1 and snap["billed"]["prompt_tokens"] == 10


def test_invalid_output_error_carries_usage():
    e = InvalidOutputError("x", usage=Usage(1, 2, 3))
    assert e.usage.total == 6
