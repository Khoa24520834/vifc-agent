"""Lớp LLM dùng chung: cache, giới hạn tốc độ, thử lại có backoff, kiểm tra schema, đếm token."""

from __future__ import annotations

import json
import logging
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from vifc_agent.schemas import gemini_json_schema

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class Usage:
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.prompt_tokens + other.prompt_tokens,
                     self.output_tokens + other.output_tokens,
                     self.thinking_tokens + other.thinking_tokens)

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.output_tokens + self.thinking_tokens

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Usage":
        d = d or {}
        return cls(int(d.get("prompt_tokens", 0)), int(d.get("output_tokens", 0)),
                   int(d.get("thinking_tokens", 0)))


class LLMError(RuntimeError):
    """Lỗi gọi LLM không phục hồi được."""

    def __init__(self, message: str, usage: Usage | None = None):
        super().__init__(message)
        self.usage = usage or Usage()


class TransientLLMError(LLMError):
    """Lỗi tạm thời (429, 5xx, timeout): thử lại sau. `retry_after` = số giây máy chủ yêu cầu chờ."""

    def __init__(self, message: str, usage: Usage | None = None, retry_after: float | None = None):
        super().__init__(message, usage)
        self.retry_after = retry_after


class InvalidOutputError(LLMError):
    """Model trả về nội dung rỗng hoặc sai schema."""


def short_message(e: Exception) -> str:
    msg = getattr(e, "message", None) or str(e)
    return " ".join(str(msg).split())[:300]


_NETWORK_BASES = {
    ("httpx", "TransportError"), ("httpx2", "TransportError"),  # SDK Gemini mới dùng httpx2
    ("requests", "ConnectionError"), ("requests", "Timeout"),
    ("aiohttp", "ClientConnectionError"),
}


def is_network_error(e: Exception) -> bool:
    """Nhận diện lỗi tầng mạng theo lớp gốc, không phụ thuộc thư viện HTTP đang dùng."""
    if isinstance(e, (TimeoutError, ConnectionError)):
        return True
    return any((k.__module__.split(".")[0], k.__name__) in _NETWORK_BASES for k in type(e).__mro__)


@dataclass
class LLMResult(Generic[T]):
    parsed: T
    raw_text: str
    usage: Usage
    latency_s: float
    cached: bool
    model: str
    attempts: int = 1


@dataclass
class _TagStats:
    calls: int = 0
    cached: int = 0
    errors: int = 0
    billed: Usage = field(default_factory=Usage)
    total: Usage = field(default_factory=Usage)


class UsageTracker:
    """Cộng dồn số lượt gọi và token theo từng bước (tag). An toàn với nhiều luồng."""

    def __init__(self):
        self._lock = threading.Lock()
        self._by_tag: dict[str, _TagStats] = {}

    def _get(self, tag: str) -> _TagStats:
        return self._by_tag.setdefault(tag, _TagStats())

    def record(self, tag: str, usage: Usage, cached: bool) -> None:
        with self._lock:
            st = self._get(tag)
            st.calls += 1
            st.total += usage
            if cached:
                st.cached += 1
            else:
                st.billed += usage

    def record_error(self, tag: str, billed: Usage) -> None:
        with self._lock:
            st = self._get(tag)
            st.errors += 1
            st.billed += billed
            st.total += billed

    def snapshot(self) -> dict:
        with self._lock:
            by_tag = {t: {"calls": s.calls, "cached": s.cached, "errors": s.errors,
                          "billed": s.billed.to_dict(), "total": s.total.to_dict()}
                      for t, s in self._by_tag.items()}
            billed = sum((s.billed for s in self._by_tag.values()), Usage())
            calls = sum(s.calls for s in self._by_tag.values())
            cached = sum(s.cached for s in self._by_tag.values())
            errors = sum(s.errors for s in self._by_tag.values())
        return {"calls": calls, "cached": cached, "errors": errors,
                "billed": billed.to_dict(), "by_tag": by_tag}


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> str | None:
    """Lấy đối tượng JSON ngoài cùng trong văn bản (bỏ ```json ... ``` nếu có)."""
    if not text:
        return None
    stripped = _FENCE_RE.sub("", text.strip())
    start, end = stripped.find("{"), stripped.rfind("}")
    return stripped[start:end + 1] if 0 <= start < end else None


REPAIR_NOTE = ("\n\nLưu ý: lần trả lời trước không đúng định dạng. Chỉ trả về MỘT đối tượng JSON "
               "hợp lệ đúng schema, không thêm chữ nào khác.")


class LLMClient(ABC):
    model_name: str = "base"
    max_repairs: int = 2

    def __init__(self, settings, cache=None, limiter=None, tracker: UsageTracker | None = None,
                 sleep=time.sleep):
        self.settings = settings
        self.cache = cache
        self.limiter = limiter
        self.tracker = tracker or UsageTracker()
        self._sleep = sleep

    # ---- phần backend cài đặt ----
    @abstractmethod
    def _call(self, prompt: str, schema: type[BaseModel], system: str) -> tuple[str, Usage]:
        """Gọi model một lần, trả về (văn bản JSON, usage). Ném TransientLLMError/LLMError."""

    def cache_extra(self) -> dict:
        """Tham số ảnh hưởng tới đầu ra, đưa vào khoá cache."""
        return {}

    # ---- API chung ----
    def cache_key(self, prompt: str, schema: type[BaseModel], system: str) -> str:
        from vifc_agent.llm.cache import LLMCache
        schema_json = json.dumps(gemini_json_schema(schema), sort_keys=True, ensure_ascii=False)
        return LLMCache.make_key(self.model_name, system, prompt, schema.__name__, schema_json,
                                 self.settings.temperature, self.cache_extra())

    @staticmethod
    def parse(text: str, schema: type[T]) -> T:
        try:
            return schema.model_validate_json(text)
        except ValidationError as first:
            candidate = extract_json(text)
            if candidate and candidate != text:
                try:
                    return schema.model_validate_json(candidate)
                except ValidationError as e:
                    raise InvalidOutputError(f"Sai schema: {str(e)[:300]}") from e
            raise InvalidOutputError(f"Sai schema: {str(first)[:300]}") from first

    def _backoff(self, attempt: int, retry_after: float | None = None) -> None:
        delay = min(60.0, 2.0 ** (attempt - 1)) + random.uniform(0, 1)
        if retry_after:  # tôn trọng header Retry-After của máy chủ (tối đa 60 giây)
            delay = max(delay, min(60.0, float(retry_after)))
        log.warning("Lỗi tạm thời, thử lại sau %.1fs (lần %d)", delay, attempt)
        self._sleep(delay)

    def generate(self, prompt: str, schema: type[T], *, system: str, tag: str = "llm",
                 use_cache: bool = True) -> LLMResult[T]:
        key = self.cache_key(prompt, schema, system)
        if use_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                try:
                    parsed = self.parse(hit["response"], schema)
                except InvalidOutputError:
                    self.cache.delete(key)  # bản ghi hỏng: gọi lại
                else:
                    usage = Usage(hit["prompt_tokens"], hit["output_tokens"], hit["thinking_tokens"])
                    self.tracker.record(tag, usage, cached=True)
                    return LLMResult(parsed, hit["response"], usage, hit["latency"], True, self.model_name)

        t0 = time.perf_counter()
        billed = Usage()
        transient_left, repairs_left = self.settings.max_retries, self.max_repairs
        attempts, note, last_err = 0, "", None
        while True:
            attempts += 1
            if self.limiter is not None:
                self.limiter.acquire()
            try:
                text, usage = self._call(prompt + note, schema, system)
                billed += usage
                parsed = self.parse(text, schema)
            except TransientLLMError as e:
                billed += e.usage
                last_err = e
                if transient_left <= 0:
                    break
                transient_left -= 1
                self._backoff(attempts, e.retry_after)
                continue
            except InvalidOutputError as e:
                billed += e.usage
                last_err = e
                if repairs_left <= 0:
                    break
                repairs_left -= 1
                note = REPAIR_NOTE
                continue
            except LLMError as e:
                billed += e.usage
                last_err = e
                break
            latency = time.perf_counter() - t0
            if self.cache is not None:
                self.cache.put(key, model=self.model_name, tag=tag, response=text,
                               prompt_tokens=billed.prompt_tokens, output_tokens=billed.output_tokens,
                               thinking_tokens=billed.thinking_tokens, latency=latency)
            self.tracker.record(tag, billed, cached=False)
            return LLMResult(parsed, text, billed, latency, False, self.model_name, attempts)

        self.tracker.record_error(tag, billed)
        raise LLMError(f"Gọi LLM thất bại sau {attempts} lần: {last_err}", usage=billed) from last_err
