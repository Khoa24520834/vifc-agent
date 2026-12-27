"""Backend OpenRouter: API Chat Completions tương thích OpenAI, đầu ra JSON theo schema.

- `response_format` = json_schema (strict) cùng `provider.require_parameters = true`, nên OpenRouter chỉ
  định tuyến tới nhà cung cấp thực sự hỗ trợ structured outputs.
- Không nhà cung cấp nào nhận json_schema (lỗi nhắc tới schema / không có endpoint phù hợp): tự hạ cấp
  json_schema -> json_object -> chỉ mô tả schema trong prompt. Kết quả vẫn được Pydantic kiểm tra.
- `reasoning.effort` (low/medium/high) chỉ được gửi khi cấu hình; phần suy luận không trả về (exclude).
- Token suy luận được tách khỏi token đầu ra để tính chi phí đúng (cả hai đều tính theo giá output).
"""

from __future__ import annotations

import json
import logging

import httpx
from pydantic import BaseModel

from vifc_agent.llm.base import (
    InvalidOutputError, LLMClient, LLMError, TransientLLMError, Usage, is_network_error, short_message,
)
from vifc_agent.schemas import gemini_json_schema, strict_json_schema

log = logging.getLogger(__name__)
TRANSIENT_CODES = {408, 429, 500, 502, 503, 504, 520, 522, 524, 529}
SCHEMA_MODES = ("json_schema", "json_object", "prompt")
_SCHEMA_HINTS = ("response_format", "json_schema", "schema", "structured", "no endpoints found",
                 "requested parameters", "routing requirements")


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _error_of(resp: httpx.Response) -> tuple[int, str]:
    """(mã lỗi, thông điệp) từ thân phản hồi lỗi dạng {"error": {"code", "message", "metadata"}}."""
    try:
        err = resp.json().get("error") or {}
    except (ValueError, AttributeError):
        return resp.status_code, resp.text[:300]
    code = err.get("code") if isinstance(err.get("code"), int) else resp.status_code
    meta = err.get("metadata") or {}
    detail = meta.get("raw") or meta.get("reason") or ""
    msg = " ".join(f"{err.get('message', '')} {detail}".split())
    return code, msg[:300]


class OpenRouterLLM(LLMClient):
    def __init__(self, settings, cache=None, limiter=None, tracker=None, http: httpx.Client | None = None, **kw):
        super().__init__(settings, cache, limiter, tracker, **kw)
        if not settings.openrouter_api_key:
            raise LLMError("Chưa có OPENROUTER_API_KEY. Sao chép .env.example thành .env rồi điền khoá "
                           "(chỉ lưu trên máy của bạn), hoặc đặt LLM_BACKEND=mock để chạy thử.")
        self.model_name = settings.openrouter_model
        self.schema_mode = 0
        self._headers = {"Authorization": f"Bearer {settings.openrouter_api_key}",
                         "X-Title": "vifc-agent"}
        self._http = http or httpx.Client(base_url=settings.openrouter_base_url,
                                          timeout=settings.request_timeout_s)

    def cache_extra(self) -> dict:
        extra = {"reasoning_effort": self.settings.reasoning_effort,
                 "provider_order": list(self.settings.provider_order)}
        if self.settings.provider_order and not self.settings.provider_fallbacks:
            extra["provider_fallbacks"] = False  # chỉ thêm khi khác mặc định để cache cũ vẫn dùng được
        return extra

    def _body(self, prompt: str, schema: type[BaseModel], system: str, mode: str) -> dict:
        provider: dict = {"require_parameters": True}
        if self.settings.provider_order:
            provider.update(order=list(self.settings.provider_order), allow_fallbacks=self.settings.provider_fallbacks)
        body: dict = {"model": self.model_name, "provider": provider, "max_tokens": self.settings.max_output_tokens,
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if mode == "json_schema":
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": schema.__name__, "strict": True, "schema": strict_json_schema(schema)}}
        else:
            body["messages"][0]["content"] = (system + "\n\nTrả về đúng một đối tượng JSON theo JSON Schema sau, "
                                              "không thêm chữ nào khác:\n"
                                              + json.dumps(gemini_json_schema(schema), ensure_ascii=False))
            if mode == "json_object":
                body["response_format"] = {"type": "json_object"}
        if self.settings.reasoning_effort:
            body["reasoning"] = {"effort": self.settings.reasoning_effort, "exclude": True}
        if self.settings.temperature is not None:
            body["temperature"] = self.settings.temperature
        return body

    def _call(self, prompt: str, schema: type[BaseModel], system: str) -> tuple[str, Usage]:
        while True:
            mode = SCHEMA_MODES[self.schema_mode]
            try:
                resp = self._http.post("/chat/completions", json=self._body(prompt, schema, system, mode),
                                       headers=self._headers)
            except Exception as e:
                if is_network_error(e):
                    raise TransientLLMError(f"Lỗi mạng: {type(e).__name__}: {short_message(e)}") from e
                raise LLMError(f"Lỗi không xác định khi gọi OpenRouter: {type(e).__name__}: "
                               f"{short_message(e)}") from e
            if resp.status_code != 200:
                code, msg = _error_of(resp)
                if self._should_downgrade(resp.status_code, msg):
                    continue
                self._raise_for(resp.status_code, msg, _retry_after(resp))
            try:
                data = resp.json()
            except ValueError as e:
                raise TransientLLMError(f"OpenRouter trả về dữ liệu không phải JSON: {resp.text[:200]}") from e
            if data.get("error"):  # lỗi của nhà cung cấp nằm trong thân phản hồi 200
                code, msg = _error_of(resp)
                if self._should_downgrade(code, msg):
                    continue
                self._raise_for(code, msg, _retry_after(resp))
            return self._extract(data)

    def _should_downgrade(self, status: int, msg: str) -> bool:
        low = msg.lower()
        if status in (400, 404, 422, 503) and any(h in low for h in _SCHEMA_HINTS) \
                and self.schema_mode < len(SCHEMA_MODES) - 1:
            self.schema_mode += 1
            log.warning("OpenRouter không nhận chế độ '%s' (%s %s), chuyển sang '%s'",
                        SCHEMA_MODES[self.schema_mode - 1], status, msg[:120], SCHEMA_MODES[self.schema_mode])
            return True
        return False

    @staticmethod
    def _raise_for(status: int, msg: str, retry_after: float | None) -> None:
        low = msg.lower()
        if any(h in low for h in ("no endpoints found", "requested parameters", "routing requirements")):
            raise LLMError(f"OpenRouter lỗi {status} (không nhà cung cấp nào của model hỗ trợ đủ tham số; thử để "
                           f"trống OPENROUTER_REASONING_EFFORT hoặc đổi model): {msg}")
        if status in TRANSIENT_CODES or (status == 402 and retry_after):
            raise TransientLLMError(f"OpenRouter {status}: {msg}", retry_after=retry_after)
        if status == 403 and "region" in low:
            raise LLMError(f"OpenRouter lỗi 403 (model không phục vụ vùng của địa chỉ mạng đang dùng; kiểm tra VPN hoặc "
                           f"proxy đang bật, xem README mục xử lý sự cố): {msg}")
        hints = {401: "khoá API sai, bị tắt hoặc hết hạn",
                 402: "hết credit hoặc khoá đã chạm giới hạn chi tiêu",
                 403: "bị chặn bởi kiểm duyệt, guardrail hoặc ngân sách",
                 404: "không tìm thấy model; kiểm tra OPENROUTER_MODEL"}
        hint = f" ({hints[status]})" if status in hints else ""
        raise LLMError(f"OpenRouter lỗi {status}{hint}: {msg}")

    @staticmethod
    def _extract(data: dict) -> tuple[str, Usage]:
        u = data.get("usage") or {}
        reasoning = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        completion = int(u.get("completion_tokens") or 0)
        usage = Usage(prompt_tokens=int(u.get("prompt_tokens") or 0),
                      output_tokens=max(0, completion - reasoning), thinking_tokens=reasoning)
        choices = data.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        content = message.get("content")
        if isinstance(content, list):  # một số nhà cung cấp trả về danh sách các phần
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        reason = choices[0].get("finish_reason") if choices else None
        if reason == "length":
            raise InvalidOutputError("Phản hồi bị cắt vì chạm trần LLM_MAX_OUTPUT_TOKENS", usage=usage)
        if not content:
            raise InvalidOutputError(f"Phản hồi rỗng (finish_reason={reason})", usage=usage)
        return content, usage
