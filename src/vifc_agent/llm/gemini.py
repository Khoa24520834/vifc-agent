"""Backend Gemini qua SDK google-genai, đầu ra JSON theo schema.

Nếu API từ chối schema (lỗi 400 nhắc tới schema), backend tự hạ cấp:
response_json_schema -> response_schema (SDK tự chuyển) -> chỉ JSON mode + schema trong prompt.
"""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel

from vifc_agent.llm.base import InvalidOutputError, LLMClient, LLMError, TransientLLMError, Usage
from vifc_agent.llm.base import is_network_error as _is_network_error
from vifc_agent.llm.base import short_message as _err_message
from vifc_agent.schemas import gemini_json_schema

log = logging.getLogger(__name__)
TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}
SCHEMA_MODES = ("json_schema", "sdk_schema", "prompt")


class GeminiLLM(LLMClient):
    def __init__(self, settings, cache=None, limiter=None, tracker=None, client=None, **kw):
        super().__init__(settings, cache, limiter, tracker, **kw)
        self.model_name = settings.gemini_model
        self.schema_mode = 0
        if client is None:
            if not settings.gemini_api_key:
                raise LLMError("Chưa có GEMINI_API_KEY. Sao chép .env.example thành .env rồi điền khoá "
                               "(chỉ lưu trên máy của bạn), hoặc đặt LLM_BACKEND=mock để chạy thử.")
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=settings.gemini_api_key,
                                  http_options=types.HttpOptions(timeout=int(settings.request_timeout_s * 1000)))
        self._client = client

    def cache_extra(self) -> dict:
        return {"thinking_level": self.settings.thinking_level,
                "thinking_budget": self.settings.thinking_budget}

    def _config(self, schema: type[BaseModel], system: str, mode: str):
        from google.genai import types
        kw: dict = {"system_instruction": system, "response_mime_type": "application/json",
                    "max_output_tokens": self.settings.max_output_tokens}
        if self.settings.temperature is not None:
            kw["temperature"] = self.settings.temperature
        if self.settings.thinking_level:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=self.settings.thinking_level)
        elif self.settings.thinking_budget is not None:
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=self.settings.thinking_budget)
        if mode == "json_schema":
            kw["response_json_schema"] = gemini_json_schema(schema)
        elif mode == "sdk_schema":
            kw["response_schema"] = schema
        else:
            kw["system_instruction"] = (system + "\n\nTrả về đúng một đối tượng JSON theo JSON Schema sau:\n"
                                        + json.dumps(gemini_json_schema(schema), ensure_ascii=False))
        return types.GenerateContentConfig(**kw)

    def _call(self, prompt: str, schema: type[BaseModel], system: str) -> tuple[str, Usage]:
        from google.genai import errors
        while True:
            mode = SCHEMA_MODES[self.schema_mode]
            try:
                resp = self._client.models.generate_content(
                    model=self.model_name, contents=prompt, config=self._config(schema, system, mode))
            except errors.APIError as e:
                code = getattr(e, "code", None)
                msg = _err_message(e)
                if code in TRANSIENT_CODES:
                    raise TransientLLMError(f"Gemini {code}: {msg}") from e
                if code == 400 and "schema" in msg.lower() and self.schema_mode < len(SCHEMA_MODES) - 1:
                    self.schema_mode += 1
                    log.warning("API từ chối chế độ schema '%s', chuyển sang '%s'", mode,
                                SCHEMA_MODES[self.schema_mode])
                    continue
                raise LLMError(f"Gemini lỗi {code}: {msg}") from e
            except Exception as e:
                if _is_network_error(e):  # timeout, mất kết nối, proxy...: thử lại có backoff
                    raise TransientLLMError(f"Lỗi mạng: {type(e).__name__}: {_err_message(e)}") from e
                raise LLMError(f"Lỗi không xác định khi gọi Gemini: {type(e).__name__}: {_err_message(e)}") from e
            return self._extract(resp)

    @staticmethod
    def _extract(resp) -> tuple[str, Usage]:
        um = getattr(resp, "usage_metadata", None)
        usage = Usage(prompt_tokens=getattr(um, "prompt_token_count", None) or 0,
                      output_tokens=getattr(um, "candidates_token_count", None) or 0,
                      thinking_tokens=getattr(um, "thoughts_token_count", None) or 0)
        try:
            text = resp.text
        except Exception:  # SDK có thể ném lỗi khi phản hồi bị chặn
            text = None
        if not text:
            cands = getattr(resp, "candidates", None) or []
            reason = getattr(cands[0], "finish_reason", None) if cands else None
            raise InvalidOutputError(f"Phản hồi rỗng (finish_reason={reason})", usage=usage)
        return text, usage
