from __future__ import annotations

from vifc_agent.llm.base import LLMClient, LLMResult, UsageTracker
from vifc_agent.llm.cache import LLMCache
from vifc_agent.llm.ratelimit import RateLimiter

BACKENDS = ("openrouter", "gemini", "mock")


def make_llm(settings, *, use_cache: bool = True, tracker: UsageTracker | None = None) -> LLMClient:
    cache = LLMCache(settings.cache_dir / "llm_cache.sqlite") if use_cache else None
    if settings.llm_backend == "openrouter":
        from vifc_agent.llm.openrouter import OpenRouterLLM
        return OpenRouterLLM(settings, cache, RateLimiter(settings.rpm), tracker)
    if settings.llm_backend == "gemini":
        from vifc_agent.llm.gemini import GeminiLLM
        return GeminiLLM(settings, cache, RateLimiter(settings.rpm), tracker)
    if settings.llm_backend == "mock":
        from vifc_agent.llm.mock import MockLLM
        return MockLLM(settings, cache, None, tracker)
    raise ValueError(f"LLM_BACKEND không hợp lệ: {settings.llm_backend!r} (chọn {', '.join(BACKENDS)})")


def ping(settings) -> LLMResult:
    """Gọi thật một lần (không qua cache) để biết khoá, mạng và model dùng được. Lỗi thì ném LLMError."""
    from vifc_agent import prompts
    from vifc_agent.prompts import EvidenceItem
    from vifc_agent.schemas import Verdict
    ev = [EvidenceItem("E1", "Hà Nội là thủ đô của Việt Nam.")]
    return make_llm(settings, use_cache=False).generate(
        prompts.judge_user("Hà Nội là thủ đô của Việt Nam.", ev), Verdict,
        system=prompts.judge_system("evidence", True), tag="ping")
