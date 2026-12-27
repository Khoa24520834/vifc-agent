"""Cấu hình đọc từ biến môi trường / file .env.

Khoá API chỉ nằm trong .env trên máy người dùng; trường này có repr=False để
không bao giờ bị in ra log hay traceback.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv


def _str(name: str, default: str = "") -> str:
    val = os.getenv(name)
    return default if val is None or val.strip() == "" else val.strip()


def _opt_float(name: str) -> float | None:
    val = _str(name)
    return float(val) if val else None


def _opt_int(name: str) -> int | None:
    val = _str(name)
    return int(val) if val else None


def _int(name: str, default: int) -> int:
    val = _str(name)
    return int(val) if val else default


def _tuple(name: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in _str(name).split(",") if x.strip())


@dataclass(frozen=True)
class Settings:
    root: Path
    llm_backend: str = "mock"
    # OpenRouter (mặc định khuyến nghị)
    openrouter_api_key: str = field(default="", repr=False)
    openrouter_model: str = "google/gemini-3.8-flash"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    reasoning_effort: str | None = None
    provider_order: tuple[str, ...] = ()
    provider_fallbacks: bool = True      # False: chỉ dùng các nhà cung cấp trong provider_order
    # Gemini gọi trực tiếp (dự phòng)
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-3.8-flash"
    thinking_level: str | None = None
    thinking_budget: int | None = None
    temperature: float | None = None
    rpm: int = 60
    max_workers: int = 4
    price_in_per_m: float | None = None
    price_out_per_m: float | None = None
    seed: int = 42
    max_retries: int = 5
    max_output_tokens: int = 4096        # trần mỗi lượt gọi, gồm cả token suy luận; chặn model viết lan man
    request_timeout_s: float = 90.0

    # ---- đường dẫn ----
    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def corpus_dir(self) -> Path:
        return self.data_dir / "corpus"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def cache_dir(self) -> Path:
        return self.root / ".cache"

    @property
    def runs_dir(self) -> Path:
        return self.root / "reports" / "runs"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def model_name(self) -> str:
        if self.llm_backend == "openrouter":
            return self.openrouter_model
        if self.llm_backend == "gemini":
            return self.gemini_model
        return "mock-heuristic-v1"

    def with_overrides(self, **kw) -> "Settings":
        return replace(self, **{k: v for k, v in kw.items() if v is not None})

    @classmethod
    def load(cls, root: str | Path | None = None, env_file: str | Path | None = None) -> "Settings":
        root_path = Path(root or os.getenv("VIFC_ROOT") or Path.cwd()).resolve()
        env_path = Path(env_file) if env_file else root_path / ".env"
        if env_path.exists():
            # override=False: biến đã đặt trong shell được ưu tiên hơn .env
            load_dotenv(env_path, override=False)
        return cls(
            root=root_path,
            llm_backend=_str("LLM_BACKEND", "mock").lower(),
            openrouter_api_key=_str("OPENROUTER_API_KEY"),
            openrouter_model=_str("OPENROUTER_MODEL", "google/gemini-3.8-flash"),
            openrouter_base_url=_str("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
            reasoning_effort=_str("OPENROUTER_REASONING_EFFORT").lower() or None,
            provider_order=_tuple("OPENROUTER_PROVIDER_ORDER"),
            provider_fallbacks=_str("OPENROUTER_ALLOW_FALLBACKS", "true").lower() not in ("false", "0", "no"),
            gemini_api_key=_str("GEMINI_API_KEY"),
            gemini_model=_str("GEMINI_MODEL", "gemini-3.8-flash"),
            thinking_level=_str("GEMINI_THINKING_LEVEL") or None,
            thinking_budget=_opt_int("GEMINI_THINKING_BUDGET"),
            temperature=_opt_float("LLM_TEMPERATURE"),
            rpm=_int("LLM_REQUESTS_PER_MINUTE", 60),
            max_workers=_int("LLM_MAX_WORKERS", 4),
            price_in_per_m=_opt_float("PRICE_INPUT_PER_M_USD"),
            price_out_per_m=_opt_float("PRICE_OUTPUT_PER_M_USD"),
            seed=_int("SEED", 42),
            max_retries=_int("LLM_MAX_RETRIES", 5),
            max_output_tokens=_int("LLM_MAX_OUTPUT_TOKENS", 4096),
        )
