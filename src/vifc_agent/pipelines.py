"""Các cấu hình thí nghiệm. Mỗi pipeline nhận một dòng dữ liệu, trả về bản ghi dự đoán.

A     : không truy xuất (model tự dựa vào kiến thức) — cận dưới
B     : bằng chứng chuẩn (cột Evidence) — cận trên của bước suy luận
B_ctx : toàn bộ bài báo gốc chia đoạn — model phải tự tìm bằng chứng trong bài
C     : RAG một lượt trên kho bài báo (ngày 3–4)
D     : agent lặp LangGraph: chấm bằng chứng, viết lại truy vấn (ngày 5)
"""

from __future__ import annotations

from collections.abc import Sequence

from vifc_agent.llm.base import LLMClient, Usage
from vifc_agent.prompts import EvidenceItem, FewShotExample
from vifc_agent.text import make_passages, split_sentences
from vifc_agent.verdict import JudgeOutcome, judge_claim

DESCRIPTIONS = {
    "A": "Không truy xuất (closed-book)",
    "B": "Bằng chứng chuẩn (gold evidence)",
    "B_ctx": "Toàn bộ bài báo gốc",
    "C": "RAG một lượt",
    "D": "Agent lặp LangGraph (chấm bằng chứng + viết lại truy vấn)",
}


def outcome_fields(out: JudgeOutcome, evidence: Sequence[EvidenceItem]) -> dict:
    extra = {"details": out.details, "label_llm": out.label_llm} if out.details is not None else {}
    return extra | {
        "pred": out.verdict.label, "confidence": out.verdict.confidence, "rationale": out.verdict.rationale,
        "evidence": [e.to_dict() for e in evidence], "evidence_ids": out.verdict.evidence_ids,
        "dropped_ids": out.dropped_ids, "usage": out.usage.to_dict(),
        "billed": (Usage() if out.cached else out.usage).to_dict(), "latency_s": out.latency_s,
        "llm_calls": 1, "cached_calls": int(out.cached), "error": out.error,
    }


class Pipeline:
    name = "?"

    def __init__(self, llm: LLMClient, settings, **opts):
        self.llm, self.settings, self.opts = llm, settings, opts

    @property
    def description(self) -> str:
        return DESCRIPTIONS.get(self.name, self.name)

    def options(self) -> dict:
        return dict(self.opts)

    def predict(self, row: dict) -> dict:
        raise NotImplementedError


class ClosedBookPipeline(Pipeline):
    name = "A"

    def predict(self, row: dict) -> dict:
        return outcome_fields(judge_claim(self.llm, row["claim"], [], mode="closed_book"), [])


class GoldEvidencePipeline(Pipeline):
    name = "B"

    def predict(self, row: dict) -> dict:
        ev = [EvidenceItem("E1", row["evidence"], row.get("url", ""), row.get("article_id"))] if row["evidence"] else []
        return outcome_fields(judge_claim(self.llm, row["claim"], ev, mode="evidence"), ev)


class GoldArticlePipeline(Pipeline):
    name = "B_ctx"

    def predict(self, row: dict) -> dict:
        window = int(self.opts.get("window", 3))
        max_passages = int(self.opts.get("max_passages", 20))
        passages = make_passages(split_sentences(row["context"]), window=window, stride=window)[:max_passages]
        ev = [EvidenceItem(f"E{i}", text, row.get("url", ""), row.get("article_id"))
              for i, (_, _, text) in enumerate(passages, 1)]
        return outcome_fields(judge_claim(self.llm, row["claim"], ev, mode="evidence"), ev)


def make_pipeline(config: str, llm: LLMClient, settings, **opts) -> Pipeline:
    if config == "A":
        return ClosedBookPipeline(llm, settings, **opts)
    if config == "B":
        return GoldEvidencePipeline(llm, settings, **opts)
    if config == "B_ctx":
        return GoldArticlePipeline(llm, settings, **opts)
    if config == "C":
        from vifc_agent.rag import RagPipeline
        return RagPipeline(llm, settings, **opts)
    if config == "D":
        from vifc_agent.agent import AgentPipeline
        return AgentPipeline(llm, settings, **opts)
    raise ValueError(f"Cấu hình không hợp lệ: {config} (chọn {', '.join(DESCRIPTIONS)})")


__all__ = ["DESCRIPTIONS", "FewShotExample", "Pipeline", "make_pipeline", "outcome_fields"]
