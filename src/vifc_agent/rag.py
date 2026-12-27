"""Cấu hình C: RAG một lượt — truy xuất top-k đoạn bằng chính câu mệnh đề, rồi phán quyết."""

from __future__ import annotations

import time

from vifc_agent.indexing import retrieval_record
from vifc_agent.pipelines import Pipeline, outcome_fields
from vifc_agent.verdict import judge_claim


class RagPipeline(Pipeline):
    name = "C"

    def __init__(self, llm, settings, k: int = 5, retriever: str = "hybrid", fewshot: int = 0,
                 judge: str = "direct", retriever_obj=None, selector=None, **opts):
        super().__init__(llm, settings, k=k, retriever=retriever, fewshot=fewshot, judge=judge, **opts)
        from vifc_agent.retriever import Retriever
        self.k, self.n_shots, self.judge = k, fewshot, judge
        self.retriever = retriever_obj or Retriever.from_settings(settings, mode=retriever)
        if fewshot > 0 and selector is None:
            from vifc_agent.fewshot import FewShotSelector
            selector = FewShotSelector.from_settings(settings)
        self.selector = selector

    @property
    def description(self) -> str:
        return f"{super().description} ({self.retriever.effective_mode})"

    def options(self) -> dict:
        out = dict(self.opts)
        out["retriever_effective"] = self.retriever.effective_mode
        if self.selector is not None:
            out["fewshot_method"] = self.selector.method
        return out

    def predict(self, row: dict) -> dict:
        t0 = time.perf_counter()
        hits = self.retriever.search(row["claim"], k=max(self.k, 10))  # lấy 10 để đo Hit@10
        evidence = [h.to_evidence(f"E{i}") for i, h in enumerate(hits[: self.k], 1)]
        shots = self.selector.select(row["claim"], self.n_shots, row.get("article_id")) if self.selector else []
        prep_s = time.perf_counter() - t0
        out = judge_claim(self.llm, row["claim"], evidence, mode="evidence", fewshot=[ex for _, ex in shots],
                          style=self.judge)
        rec = outcome_fields(out, evidence)
        rec["latency_s"] = round(out.latency_s + prep_s, 4)
        rec["retrieval"] = retrieval_record(hits, row) | {
            "final_evidence_hit": any(e.article_id == row.get("article_id") for e in evidence)}
        rec["fewshot_uids"] = [uid for uid, _ in shots]
        return rec
