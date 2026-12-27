"""Cấu hình D: agent kiểm chứng lặp bằng LangGraph.

    START → retrieve ─┬→ assess → decide ─┬→ rewrite → retrieve (vòng tiếp)
                      └→ judge (không có   └→ judge → END
                         đoạn mới)

Với `read_article=True`, khi bằng chứng chưa đủ mà đã có đoạn liên quan, `decide` chọn đọc cả bài báo đó
(decide → read_article → assess) thay vì viết lại truy vấn; mỗi mệnh đề chỉ đọc một bài. Chỉ khi chưa có đoạn nào
liên quan, tức là truy xuất trượt, agent mới viết lại truy vấn.

Ba câu hỏi phân loại harness (SE373):
- Ai quyết định bước tiếp theo? LLM chỉ ĐỀ XUẤT (bằng chứng đủ chưa, truy vấn mới là gì);
  nút `decide` viết bằng code mới quyết định có đi tiếp hay không.
- Ai giữ trạng thái? Đồ thị LangGraph (`AgentState`), không phải LLM: truy vấn đã dùng, các đoạn đã thấy,
  số vòng, token đã tiêu, nhật ký từng bước.
- Ai dừng vòng lặp? Code, theo 5 điều kiện: (1) đủ bằng chứng, (2) hết số vòng, (3) hết ngân sách token,
  (4) truy vấn lặp lại hoặc không tìm thêm được đoạn mới, (5) lỗi gọi LLM.
  `recursion_limit` của LangGraph là lớp chặn cuối cùng nếu code có lỗi.
"""

from __future__ import annotations

import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from vifc_agent import prompts
from vifc_agent.indexing import retrieval_record
from vifc_agent.llm.base import LLMClient, LLMError, Usage
from vifc_agent.pipelines import Pipeline
from vifc_agent.prompts import EvidenceItem
from vifc_agent.retriever import Hit
from vifc_agent.schemas import EvidenceAssessment, Verdict
from vifc_agent.text import normalize_vi
from vifc_agent.verdict import judge_claim

STOP_REASONS = ("sufficient", "max_rounds", "token_budget", "repeated_query", "no_new_evidence", "article_read",
                "llm_error")


class AgentState(TypedDict, total=False):
    claim: str
    queries: list[str]
    pool: list[dict]            # đoạn đã thấy theo thứ tự phát hiện
    round: int
    last_new: int
    article_read: str | None    # bài đã đọc toàn bộ (read_article)
    details: list[dict] | None
    label_llm: str | None
    relevant: list[str]         # pid được đánh giá là liên quan ở lần đánh giá gần nhất
    assessment: dict | None
    usage: dict
    billed: dict
    llm_calls: int
    cached_calls: int
    llm_latency: float
    retrieval_s: float
    stop_reason: str | None
    error: str | None
    trace: list[dict]
    verdict: dict | None
    final_evidence: list[dict]
    dropped_ids: list[str]
    exclude_article: str | None  # chỉ để few-shot không lấy ví dụ cùng bài báo


def _norm_query(q: str) -> str:
    return " ".join(normalize_vi(q).lower().split())


class FactCheckAgent:
    def __init__(self, llm: LLMClient, retriever, k: int = 5, max_rounds: int = 3, token_budget: int = 20000,
                 assess_max: int = 8, fewshot_selector=None, n_shots: int = 0, judge: str = "direct",
                 read_article: bool = False, article_max: int = 12, judge_max: int = 8):
        self.llm, self.retriever = llm, retriever
        self.k, self.max_rounds, self.token_budget, self.assess_max = k, max_rounds, token_budget, assess_max
        self.selector, self.n_shots = fewshot_selector, n_shots
        self.judge_style, self.read_article = judge, read_article
        self.article_max, self.judge_max = article_max, judge_max
        self.graph = self._build()

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("retrieve", self._retrieve)
        g.add_node("assess", self._assess)
        g.add_node("decide", self._decide)
        g.add_node("rewrite", self._rewrite)
        g.add_node("judge", self._judge)
        g.add_edge(START, "retrieve")
        g.add_conditional_edges("retrieve", lambda s: "judge" if s.get("stop_reason") else "assess",
                                {"assess": "assess", "judge": "judge"})
        g.add_edge("assess", "decide")
        g.add_node("read_article", self._read_article)
        g.add_conditional_edges("decide", self._after_decide,
                                {"rewrite": "rewrite", "read_article": "read_article", "judge": "judge"})
        g.add_conditional_edges("read_article", lambda s: "judge" if s.get("stop_reason") else "assess",
                                {"assess": "assess", "judge": "judge"})
        g.add_edge("rewrite", "retrieve")
        g.add_edge("judge", END)
        return g.compile()

    # ------------------------------------------------------------------ tiện ích
    @staticmethod
    def _account(state: AgentState, usage: Usage, cached: bool, latency: float) -> dict:
        return {"usage": (Usage.from_dict(state["usage"]) + usage).to_dict(),
                "billed": (Usage.from_dict(state["billed"]) + (Usage() if cached else usage)).to_dict(),
                "llm_calls": state["llm_calls"] + 1, "cached_calls": state["cached_calls"] + int(cached),
                "llm_latency": state["llm_latency"] + latency}

    # ------------------------------------------------------------------ các nút
    def _retrieve(self, state: AgentState) -> dict:
        t0 = time.perf_counter()
        query = state["queries"][-1]
        seen = frozenset(p["pid"] for p in state["pool"])
        hits = self.retriever.search(query, k=self.k, exclude=seen)
        rnd = state["round"] + 1
        new = [{"pid": h.pid, "article_id": h.article_id, "text": h.text, "url": h.url,
                "score": round(h.score, 5), "round": rnd} for h in hits]
        upd = {"pool": state["pool"] + new, "round": rnd, "last_new": len(new),
               "retrieval_s": state["retrieval_s"] + time.perf_counter() - t0,
               "trace": state["trace"] + [{"step": "retrieve", "round": rnd, "query": query,
                                           "new_pids": [h.pid for h in hits],
                                           "sources": [h.sources for h in hits]}]}
        if rnd > 1 and not new:
            upd["stop_reason"] = "no_new_evidence"
        return upd

    def _assess(self, state: AgentState) -> dict:
        rel = set(state["relevant"])
        relevant = [p for p in state["pool"] if p["pid"] in rel]
        fresh = [p for p in state["pool"] if p["round"] == state["round"] and p["pid"] not in rel]
        limit = self.assess_max + (self.article_max if state.get("article_read") else 0)
        shown = (relevant + fresh)[:limit]
        id_map = {f"E{i}": p["pid"] for i, p in enumerate(shown, 1)}
        evidence = [EvidenceItem(eid, p["text"], p["url"], p["article_id"]) for eid, p in zip(id_map, shown)]
        prompt = prompts.assess_user(state["claim"], evidence, state["queries"])
        try:
            res = self.llm.generate(prompt, EvidenceAssessment, system=prompts.ASSESS_SYSTEM, tag="agent/assess")
        except LLMError as e:
            upd = self._account(state, e.usage, False, 0.0)
            upd.update({"error": str(e), "stop_reason": "llm_error",
                        "trace": state["trace"] + [{"step": "assess", "round": state["round"], "error": str(e)}]})
            return upd
        a = res.parsed
        rel_pids = [id_map[i] for i in a.relevant_ids if i in id_map]
        upd = self._account(state, res.usage, res.cached, res.latency_s)
        upd.update({"assessment": a.model_dump(), "relevant": rel_pids,
                    "trace": state["trace"] + [{
                        "step": "assess", "round": state["round"], "shown": list(id_map.values()),
                        "relevant": rel_pids, "sufficient": a.sufficient, "missing_info": a.missing_info,
                        "next_query": a.next_query, "tokens": res.usage.total, "cached": res.cached,
                        "hallucinated_ids": [i for i in a.relevant_ids if i not in id_map]}]})
        return upd

    def _decide(self, state: AgentState) -> dict:
        """Code quyết định dừng hay đi tiếp; LLM chỉ góp ý qua `assessment`."""
        if state.get("stop_reason"):
            return {}
        a = state["assessment"] or {}
        used = Usage.from_dict(state["usage"]).total
        previous = {_norm_query(q) for q in state["queries"]}
        nq = _norm_query(a.get("next_query", ""))
        if a.get("sufficient"):
            reason = "sufficient"
        elif state.get("article_read"):
            reason = "article_read"      # đã đọc cả bài liên quan nhất mà vẫn thiếu: nhiều khả năng là NEI
        elif state["round"] >= self.max_rounds:
            reason = "max_rounds"
        elif used >= self.token_budget:
            reason = "token_budget"
        elif self.read_article and state["relevant"]:
            reason = None                # đi đọc bài, không cần truy vấn mới
        elif not nq or nq in previous:
            reason = "repeated_query"
        else:
            reason = None
        return {"stop_reason": reason} if reason else {}

    def _after_decide(self, state: AgentState) -> str:
        if state.get("stop_reason"):
            return "judge"
        return "read_article" if self.read_article and state["relevant"] else "rewrite"

    def _read_article(self, state: AgentState) -> dict:
        """Đọc các đoạn còn lại của bài có nhiều đoạn liên quan nhất (hoà thì lấy bài được tìm thấy trước)."""
        t0 = time.perf_counter()
        rel = set(state["relevant"])
        arts = [p["article_id"] for p in state["pool"] if p["pid"] in rel]
        article = max(dict.fromkeys(arts), key=arts.count)
        seen = {p["pid"] for p in state["pool"]}
        hits = [h for h in self.retriever.article_passages(article) if h.pid not in seen][: self.article_max]
        rnd = state["round"] + 1
        new = [{"pid": h.pid, "article_id": h.article_id, "text": h.text, "url": h.url, "score": 0.0, "round": rnd}
               for h in hits]
        upd = {"pool": state["pool"] + new, "round": rnd, "last_new": len(new), "article_read": article,
               "retrieval_s": state["retrieval_s"] + time.perf_counter() - t0,
               "trace": state["trace"] + [{"step": "read_article", "round": rnd, "article_id": article,
                                           "new_pids": [h.pid for h in hits]}]}
        if not new:
            upd["stop_reason"] = "article_read"
        return upd

    def _rewrite(self, state: AgentState) -> dict:
        nq = " ".join(state["assessment"]["next_query"].split())[:300]
        return {"queries": state["queries"] + [nq],
                "trace": state["trace"] + [{"step": "rewrite", "round": state["round"], "query": nq}]}

    def _judge(self, state: AgentState) -> dict:
        rel = set(state["relevant"])
        chosen = ([p for p in state["pool"] if p["pid"] in rel] or state["pool"])[: self.judge_max if state.get("article_read") else self.k]
        evidence = [EvidenceItem(f"E{i}", p["text"], p["url"], p["article_id"], p["score"])
                    for i, p in enumerate(chosen, 1)]
        shots = []
        if self.selector is not None and self.n_shots > 0:
            shots = [ex for _, ex in self.selector.select(state["claim"], self.n_shots, state.get("exclude_article"))]
        out = judge_claim(self.llm, state["claim"], evidence, mode="evidence", fewshot=shots,
                          style=self.judge_style)
        upd = self._account(state, out.usage, out.cached, out.latency_s)
        upd.update({"details": out.details, "label_llm": out.label_llm, "verdict": out.verdict.model_dump(), "final_evidence": [e.to_dict() for e in evidence],
                    "dropped_ids": out.dropped_ids, "error": state.get("error") or out.error,
                    "trace": state["trace"] + [{"step": "judge", "label": out.verdict.label,
                                                "evidence": [p["pid"] for p in chosen],
                                                "stop_reason": state.get("stop_reason"), "cached": out.cached}]})
        return upd

    # ------------------------------------------------------------------ chạy
    def run(self, claim: str, exclude_article: str | None = None) -> AgentState:
        init: AgentState = {
            "claim": claim, "queries": [claim], "pool": [], "round": 0, "last_new": 0, "relevant": [],
            "assessment": None, "usage": Usage().to_dict(), "billed": Usage().to_dict(), "llm_calls": 0,
            "cached_calls": 0, "llm_latency": 0.0, "retrieval_s": 0.0, "stop_reason": None, "error": None,
            "trace": [], "verdict": None, "final_evidence": [], "dropped_ids": [],
            "exclude_article": exclude_article, "article_read": None, "details": None, "label_llm": None,
        }
        return self.graph.invoke(init, config={"recursion_limit": 5 * self.max_rounds + 15})


class AgentPipeline(Pipeline):
    name = "D"

    def __init__(self, llm, settings, k: int = 5, retriever: str = "hybrid", fewshot: int = 0,
                 max_rounds: int = 3, token_budget: int = 20000, judge: str = "direct",
                 read_article: bool = False, retriever_obj=None, selector=None, **opts):
        super().__init__(llm, settings, k=k, retriever=retriever, fewshot=fewshot, max_rounds=max_rounds,
                         token_budget=token_budget, judge=judge, read_article=read_article, **opts)
        from vifc_agent.retriever import Retriever
        self.retriever = retriever_obj or Retriever.from_settings(settings, mode=retriever)
        if fewshot > 0 and selector is None:
            from vifc_agent.fewshot import FewShotSelector
            selector = FewShotSelector.from_settings(settings)
        self.agent = FactCheckAgent(llm, self.retriever, k=k, max_rounds=max_rounds, token_budget=token_budget,
                                    fewshot_selector=selector, n_shots=fewshot, judge=judge,
                                    read_article=read_article)

    def options(self) -> dict:
        return dict(self.opts) | {"retriever_effective": self.retriever.effective_mode}

    def predict(self, row: dict) -> dict:
        st = self.agent.run(row["claim"], exclude_article=row.get("article_id"))
        v = Verdict(**st["verdict"])
        pool_hits = [Hit(p["pid"], p["article_id"], p["text"], p["url"], p["score"], i)
                     for i, p in enumerate(st["pool"], 1)]
        final_hit = any(e["article_id"] == row.get("article_id") for e in st["final_evidence"])
        extra = {"details": st["details"], "label_llm": st["label_llm"]} if st["details"] is not None else {}
        return extra | {
            "pred": v.label, "confidence": v.confidence, "rationale": v.rationale,
            "evidence": st["final_evidence"], "evidence_ids": v.evidence_ids, "dropped_ids": st["dropped_ids"],
            "usage": st["usage"], "billed": st["billed"], "llm_calls": st["llm_calls"],
            "cached_calls": st["cached_calls"], "latency_s": round(st["llm_latency"] + st["retrieval_s"], 4),
            "error": st["error"],
            "retrieval": retrieval_record(pool_hits, row) | {"final_evidence_hit": final_hit},
            "agent": {"rounds": st["round"], "stop_reason": st["stop_reason"], "queries": st["queries"]},
            "trace": st["trace"],
        }
