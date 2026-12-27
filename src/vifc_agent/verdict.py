"""Bước phán quyết: mệnh đề + bằng chứng -> nhãn, lý do, ID bằng chứng đã dùng."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from vifc_agent import prompts
from vifc_agent.llm.base import LLMClient, LLMError, Usage
from vifc_agent.prompts import EvidenceItem, FewShotExample
from vifc_agent.schemas import DetailedVerdict, Verdict


@dataclass
class JudgeOutcome:
    verdict: Verdict
    usage: Usage
    latency_s: float
    cached: bool
    error: str | None = None
    dropped_ids: list[str] = field(default_factory=list)  # ID model bịa ra, đã bị loại
    details: list[dict] | None = None                     # chỉ có khi style="facts"
    label_llm: str | None = None                          # nhãn model tự chọn, để so với nhãn do code suy ra


def fallback_verdict(reason: str) -> Verdict:
    return Verdict(rationale=reason, label="NEI", evidence_ids=[], confidence=0.0)


def judge_claim(llm: LLMClient, claim: str, evidence: Sequence[EvidenceItem], *,
                mode: str | None = None, fewshot: Sequence[FewShotExample] = (),
                max_chars: int = 1500, defended: bool = True, style: str = "direct") -> JudgeOutcome:
    mode = mode or ("evidence" if evidence else "closed_book")
    used = list(evidence) if mode == "evidence" else []
    if style == "facts" and mode == "evidence":
        return _judge_facts(llm, claim, used, fewshot, max_chars, defended)
    system = prompts.judge_system(mode, defended)
    prompt = prompts.judge_user(claim, used, fewshot, max_chars, defended)
    try:
        res = llm.generate(prompt, Verdict, system=system, tag=f"judge/{mode}")
    except LLMError as e:
        return JudgeOutcome(fallback_verdict("Không gọi được LLM; mặc định NEI."), e.usage, 0.0, False,
                            error=str(e))
    valid = {ev.id.upper() for ev in used}
    kept = [i for i in res.parsed.evidence_ids if i in valid]
    dropped = [i for i in res.parsed.evidence_ids if i not in valid]
    verdict = res.parsed.model_copy(update={"evidence_ids": kept})
    return JudgeOutcome(verdict, res.usage, res.latency_s, res.cached, None, dropped)


def label_from_details(details: Sequence[dict]) -> str:
    """Luật do code áp dụng: mâu thuẫn -> REFUTED; còn chi tiết không được nhắc tới -> NEI; còn lại SUPPORTED."""
    statuses = {d["status"] for d in details}
    if "CONTRADICTED" in statuses:
        return "REFUTED"
    return "NEI" if "NOT_MENTIONED" in statuses or not statuses else "SUPPORTED"


def _judge_facts(llm, claim, used, fewshot, max_chars, defended) -> JudgeOutcome:
    try:
        res = llm.generate(prompts.judge_user(claim, used, fewshot, max_chars, defended), DetailedVerdict,
                           system=prompts.judge_system("facts", defended), tag="judge/facts")
    except LLMError as e:
        return JudgeOutcome(fallback_verdict("Không gọi được LLM; mặc định NEI."), e.usage, 0.0, False, error=str(e))
    valid = {ev.id.upper() for ev in used}
    details, dropped = [], []
    for d in res.parsed.details:
        kept = [i for i in d.evidence_ids if i in valid]
        dropped += [i for i in d.evidence_ids if i not in valid]
        # khẳng định hay mâu thuẫn mà không chỉ ra được đoạn có thật thì coi như không được nhắc tới
        status = d.status if kept else "NOT_MENTIONED"
        details.append({"detail": d.detail, "status": status, "evidence_ids": kept})
    label = label_from_details(details)
    ids = list(dict.fromkeys(i for d in details if d["status"] != "NOT_MENTIONED" for i in d["evidence_ids"]))
    verdict = Verdict(rationale=res.parsed.rationale, label=label, evidence_ids=ids, confidence=res.parsed.confidence)
    return JudgeOutcome(verdict, res.usage, res.latency_s, res.cached, None, dropped, details, res.parsed.label)
