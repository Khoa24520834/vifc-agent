"""LLM giả lập bằng luật đơn giản: dùng để kiểm thử toàn bộ đường ống mà không tốn tiền.

Kết quả của mock KHÔNG phải số liệu thí nghiệm; nó chỉ chứng minh chương trình chạy đúng.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from vifc_agent.llm.base import LLMClient, Usage
from vifc_agent.schemas import DetailCheck, DetailedVerdict, EvidenceAssessment, Verdict
from vifc_agent.text import numbers, words

_STOP = set("là của và có các những được trong với cho từ này đó một đã sẽ đang thì mà như khi về để "
            "tại theo nay ở ra vào lại cũng rất nhiều hơn so sau trước bị do nên hay hoặc".split())
_NEG = {"không", "chưa", "chẳng", "chả"}
_CLAIM_RE = re.compile(r"<claim>(.*?)</claim>", re.S)
_EVID_RE = re.compile(r'<evidence id="([^"]+)"[^>]*>(.*?)</evidence>', re.S)


def parse_prompt(prompt: str) -> tuple[str, list[tuple[str, str]]]:
    """Lấy mệnh đề cuối cùng (sau phần ví dụ) và các đoạn bằng chứng phía sau nó."""
    claims = list(_CLAIM_RE.finditer(prompt))
    if not claims:
        return "", []
    last = claims[-1]
    return last.group(1), _EVID_RE.findall(prompt[last.end():])


def _content(text: str) -> set[str]:
    return {w for w in words(text) if w not in _STOP}


def _score(claim: str, ev: str) -> tuple[float, bool]:
    c = _content(claim)
    cov = len(c & _content(ev)) / len(c) if c else 0.0
    c_num, e_num = numbers(claim), numbers(ev)
    num_mismatch = bool(c_num - e_num) and bool(e_num)
    neg_mismatch = bool(_NEG & set(words(claim))) != bool(_NEG & set(words(ev)))
    return cov, num_mismatch or neg_mismatch


def heuristic_verdict(claim: str, evidence: list[tuple[str, str]]) -> Verdict:
    if not evidence:
        return Verdict(rationale="Không có bằng chứng để đối chiếu.", label="NEI", evidence_ids=[],
                       confidence=0.3)
    scored = [(eid, *_score(claim, text)) for eid, text in evidence]
    eid, cov, mismatch = max(scored, key=lambda x: x[1])
    if cov >= 0.6 and not mismatch:
        return Verdict(rationale=f"Đoạn {eid} chứa hầu hết chi tiết của mệnh đề.", label="SUPPORTED",
                       evidence_ids=[eid], confidence=round(cov, 2))
    if cov >= 0.35 and mismatch:
        return Verdict(rationale=f"Đoạn {eid} nói về cùng sự việc nhưng số liệu hoặc phủ định khác.",
                       label="REFUTED", evidence_ids=[eid], confidence=round(cov, 2))
    return Verdict(rationale="Bằng chứng không đề cập đủ chi tiết của mệnh đề.", label="NEI",
                   evidence_ids=[], confidence=round(1 - cov, 2))


def heuristic_assessment(claim: str, evidence: list[tuple[str, str]]) -> EvidenceAssessment:
    scored = [(eid, *_score(claim, text)) for eid, text in evidence]
    relevant = [eid for eid, cov, _ in scored if cov >= 0.3]
    best = max((cov for _, cov, _ in scored), default=0.0)
    if best >= 0.6:
        return EvidenceAssessment(relevant_ids=relevant, sufficient=True, missing_info="", next_query="")
    covered = set().union(*(_content(t) for _, t in evidence)) if evidence else set()
    missing = [w for w in words(claim) if w not in _STOP and w not in covered]
    query = " ".join(missing[:8]) or claim
    return EvidenceAssessment(relevant_ids=relevant, sufficient=False,
                              missing_info="Chưa thấy: " + ", ".join(missing[:8]), next_query=query)


class MockLLM(LLMClient):
    model_name = "mock-heuristic-v1"

    def _call(self, prompt: str, schema: type[BaseModel], system: str) -> tuple[str, Usage]:
        claim, evidence = parse_prompt(prompt)
        if schema is Verdict:
            if "Không có bằng chứng kèm theo" in system:  # cấu hình A: mock không có "kiến thức"
                evidence = []
            obj: BaseModel = heuristic_verdict(claim, evidence)
        elif schema is DetailedVerdict:
            v = heuristic_verdict(claim, evidence)
            status = {"SUPPORTED": "SUPPORTED", "REFUTED": "CONTRADICTED", "NEI": "NOT_MENTIONED"}[v.label]
            obj = DetailedVerdict(details=[DetailCheck(detail=claim[:80], evidence_ids=v.evidence_ids, status=status)],
                                  rationale=v.rationale, label=v.label, confidence=v.confidence)
        elif schema is EvidenceAssessment:
            obj = heuristic_assessment(claim, evidence)
        else:
            raise NotImplementedError(f"MockLLM chưa hỗ trợ schema {schema.__name__}")
        text = obj.model_dump_json()
        return text, Usage(prompt_tokens=(len(system) + len(prompt)) // 4, output_tokens=len(text) // 4)
