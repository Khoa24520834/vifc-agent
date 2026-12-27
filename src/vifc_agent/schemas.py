"""Schema đầu ra có cấu trúc cho các bước gọi LLM (kiểm tra bằng Pydantic)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from vifc_agent.labels import normalize_label

LabelT = Literal["SUPPORTED", "REFUTED", "NEI"]


def _norm_ids(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [v for v in value.replace(";", ",").split(",")]
    out: list[str] = []
    for v in value:
        s = str(v).strip().upper()
        if s and s not in out:
            out.append(s)
    return out


class Verdict(BaseModel):
    """Phán quyết cho một mệnh đề. `rationale` đặt trước `label` để model lập luận trước."""

    rationale: str = Field(description="Lập luận ngắn gọn bằng tiếng Việt, tối đa 3 câu, "
                                       "nêu chi tiết khớp hoặc mâu thuẫn giữa mệnh đề và bằng chứng.")
    label: LabelT = Field(description="SUPPORTED, REFUTED hoặc NEI.")
    evidence_ids: list[str] = Field(description="ID các đoạn bằng chứng đã dùng để kết luận, "
                                                "ví dụ [\"E1\"]. Danh sách rỗng nếu không dùng đoạn nào.")
    confidence: float = Field(description="Độ tin cậy của kết luận, từ 0 đến 1.")

    @field_validator("label", mode="before")
    @classmethod
    def _label(cls, v):
        return normalize_label(v)

    @field_validator("evidence_ids", mode="before")
    @classmethod
    def _ids(cls, v):
        return _norm_ids(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return 0.5
        return min(1.0, max(0.0, x / 100 if x > 1 else x))


class DetailCheck(BaseModel):
    """Kết quả đối chiếu một chi tiết của mệnh đề."""

    detail: str = Field(description="Một chi tiết kiểm chứng được của mệnh đề, viết ngắn gọn.")
    evidence_ids: list[str] = Field(description="ID đoạn nói trực tiếp về chi tiết này; rỗng nếu không có.")
    status: Literal["SUPPORTED", "CONTRADICTED", "NOT_MENTIONED"] = Field(
        description="SUPPORTED: có đoạn khẳng định. CONTRADICTED: có đoạn nói khác, không thể cùng đúng. "
                    "NOT_MENTIONED: không đoạn nào nói tới.")

    @field_validator("evidence_ids", mode="before")
    @classmethod
    def _ids(cls, v):
        return _norm_ids(v)

    @field_validator("status", mode="before")
    @classmethod
    def _status(cls, v):
        return str(v).strip().upper().replace(" ", "_")


class DetailedVerdict(BaseModel):
    """Phán quyết theo từng chi tiết. Nhãn cuối do code suy ra từ `details`; `label` là ý kiến của model để đối chiếu."""

    details: list[DetailCheck] = Field(description="Mọi chi tiết của mệnh đề, từ 1 đến 6 mục.")
    rationale: str = Field(description="Kết luận ngắn gọn bằng tiếng Việt, tối đa 2 câu.")
    label: LabelT = Field(description="SUPPORTED, REFUTED hoặc NEI.")
    confidence: float = Field(description="Độ tin cậy của kết luận, từ 0 đến 1.")

    @field_validator("details")
    @classmethod
    def _not_empty(cls, v):
        if not v:
            raise ValueError("details không được rỗng")
        return v

    @field_validator("label", mode="before")
    @classmethod
    def _label(cls, v):
        return normalize_label(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v):
        return Verdict._conf(v)


class EvidenceAssessment(BaseModel):
    """Đánh giá bằng chứng trong vòng lặp agent (cấu hình D)."""

    relevant_ids: list[str] = Field(description="ID các đoạn liên quan trực tiếp tới mệnh đề.")
    sufficient: bool = Field(description="true nếu các đoạn liên quan đã đủ để kết luận "
                                         "mệnh đề đúng hay sai.")
    missing_info: str = Field(description="Thông tin còn thiếu để kết luận; chuỗi rỗng nếu đã đủ.")
    next_query: str = Field(description="Truy vấn tìm kiếm tiếp theo bằng tiếng Việt, ngắn gọn, "
                                        "khác các truy vấn đã dùng; chuỗi rỗng nếu đã đủ.")

    @field_validator("relevant_ids", mode="before")
    @classmethod
    def _ids(cls, v):
        return _norm_ids(v)


def gemini_json_schema(model: type[BaseModel]) -> dict:
    """JSON Schema gọn cho Gemini: gộp $ref, bỏ title/default, mọi trường đều bắt buộc."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def clean(node, is_props: bool = False):
        if isinstance(node, list):
            return [clean(x) for x in node]
        if not isinstance(node, dict):
            return node
        if is_props:  # khoá là tên thuộc tính, không phải từ khoá schema
            return {k: clean(v) for k, v in node.items()}
        if "$ref" in node:
            return clean(dict(defs[node["$ref"].split("/")[-1]]))
        return {k: clean(v, is_props=(k == "properties")) for k, v in node.items()
                if k not in ("title", "default")}

    out = clean(schema)
    if "properties" in out:
        out["required"] = list(out["properties"])
    return out


def strict_json_schema(model: type[BaseModel]) -> dict:
    """Biến thể cho chế độ strict (OpenAI, OpenRouter): mọi object khai báo additionalProperties=false."""

    def walk(node):
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
            for key, value in node.items():
                if key == "properties":
                    for prop in value.values():
                        walk(prop)
                elif isinstance(value, (dict, list)):
                    walk(value)
        return node

    return walk(gemini_json_schema(model))
