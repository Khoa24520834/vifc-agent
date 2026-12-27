"""Nhãn ViFactCheck. Theo mã nguồn gốc: Supported(0), Refuted(1), NEI(2)."""

from __future__ import annotations

LABELS: tuple[str, ...] = ("SUPPORTED", "REFUTED", "NEI")
ID2LABEL = {0: "SUPPORTED", 1: "REFUTED", 2: "NEI"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}
VI_NAMES = {
    "SUPPORTED": "Được hỗ trợ",
    "REFUTED": "Bị bác bỏ",
    "NEI": "Không đủ thông tin",
}

_ALIASES = {
    "SUPPORTED": "SUPPORTED", "SUPPORT": "SUPPORTED", "SUPPORTS": "SUPPORTED",
    "TRUE": "SUPPORTED", "ĐÚNG": "SUPPORTED", "HỖ TRỢ": "SUPPORTED", "ĐƯỢC HỖ TRỢ": "SUPPORTED",
    "REFUTED": "REFUTED", "REFUTE": "REFUTED", "REFUTES": "REFUTED", "FALSE": "REFUTED",
    "SAI": "REFUTED", "BÁC BỎ": "REFUTED", "BỊ BÁC BỎ": "REFUTED",
    "NEI": "NEI", "NOT ENOUGH INFO": "NEI", "NOT ENOUGH INFORMATION": "NEI",
    "NOT_ENOUGH_INFO": "NEI", "NOTENOUGHINFO": "NEI", "UNKNOWN": "NEI",
    "KHÔNG ĐỦ THÔNG TIN": "NEI", "THIẾU THÔNG TIN": "NEI",
}


def normalize_label(value: object) -> str:
    """Chuẩn hoá nhãn từ số (0/1/2), chuỗi số, hoặc tên tiếng Anh/Việt."""
    if isinstance(value, bool):
        raise ValueError(f"Nhãn không hợp lệ: {value!r}")
    if isinstance(value, (int,)) or (hasattr(value, "item") and not isinstance(value, str)):
        try:
            return ID2LABEL[int(value)]  # numpy int cũng đi qua đây
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Nhãn không hợp lệ: {value!r}") from None
    if isinstance(value, float) and value.is_integer():
        return normalize_label(int(value))
    if isinstance(value, str):
        key = " ".join(value.strip().upper().replace("-", " ").split())
        if key.isdigit():
            return normalize_label(int(key))
        if key in _ALIASES:
            return _ALIASES[key]
    raise ValueError(f"Nhãn không hợp lệ: {value!r}")
