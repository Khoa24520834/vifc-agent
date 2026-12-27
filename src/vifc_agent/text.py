"""Xử lý văn bản tiếng Việt: chuẩn hoá, tách câu, tách token cho BM25."""

from __future__ import annotations

import re
import unicodedata

# Kiểu bỏ dấu cũ -> mới, chỉ áp dụng khi cụm nguyên âm đứng cuối âm tiết
# (hoà -> hòa, thuý -> thúy) nhưng không đụng tới "hoàn", "quý".
_OLD2NEW = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}
_TONE_RE = re.compile(r"(?<!q)(" + "|".join(map(re.escape, _OLD2NEW)) + r")(?!\w)")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WS_RE = re.compile(r"\s+")

# Từ viết tắt thường gặp trong báo tiếng Việt: dấu chấm sau chúng không kết thúc câu
_ABBR = {
    "tp", "tt", "ths", "ts", "pgs", "gs", "bs", "ls", "ks", "ns", "nsnd", "nsưt",
    "mr", "ms", "mrs", "dr", "st", "q", "p", "tx", "h", "x", "đ", "ubnd", "v.v", "vv",
    "tr", "no", "nxb", "cty", "co", "ltd", "inc",
}
_SENT_END_RE = re.compile(r"([.!?…]+)([\"”’)\]]*)\s+")


def normalize_vi(text: str) -> str:
    """NFC + gộp khoảng trắng. Dùng cho văn bản hiển thị / gửi LLM."""
    if not isinstance(text, str):
        return ""
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def fix_tone_marks(text_lower: str) -> str:
    return _TONE_RE.sub(lambda m: _OLD2NEW[m.group(1)], text_lower)


def normalize_topic(text: str) -> str:
    """Tên chủ đề: gộp biến thể chữ hoa/thường và kiểu bỏ dấu.

    Cột Topic của ViFactCheck là tên chuyên mục của từng báo, viết không thống nhất
    ("THỂ THAO" và "Thể thao", "Văn hoá" và "Văn hóa"). Hàm trả về dạng viết hoa chữ đầu,
    dấu kiểu mới; gọi lại nhiều lần vẫn cho cùng kết quả.
    """
    t = fix_tone_marks(normalize_vi(text).lower())
    return t[:1].upper() + t[1:]


def words(text: str) -> list[str]:
    """Âm tiết đã chuẩn hoá (chữ thường, dấu kiểu mới)."""
    return _WORD_RE.findall(fix_tone_marks(normalize_vi(text).lower()))


def tokenize(text: str, bigrams: bool = True) -> list[str]:
    """Token cho BM25: âm tiết + cặp âm tiết liền kề (xấp xỉ từ ghép tiếng Việt)."""
    ws = words(text)
    if not bigrams or len(ws) < 2:
        return ws
    return ws + [f"{a}_{b}" for a, b in zip(ws, ws[1:])]


def numbers(text: str) -> set[str]:
    """Các con số trong câu, bỏ dấu phân cách nghìn/thập phân để so khớp."""
    return {re.sub(r"[.,]", "", n) for n in _NUM_RE.findall(text or "")}


def split_sentences(text: str, min_words: int = 3) -> list[str]:
    """Tách câu theo dấu kết thúc, tránh tách ở từ viết tắt và chữ cái viết tắt tên."""
    text = normalize_vi(text)
    if not text:
        return []
    out: list[str] = []
    start = 0
    for m in _SENT_END_RE.finditer(text):
        end = m.end()
        before = text[start:m.start()].split()
        last = before[-1].lower().rstrip(".") if before else ""
        nxt = text[end:end + 1]
        if m.group(1) == "." and (last in _ABBR or (len(last) == 1 and last.isalpha())):
            continue
        if nxt and not (nxt.isupper() or nxt.isdigit() or nxt in "\"“‘(["):
            continue
        out.append(text[start:end].strip())
        start = end
    if start < len(text):
        out.append(text[start:].strip())
    # gộp câu quá ngắn vào câu trước
    merged: list[str] = []
    for s in out:
        if merged and len(s.split()) < min_words:
            merged[-1] = f"{merged[-1]} {s}"
        else:
            merged.append(s)
    return merged


def make_passages(sentences: list[str], window: int = 3, stride: int = 2) -> list[tuple[int, int, str]]:
    """Gom câu thành đoạn trượt (start, end, text): `window` câu mỗi đoạn, dịch `stride` câu."""
    if not sentences:
        return []
    out, i = [], 0
    while True:
        j = min(i + window, len(sentences))
        out.append((i, j, " ".join(sentences[i:j])))
        if j >= len(sentences):
            return out
        i += stride


def coverage(reference: str, candidate: str) -> float:
    """Tỉ lệ âm tiết (duy nhất) của reference xuất hiện trong candidate."""
    ref = set(words(reference))
    if not ref:
        return 0.0
    return len(ref & set(words(candidate))) / len(ref)
