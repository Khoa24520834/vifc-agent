import numpy as np
import pytest

from vifc_agent.labels import normalize_label
from vifc_agent.text import (
    coverage, fix_tone_marks, normalize_topic, numbers, split_sentences, tokenize, words,
)


@pytest.mark.parametrize("raw,expected", [
    (0, "SUPPORTED"), (1, "REFUTED"), (2, "NEI"), (np.int64(1), "REFUTED"), ("2", "NEI"),
    ("supported", "SUPPORTED"), ("Refuted", "REFUTED"), ("NOT ENOUGH INFO", "NEI"),
    ("not-enough-info", "NEI"), ("Bị bác bỏ", "REFUTED"), (1.0, "REFUTED"),
])
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected


@pytest.mark.parametrize("bad", [3, -1, "maybe", None, True])
def test_normalize_label_rejects(bad):
    with pytest.raises(ValueError):
        normalize_label(bad)


def test_tone_marks_only_at_syllable_end():
    assert fix_tone_marks("hoà bình") == "hòa bình"
    assert fix_tone_marks("thuý") == "thúy"
    assert fix_tone_marks("hoàn thành") == "hoàn thành"   # có phụ âm cuối: giữ nguyên
    assert fix_tone_marks("quý") == "quý"                 # "qu" là phụ âm: giữ nguyên
    assert words("Khoẻ mạnh") == words("khỏe mạnh")
    # tên chủ đề: gộp chữ hoa/thường và kiểu bỏ dấu, gọi lại không đổi
    assert normalize_topic("THỂ THAO") == normalize_topic(" Thể  thao ") == "Thể thao"
    assert normalize_topic("Văn hoá") == normalize_topic("VĂN HÓA") == "Văn hóa"
    assert normalize_topic("ĐÔ THỊ") == "Đô thị"
    assert normalize_topic(normalize_topic("AN NINH TRẬT TỰ")) == "An ninh trật tự"
    assert normalize_topic("") == ""


def test_tokenize_and_numbers():
    toks = tokenize("Thành phố Hải Minh")
    assert "thành" in toks and "hải_minh" in toks
    assert numbers("đạt 18.500 thí sinh, 4,2 tỉ USD") == {"18500", "42"}


def test_split_sentences_handles_abbreviations():
    text = ("Ông Nguyễn V. An làm việc tại TP. Hồ Chí Minh từ năm 2020. Kim ngạch đạt 4,2 tỉ USD. "
            "Ngắn quá. Câu cuối cùng không có dấu chấm")
    sents = split_sentences(text)
    assert sents[0].startswith("Ông Nguyễn V. An") and sents[0].endswith("năm 2020.")
    assert sents[1] == "Kim ngạch đạt 4,2 tỉ USD. Ngắn quá."  # câu < 3 từ được gộp
    assert sents[-1] == "Câu cuối cùng không có dấu chấm"


def test_coverage():
    assert coverage("lọc 200 lít nước", "Thiết bị lọc 200 lít nước mỗi ngày") == 1.0
    assert coverage("", "abc") == 0.0
