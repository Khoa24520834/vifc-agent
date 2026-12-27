import pandas as pd

from vifc_agent.data import (
    dataset_report, find_split_files, load_all, load_or_create_sample, load_split,
    make_synthetic, normalize_frame, report_markdown, stratified_sample,
)
from vifc_agent.labels import LABELS


def test_load_synthetic(settings):
    df = load_all(settings.raw_dir)
    assert len(df) == 27
    assert set(df["label"]) == set(LABELS)
    assert df["uid"].is_unique
    assert set(df["split"]) == {"train", "dev", "test"}
    # 3 mệnh đề của cùng một bài báo có cùng article_id
    assert df.groupby("article_id").size().eq(3).all()


def test_find_split_files_hf_names(tmp_path):
    for name in ("train-00000-of-00001.parquet", "dev-00000-of-00001.parquet",
                 "test-00000-of-00001.parquet", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    found = find_split_files(tmp_path)
    assert [p.name for p in found["dev"]] == ["dev-00000-of-00001.parquet"]
    assert len(found["train"]) == len(found["test"]) == 1


def test_missing_columns_error(tmp_path):
    pd.DataFrame({"foo": [1]}).to_parquet(tmp_path / "test.parquet")
    try:
        load_split("test", tmp_path)
    except ValueError as e:
        assert "Statement" in str(e)
    else:
        raise AssertionError("phải báo thiếu cột")


def test_stratified_sample_proportions_and_determinism():
    df = pd.DataFrame({"label": ["SUPPORTED"] * 50 + ["REFUTED"] * 30 + ["NEI"] * 20, "x": range(100)})
    s1, s2 = stratified_sample(df, 10, seed=1), stratified_sample(df, 10, seed=1)
    assert s1["label"].value_counts().to_dict() == {"SUPPORTED": 5, "REFUTED": 3, "NEI": 2}
    assert s1["x"].tolist() == s2["x"].tolist()
    assert stratified_sample(df, 10, seed=2)["x"].tolist() != s1["x"].tolist()
    assert len(stratified_sample(df, 7, seed=1)) == 7          # phần dư lớn nhất
    assert len(stratified_sample(df, 500, seed=1)) == 100      # n > số dòng: lấy hết


def test_sample_cached_on_disk(settings):
    a = load_or_create_sample(settings, "test", 6)
    b = load_or_create_sample(settings, "test", 6)
    assert a["uid"].tolist() == b["uid"].tolist()
    assert (settings.samples_dir / "test_n6_seed42.uids.txt").exists()
    # mẫu lấy bằng bản cũ (chủ đề chưa gộp biến thể) vẫn được chuẩn hoá khi đọc lại
    path = settings.samples_dir / "test_n6_seed42.parquet"
    old = pd.read_parquet(path)
    old["topic"] = old["topic"].str.upper()
    old.to_parquet(path, index=False)
    assert load_or_create_sample(settings, "test", 6)["topic"].tolist() == a["topic"].tolist()


def test_report(settings):
    df = load_all(settings.raw_dir)
    rep = dataset_report(df)
    assert rep["rows"] == {"train": 12, "dev": 3, "test": 12}
    assert rep["evidence_in_context_rate"] == 1.0
    assert rep["evidence_token_coverage"] == {"mean": 1.0, "share_ge_0_9": 1.0}
    assert rep["leakage"]["test_articles_also_in_train"] == 0
    assert rep["leakage"]["test_rows"] == 12
    assert all(st["p95"] == round(st["p95"], 1) for st in rep["length_words"].values())
    md = report_markdown(rep, synthetic=True)
    assert "GIẢ LẬP" in md and "| test | 12 |" in md and "0 / 12 (0%)" in md

    # biến thể chữ hoa/thường của cùng một chuyên mục được gộp; độ phủ âm tiết tính đúng
    raw = pd.DataFrame({"Statement": ["a b c", "d e f"], "Context": ["x y z", "x  y z"],
                        "Evidence": ["x y", "y z w"], "labels": [0, 2], "Topic": ["THỂ THAO", "Thể thao"]})
    small = normalize_frame(raw, "test")
    assert small["topic"].tolist() == ["Thể thao", "Thể thao"]
    assert small["topic_raw"].tolist() == ["THỂ THAO", "Thể thao"]
    rep2 = dataset_report(small)
    assert (rep2["topics_raw_unique"], rep2["topics_unique"]) == (2, 1)
    assert rep2["evidence_token_coverage"] == {"mean": 0.8333, "share_ge_0_9": 0.5}
    assert "2 giá trị gốc, còn 1 sau khi gộp" in report_markdown(rep2)


def test_make_synthetic_has_original_columns():
    cols = set(make_synthetic()["train"].columns)
    assert {"Statement", "Context", "Evidence", "labels", "Topic", "Url"} <= cols
