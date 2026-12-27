"""Đọc, chuẩn hoá, lấy mẫu và thống kê dữ liệu ViFactCheck.

Cột gốc trên Hugging Face (tranthaihoa/vifactcheck): Statement, Context, Evidence,
Topic, Author, Url, labels (0/1/2), annotation_id, index, Unnamed: 0.
Sau chuẩn hoá: claim, context, evidence, label (SUPPORTED/REFUTED/NEI), topic,
author, url, split, uid, article_id.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from vifc_agent.labels import LABELS, normalize_label
from vifc_agent.text import normalize_topic, normalize_vi, words

SPLITS = ("train", "dev", "test")
_SPLIT_ALIASES = {"train": "train", "dev": "dev", "validation": "dev", "valid": "dev",
                  "val": "dev", "test": "test"}
_SPLIT_RE = re.compile(r"(?:^|[^a-z])(train|dev|validation|valid|val|test)(?:[^a-z]|$)")
COLMAP = {
    "Statement": "claim", "Context": "context", "Evidence": "evidence", "labels": "label",
    "Topic": "topic", "Author": "author", "Url": "url", "annotation_id": "annotation_id",
}
SYNTHETIC_MARKER = "SYNTHETIC.txt"


def article_id_of(context: str) -> str:
    return hashlib.sha1(normalize_vi(context).encode("utf-8")).hexdigest()[:16]


def find_split_files(raw_dir: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {s: [] for s in SPLITS}
    for path in sorted(Path(raw_dir).rglob("*")):
        if path.suffix.lower() not in {".parquet", ".csv"}:
            continue
        m = _SPLIT_RE.search(path.stem.lower())
        if m:
            found[_SPLIT_ALIASES[m.group(1)]].append(path)
    return found


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def normalize_frame(df: pd.DataFrame, split: str) -> pd.DataFrame:
    missing = [c for c in ("Statement", "Context", "labels") if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột {missing} trong split {split}. Cột hiện có: {list(df.columns)}")
    out = df.rename(columns=COLMAP)
    keep = [c for c in COLMAP.values() if c in out.columns]
    out = out[keep].copy()
    for col in ("claim", "context", "evidence", "topic", "author", "url"):
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str).map(normalize_vi)
    out["topic_raw"] = out["topic"]
    out["topic"] = out["topic"].map(normalize_topic)
    out["label"] = out["label"].map(normalize_label)
    out["split"] = split
    out = out.reset_index(drop=True)
    out["uid"] = [f"{split}-{i:05d}" for i in range(len(out))]
    out["article_id"] = out["context"].map(article_id_of)
    cols = ["uid", "split", "claim", "label", "evidence", "context", "topic", "topic_raw", "url",
            "author", "article_id"] + (["annotation_id"] if "annotation_id" in out.columns else [])
    return out[cols]


def load_split(split: str, raw_dir: Path) -> pd.DataFrame:
    files = find_split_files(raw_dir)[split]
    if not files:
        raise FileNotFoundError(
            f"Không tìm thấy file cho split '{split}' trong {raw_dir}. "
            "Hãy đặt file parquet ViFactCheck (tên chứa train/dev/test) vào thư mục này, "
            "hoặc chạy `vifc make-synthetic` để tạo dữ liệu giả lập."
        )
    return normalize_frame(pd.concat([_read(p) for p in files], ignore_index=True), split)


def load_all(raw_dir: Path) -> pd.DataFrame:
    frames = [load_split(s, raw_dir) for s, files in find_split_files(raw_dir).items() if files]
    if not frames:
        load_split("test", raw_dir)  # ném lỗi có hướng dẫn
    return pd.concat(frames, ignore_index=True)


def is_synthetic(raw_dir: Path) -> bool:
    return (Path(raw_dir) / SYNTHETIC_MARKER).exists()


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 42, by: str = "label") -> pd.DataFrame:
    """Lấy mẫu phân tầng theo nhãn (chia tỉ lệ bằng phương pháp phần dư lớn nhất), xác định."""
    if n >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    counts = df[by].value_counts().sort_index()
    quotas = counts / counts.sum() * n
    alloc = np.floor(quotas).astype(int)
    remainder = n - int(alloc.sum())
    for key in (quotas - alloc).sort_values(ascending=False, kind="mergesort").index[:remainder]:
        alloc[key] += 1
    parts = [df[df[by] == key].sample(n=int(k), random_state=seed) for key, k in alloc.items() if k > 0]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def sample_path(settings, split: str, n: int, seed: int) -> Path:
    return settings.samples_dir / f"{split}_n{n}_seed{seed}.parquet"


def load_or_create_sample(settings, split: str, n: int, seed: int | None = None) -> pd.DataFrame:
    seed = settings.seed if seed is None else seed
    path = sample_path(settings, split, n, seed)
    if path.exists():
        df = pd.read_parquet(path)
        if "topic" in df.columns:  # mẫu lấy bằng bản cũ: chủ đề chưa được gộp biến thể
            df["topic"] = df["topic"].fillna("").astype(str).map(normalize_topic)
        return df
    df = stratified_sample(load_split(split, settings.raw_dir), n, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    path.with_suffix(".uids.txt").write_text("\n".join(df["uid"]), encoding="utf-8")
    return df


# ---------------------------------------------------------------- thống kê

def _length_stats(series: pd.Series) -> dict:
    lens = series.map(lambda s: len(s.split()))
    return {"mean": round(float(lens.mean()), 1), "median": float(lens.median()),
            "p95": round(float(lens.quantile(0.95)), 1), "max": int(lens.max())}


def dataset_report(df: pd.DataFrame) -> dict:
    rep: dict = {"rows": {s: int((df["split"] == s).sum()) for s in SPLITS if (df["split"] == s).any()}}
    rep["labels"] = {
        s: {lab: int(((df["split"] == s) & (df["label"] == lab)).sum()) for lab in LABELS}
        for s in rep["rows"]
    }
    rep["topics"] = df["topic"].value_counts().head(15).to_dict()
    rep["topics_unique"] = int(df["topic"].nunique())
    if "topic_raw" in df.columns:
        rep["topics_raw_unique"] = int(df["topic_raw"].nunique())
    rep["length_words"] = {c: _length_stats(df[c]) for c in ("claim", "evidence", "context")}
    rep["empty_values"] = {c: int((df[c].str.len() == 0).sum()) for c in ("claim", "evidence", "context", "url")}
    rep["empty_evidence_by_label"] = {lab: int(((df["label"] == lab) & (df["evidence"].str.len() == 0)).sum())
                                      for lab in LABELS}
    rep["unique_articles"] = int(df["article_id"].nunique())
    per_art = df.groupby("article_id").size()
    rep["claims_per_article"] = {"mean": round(float(per_art.mean()), 2), "max": int(per_art.max())}
    has_ev = df["evidence"].str.len() > 0
    in_ctx = [e in c for e, c in zip(df.loc[has_ev, "evidence"], df.loc[has_ev, "context"])]
    rep["evidence_in_context_rate"] = round(float(np.mean(in_ctx)), 4) if in_ctx else None
    # Evidence không nằm nguyên văn vẫn có thể được trích gần nguyên từ bài: đo độ phủ âm tiết
    # (cùng độ đo coverage dùng ở ngày 3), tính tập âm tiết của mỗi bài báo một lần.
    ctx_words = {a: set(words(c)) for a, c in df.drop_duplicates("article_id")[["article_id", "context"]]
                 .itertuples(index=False)}
    covs = []
    for e, a in zip(df.loc[has_ev, "evidence"], df.loc[has_ev, "article_id"]):
        ref = set(words(e))
        covs.append(len(ref & ctx_words[a]) / len(ref) if ref else 0.0)
    rep["evidence_token_coverage"] = ({"mean": round(float(np.mean(covs)), 4),
                                       "share_ge_0_9": round(float(np.mean(np.array(covs) >= 0.9)), 4)}
                                      if covs else None)
    url_to_art = df[df["url"] != ""].groupby("url")["article_id"].nunique()
    rep["urls_with_multiple_contexts"] = int((url_to_art > 1).sum())
    # rò rỉ giữa các split: cùng bài báo / cùng mệnh đề xuất hiện ở train và test
    leak = {}
    if {"train", "test"} <= set(rep["rows"]):
        tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
        leak["test_articles_also_in_train"] = int(te["article_id"].isin(set(tr["article_id"])).sum())
        leak["test_claims_identical_in_train"] = int(te["claim"].isin(set(tr["claim"])).sum())
        leak["test_rows"] = int(len(te))
    rep["leakage"] = leak
    return rep


def report_markdown(rep: dict, synthetic: bool = False) -> str:
    lines = ["# Thống kê dữ liệu ViFactCheck", ""]
    if synthetic:
        lines += ["> **Cảnh báo:** đây là dữ liệu GIẢ LẬP để kiểm thử, không phải ViFactCheck thật.", ""]
    lines += ["## Số mẫu và phân bố nhãn", "", "| Split | Số mẫu | SUPPORTED | REFUTED | NEI |", "|---|---|---|---|---|"]
    for s, n in rep["rows"].items():
        lab = rep["labels"][s]
        cells = [f"{lab[x]} ({lab[x] / n:.0%})" for x in LABELS]
        lines.append(f"| {s} | {n} | " + " | ".join(cells) + " |")
    lines += ["", "## Độ dài (số từ)", "", "| Trường | TB | Trung vị | P95 | Max |", "|---|---|---|---|---|"]
    for c, st in rep["length_words"].items():
        lines.append(f"| {c} | {st['mean']} | {st['median']} | {st['p95']} | {st['max']} |")
    lines += ["", "## Bài báo và bằng chứng", "",
              f"- Số bài báo khác nhau (theo nội dung Context): **{rep['unique_articles']}**",
              f"- Số mệnh đề mỗi bài: TB {rep['claims_per_article']['mean']}, tối đa {rep['claims_per_article']['max']}",
              f"- Tỉ lệ Evidence nằm nguyên văn trong Context: **{rep['evidence_in_context_rate']}**"]
    cov = rep.get("evidence_token_coverage")
    if cov:
        lines.append(f"- Độ phủ âm tiết của Evidence trong Context: TB **{cov['mean']}**; "
                     f"{cov['share_ge_0_9']:.0%} số Evidence có ít nhất 90% âm tiết nằm trong bài")
    lines += [f"- Số URL ứng với nhiều nội dung Context khác nhau: {rep['urls_with_multiple_contexts']}",
              f"- Giá trị rỗng: {json.dumps(rep['empty_values'], ensure_ascii=False)}",
              f"- Evidence rỗng theo nhãn: {json.dumps(rep['empty_evidence_by_label'], ensure_ascii=False)}"
              + (" — **chú ý:** nếu chỉ NEI có Evidence rỗng thì cấu hình B lộ nhãn (không có bằng chứng ⇒ NEI)."
                 if any(rep["empty_evidence_by_label"].values()) else "")]
    if rep["leakage"]:
        leak = rep["leakage"]
        n_te = leak.get("test_rows") or 0
        shared = leak["test_articles_also_in_train"]
        pct = f" / {n_te} ({shared / n_te:.0%})" if n_te else ""
        lines += ["", "## Kiểm tra rò rỉ giữa train và test", "",
                  f"- Mệnh đề test có bài báo cũng xuất hiện ở train: **{shared}{pct}**",
                  f"- Mệnh đề test trùng nguyên văn với train: {leak['test_claims_identical_in_train']}",
                  "", "Few-shot luôn loại ví dụ cùng bài báo với mệnh đề đang kiểm tra để tránh lộ đáp án."]
        if n_te and shared / n_te > 0.5:
            lines += ["Phần lớn mệnh đề test dùng chung bài báo với train, tức dữ liệu được chia theo mệnh đề, "
                      "không theo bài báo: kết quả đo khả năng kiểm chứng với bài báo đã biết, "
                      "không đo khả năng tổng quát hoá sang bài báo mới."]
    lines += ["", "## Chủ đề (top 15)", ""]
    if "topics_raw_unique" in rep:
        lines += [f"Cột Topic là tên chuyên mục của từng báo: {rep['topics_raw_unique']} giá trị gốc, còn "
                  f"{rep['topics_unique']} sau khi gộp chữ hoa/thường và kiểu bỏ dấu (THỂ THAO = Thể thao). "
                  "Bài báo ViFactCheck nhóm các chuyên mục này thành 12 chủ đề.", ""]
    lines += ["| Chủ đề | Số mẫu |", "|---|---|"]
    lines += [f"| {t or '(trống)'} | {n} |" for t, n in rep["topics"].items()]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------- dữ liệu giả lập

_SYNTH = [
    ("Giáo dục", "Sáng 12/8, Sở Giáo dục và Đào tạo tỉnh Bình An công bố kết quả tuyển sinh lớp 10 năm học mới. "
     "Toàn tỉnh có 18.500 thí sinh dự thi, tăng khoảng 1.200 em so với năm trước. "
     "Tỉ lệ trúng tuyển vào các trường công lập đạt 72%. "
     "Trường THPT chuyên Bình An có điểm chuẩn cao nhất với 42,5 điểm. "
     "Sở cho biết sẽ mở thêm 3 trường mới trong hai năm tới để giảm áp lực sĩ số.",
     [("Năm nay tỉnh Bình An có 18.500 thí sinh dự thi tuyển sinh lớp 10.", 0,
       "Toàn tỉnh có 18.500 thí sinh dự thi, tăng khoảng 1.200 em so với năm trước."),
      ("Tỉ lệ trúng tuyển vào các trường công lập của tỉnh Bình An chỉ đạt 52%.", 1,
       "Tỉ lệ trúng tuyển vào các trường công lập đạt 72%."),
      ("Học phí các trường công lập ở tỉnh Bình An sẽ được miễn hoàn toàn từ năm sau.", 2,
       "Sở cho biết sẽ mở thêm 3 trường mới trong hai năm tới để giảm áp lực sĩ số.")]),
    ("Kinh tế", "Theo Cục Thống kê thành phố Hải Minh, kim ngạch xuất khẩu 9 tháng đầu năm đạt 4,2 tỉ USD. "
     "Mặt hàng thủy sản chiếm tỉ trọng lớn nhất, khoảng 35% tổng giá trị. "
     "Thị trường Nhật Bản tiếp tục là đối tác nhập khẩu lớn nhất của thành phố. "
     "Lãnh đạo ngành công thương dự báo cả năm có thể vượt mục tiêu 5,5 tỉ USD.",
     [("Thủy sản là mặt hàng chiếm tỉ trọng xuất khẩu lớn nhất của thành phố Hải Minh.", 0,
       "Mặt hàng thủy sản chiếm tỉ trọng lớn nhất, khoảng 35% tổng giá trị."),
      ("Kim ngạch xuất khẩu 9 tháng đầu năm của thành phố Hải Minh đạt 2,4 tỉ USD.", 1,
       "Theo Cục Thống kê thành phố Hải Minh, kim ngạch xuất khẩu 9 tháng đầu năm đạt 4,2 tỉ USD."),
      ("Thành phố Hải Minh có 120 doanh nghiệp xuất khẩu thủy sản.", 2,
       "Mặt hàng thủy sản chiếm tỉ trọng lớn nhất, khoảng 35% tổng giá trị.")]),
    ("Thể thao", "Tối 5/10, đội bóng chuyền nữ Sao Mai thắng đội Hồng Lĩnh 3-1 ở trận chung kết giải vô địch quốc gia. "
     "Đây là lần đầu tiên sau 12 năm đội Sao Mai giành chức vô địch. "
     "Chủ công Lê Thu Hà được bầu là vận động viên xuất sắc nhất giải. "
     "Ban tổ chức thưởng cho đội vô địch 500 triệu đồng.",
     [("Đội bóng chuyền nữ Sao Mai thắng đội Hồng Lĩnh với tỉ số 3-1 trong trận chung kết.", 0,
       "Tối 5/10, đội bóng chuyền nữ Sao Mai thắng đội Hồng Lĩnh 3-1 ở trận chung kết giải vô địch quốc gia."),
      ("Đội bóng chuyền nữ Sao Mai không giành được chức vô địch quốc gia năm nay.", 1,
       "Đây là lần đầu tiên sau 12 năm đội Sao Mai giành chức vô địch."),
      ("Đội Sao Mai sẽ tham dự giải vô địch châu Á vào năm sau.", 2,
       "Ban tổ chức thưởng cho đội vô địch 500 triệu đồng.")]),
    ("Khoa học - Công nghệ", "Nhóm nghiên cứu của Viện Công nghệ Phương Nam vừa chế tạo thành công thiết bị lọc nước dùng năng lượng mặt trời. "
     "Thiết bị có thể lọc 200 lít nước mỗi ngày và nặng khoảng 15 kg. "
     "Chi phí sản xuất mỗi thiết bị khoảng 8 triệu đồng. "
     "Nhóm dự kiến lắp đặt thử nghiệm tại 10 xã vùng ven biển trong năm tới.",
     [("Thiết bị lọc nước của Viện Công nghệ Phương Nam lọc được 200 lít nước mỗi ngày.", 0,
       "Thiết bị có thể lọc 200 lít nước mỗi ngày và nặng khoảng 15 kg."),
      ("Mỗi thiết bị lọc nước của Viện Công nghệ Phương Nam có chi phí sản xuất khoảng 18 triệu đồng.", 1,
       "Chi phí sản xuất mỗi thiết bị khoảng 8 triệu đồng."),
      ("Thiết bị lọc nước của Viện Công nghệ Phương Nam đã được cấp bằng sáng chế quốc tế.", 2,
       "Nhóm nghiên cứu của Viện Công nghệ Phương Nam vừa chế tạo thành công thiết bị lọc nước dùng năng lượng mặt trời.")]),
    ("Du lịch", "Trong dịp lễ 2/9, khu du lịch Hồ Mây đón khoảng 45.000 lượt khách, tăng 20% so với cùng kỳ. "
     "Doanh thu từ dịch vụ lưu trú và ăn uống ước đạt 60 tỉ đồng. "
     "Ban quản lý đã bố trí thêm 300 chỗ đậu xe để giảm ùn tắc. "
     "Một số khách sạn trong khu vực đã kín phòng từ hai tuần trước kỳ nghỉ.",
     [("Khu du lịch Hồ Mây đón khoảng 45.000 lượt khách trong dịp lễ 2/9.", 0,
       "Trong dịp lễ 2/9, khu du lịch Hồ Mây đón khoảng 45.000 lượt khách, tăng 20% so với cùng kỳ."),
      ("Lượng khách đến khu du lịch Hồ Mây dịp lễ 2/9 giảm 20% so với cùng kỳ.", 1,
       "Trong dịp lễ 2/9, khu du lịch Hồ Mây đón khoảng 45.000 lượt khách, tăng 20% so với cùng kỳ."),
      ("Giá vé vào khu du lịch Hồ Mây tăng gấp đôi trong dịp lễ.", 2,
       "Doanh thu từ dịch vụ lưu trú và ăn uống ước đạt 60 tỉ đồng.")]),
    ("Văn hóa", "Liên hoan phim Ngọc Lan lần thứ 7 khai mạc tối 20/11 với sự tham gia của 85 bộ phim đến từ 14 quốc gia. "
     "Phim truyện Mùa gió chướng giành giải cao nhất ở hạng mục phim dài. "
     "Liên hoan diễn ra trong 5 ngày tại thành phố Tân Lập. "
     "Ban tổ chức cho biết hơn 30.000 vé đã được bán hết.",
     [("Liên hoan phim Ngọc Lan lần thứ 7 có 85 bộ phim tham gia.", 0,
       "Liên hoan phim Ngọc Lan lần thứ 7 khai mạc tối 20/11 với sự tham gia của 85 bộ phim đến từ 14 quốc gia."),
      ("Liên hoan phim Ngọc Lan lần thứ 7 diễn ra trong 10 ngày.", 1,
       "Liên hoan diễn ra trong 5 ngày tại thành phố Tân Lập."),
      ("Bộ phim Mùa gió chướng sẽ được phát hành tại 20 quốc gia.", 2,
       "Phim truyện Mùa gió chướng giành giải cao nhất ở hạng mục phim dài.")]),
    ("Môi trường", "Thành phố Tân Lập vừa đưa vào vận hành nhà máy xử lý rác thải công suất 1.000 tấn mỗi ngày. "
     "Nhà máy có thể phát điện với công suất 20 MW từ quá trình đốt rác. "
     "Tổng vốn đầu tư dự án là 3.500 tỉ đồng. "
     "Trước đây, phần lớn rác của thành phố được chôn lấp tại bãi rác Đồng Cỏ.",
     [("Nhà máy xử lý rác ở thành phố Tân Lập có công suất 1.000 tấn mỗi ngày.", 0,
       "Thành phố Tân Lập vừa đưa vào vận hành nhà máy xử lý rác thải công suất 1.000 tấn mỗi ngày."),
      ("Tổng vốn đầu tư của nhà máy xử lý rác thải ở Tân Lập là 5.300 tỉ đồng.", 1,
       "Tổng vốn đầu tư dự án là 3.500 tỉ đồng."),
      ("Bãi rác Đồng Cỏ sẽ được chuyển thành công viên vào năm 2030.", 2,
       "Trước đây, phần lớn rác của thành phố được chôn lấp tại bãi rác Đồng Cỏ.")]),
    ("Giao thông", "Tuyến xe buýt điện số 12 nối trung tâm thành phố Hải Minh với sân bay chính thức hoạt động từ ngày 1/7. "
     "Tuyến dài 28 km, có 16 điểm dừng và giá vé 15.000 đồng mỗi lượt. "
     "Mỗi ngày tuyến chạy 120 chuyến, từ 5 giờ sáng đến 23 giờ. "
     "Trong tuần đầu tiên, tuyến phục vụ hơn 9.000 lượt hành khách.",
     [("Tuyến xe buýt điện số 12 có giá vé 15.000 đồng mỗi lượt.", 0,
       "Tuyến dài 28 km, có 16 điểm dừng và giá vé 15.000 đồng mỗi lượt."),
      ("Tuyến xe buýt điện số 12 ở Hải Minh dài 82 km.", 1,
       "Tuyến dài 28 km, có 16 điểm dừng và giá vé 15.000 đồng mỗi lượt."),
      ("Tuyến xe buýt điện số 12 được tài trợ bởi một ngân hàng nước ngoài.", 2,
       "Tuyến xe buýt điện số 12 nối trung tâm thành phố Hải Minh với sân bay chính thức hoạt động từ ngày 1/7.")]),
    ("Nông nghiệp", "Vụ lúa đông xuân năm nay, huyện Phú Điền gieo trồng 12.000 ha, năng suất bình quân đạt 6,8 tấn/ha. "
     "Giá lúa tươi tại ruộng dao động từ 7.000 đến 7.500 đồng/kg, cao hơn vụ trước. "
     "Hơn 60% diện tích được thu hoạch bằng máy gặt đập liên hợp. "
     "Huyện đặt mục tiêu chuyển 1.500 ha sang trồng lúa hữu cơ vào năm 2028.",
     [("Năng suất lúa đông xuân bình quân ở huyện Phú Điền đạt 6,8 tấn/ha.", 0,
       "Vụ lúa đông xuân năm nay, huyện Phú Điền gieo trồng 12.000 ha, năng suất bình quân đạt 6,8 tấn/ha."),
      ("Huyện Phú Điền gieo trồng 21.000 ha lúa vụ đông xuân năm nay.", 1,
       "Vụ lúa đông xuân năm nay, huyện Phú Điền gieo trồng 12.000 ha, năng suất bình quân đạt 6,8 tấn/ha."),
      ("Huyện Phú Điền xuất khẩu toàn bộ sản lượng lúa sang thị trường châu Âu.", 2,
       "Giá lúa tươi tại ruộng dao động từ 7.000 đến 7.500 đồng/kg, cao hơn vụ trước.")]),
]
_SYNTH_SPLIT = ["train", "train", "train", "train", "dev", "test", "test", "test", "test"]


def make_synthetic() -> dict[str, pd.DataFrame]:
    """27 mệnh đề giả lập (9 bài × 3 nhãn), cùng định dạng cột với ViFactCheck gốc."""
    rows: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for art_idx, ((topic, context, claims), split) in enumerate(zip(_SYNTH, _SYNTH_SPLIT)):
        for claim, label, evidence in claims:
            i = len(rows[split])
            rows[split].append({
                "Unnamed: 0": i, "index": i, "Statement": claim, "Context": context,
                "Topic": topic, "Author": "Dữ liệu giả lập", "Url": f"https://example.org/bai-{art_idx + 1}",
                "Evidence": evidence, "annotation_id": 1000 + art_idx * 3 + label, "labels": label,
            })
    return {s: pd.DataFrame(r) for s, r in rows.items()}


def write_synthetic(raw_dir: Path) -> list[Path]:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for split, df in make_synthetic().items():
        path = raw_dir / f"{split}.parquet"
        df.to_parquet(path, index=False)
        paths.append(path)
    (raw_dir / SYNTHETIC_MARKER).write_text(
        "Dữ liệu giả lập do `vifc make-synthetic` tạo. Xoá thư mục này trước khi chép dữ liệu thật.\n",
        encoding="utf-8")
    return paths
