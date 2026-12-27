"""Kho bài báo dựng từ cột Context của mọi split, chia thành đoạn trượt để truy xuất.

Mỗi bài báo xuất hiện một lần (khử trùng theo nội dung). Mỗi đoạn gồm `window` câu, dịch `stride` câu
(các đoạn liền kề chồng lên nhau để bằng chứng nằm vắt qua ranh giới đoạn vẫn được giữ trọn).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from vifc_agent.text import make_passages, split_sentences


def build_corpus(df_all: pd.DataFrame, window: int = 3, stride: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    arts = (df_all.sort_values("uid").drop_duplicates("article_id")
            [["article_id", "url", "topic", "context"]].rename(columns={"context": "text"}).reset_index(drop=True))
    rows = []
    n_sent = []
    for a in arts.itertuples(index=False):
        sents = split_sentences(a.text)
        n_sent.append(len(sents))
        for idx, (s, e, text) in enumerate(make_passages(sents, window, stride)):
            rows.append({"pid": f"{a.article_id}-{idx:03d}", "article_id": a.article_id, "idx": idx,
                         "sent_start": s, "sent_end": e, "text": text, "url": a.url, "topic": a.topic})
    arts["n_sentences"] = n_sent
    return arts, pd.DataFrame(rows)


def save_corpus(articles: pd.DataFrame, passages: pd.DataFrame, corpus_dir: Path, params: dict) -> None:
    corpus_dir = Path(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    articles.to_parquet(corpus_dir / "articles.parquet", index=False)
    passages.to_parquet(corpus_dir / "passages.parquet", index=False)
    meta = {**params, "n_articles": len(articles), "n_passages": len(passages)}
    (corpus_dir / "corpus_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_passages(corpus_dir: Path) -> pd.DataFrame:
    path = Path(corpus_dir) / "passages.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có kho đoạn văn {path}. Hãy chạy `vifc build-index` trước.")
    return pd.read_parquet(path)
