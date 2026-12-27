"""Chọn ví dụ few-shot theo kNN từ tập train.

- Độ tương tự: cosine trên vector tính sẵn (nếu đã nhúng trên Colab), không có thì BM25 trên câu mệnh đề.
- Loại ví dụ cùng bài báo hoặc trùng nguyên văn với mệnh đề đang kiểm tra (tránh lộ đáp án).
- Cân bằng nhãn: lấy ví dụ gần nhất của mỗi nhãn trước, phần còn lại lấy theo độ tương tự.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vifc_agent.bm25 import BM25Index
from vifc_agent.prompts import FewShotExample
from vifc_agent.text import normalize_vi


class FewShotSelector:
    def __init__(self, pool: pd.DataFrame, encoder=None, depth: int = 50):
        self.pool = pool.reset_index(drop=True)
        self.depth = depth
        self.bm25 = BM25Index().fit(self.pool["claim"].tolist())
        self.encoder = encoder
        self.pool_emb = None
        if encoder is not None:
            vecs = [encoder.encode(c) for c in self.pool["claim"]]
            if vecs and all(v is not None for v in vecs):
                self.pool_emb = np.stack(vecs).astype(np.float32)

    @classmethod
    def from_settings(cls, settings) -> "FewShotSelector":
        from vifc_agent.data import load_split
        from vifc_agent.dense import PrecomputedEncoder
        pool = load_split("train", settings.raw_dir)
        enc = PrecomputedEncoder.load(settings.index_dir / "dense") if (settings.index_dir / "dense").exists() else None
        return cls(pool, enc)

    @property
    def method(self) -> str:
        return "dense" if self.pool_emb is not None else "bm25"

    def _ranked(self, claim: str) -> list[int]:
        if self.pool_emb is not None:
            q = self.encoder.encode(claim)
            if q is not None:
                s = self.pool_emb @ q.astype(np.float32)
                k = min(self.depth, len(s))
                part = np.argpartition(-s, k - 1)[:k]
                return [int(i) for i in part[np.argsort(-s[part], kind="stable")]]
        return [i for i, _ in self.bm25.search(claim, self.depth)]

    def select(self, claim: str, n: int, exclude_article: str | None = None) -> list[tuple[str, FewShotExample]]:
        if n <= 0:
            return []
        norm = normalize_vi(claim)
        ranked = self._ranked(claim)
        seen = set(ranked)
        ranked += [i for i in range(len(self.pool)) if i not in seen]  # để nhãn nào cũng có ứng viên
        cands = [i for i in ranked
                 if self.pool.at[i, "article_id"] != exclude_article and self.pool.at[i, "claim"] != norm]
        chosen: list[int] = []
        for lab in dict.fromkeys(self.pool.at[i, "label"] for i in cands):  # nhãn theo thứ tự xuất hiện
            if len(chosen) < n:
                chosen.append(next(i for i in cands if self.pool.at[i, "label"] == lab))
        chosen += [i for i in cands if i not in chosen][: n - len(chosen)]
        chosen.sort(key=cands.index)
        return [(self.pool.at[i, "uid"], FewShotExample(self.pool.at[i, "claim"], self.pool.at[i, "evidence"],
                                                         self.pool.at[i, "label"])) for i in chosen]
