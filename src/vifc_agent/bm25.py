"""BM25 (Okapi) trên ma trận thưa: tính trước trọng số từng (đoạn, token), truy vấn = cộng các cột.

Nhanh hơn rank-bm25 nhiều lần (vài mili-giây mỗi truy vấn trên hàng chục nghìn đoạn) vì không lặp Python
qua từng tài liệu.
"""

from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from vifc_agent.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self.W: sparse.csc_matrix | None = None
        self.n_docs = 0

    def fit(self, docs: list[str]) -> "BM25Index":
        rows, cols, tfs = [], [], []
        lengths = np.zeros(len(docs), dtype=np.float64)
        for d, text in enumerate(docs):
            counts = Counter(tokenize(text))
            lengths[d] = sum(counts.values())
            for tok, tf in counts.items():
                rows.append(d)
                cols.append(self.vocab.setdefault(tok, len(self.vocab)))
                tfs.append(tf)
        self.n_docs = len(docs)
        rows_a, cols_a, tf_a = np.array(rows), np.array(cols), np.array(tfs, dtype=np.float64)
        df = np.bincount(cols_a, minlength=len(self.vocab))
        idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5))  # luôn dương
        avgdl = lengths.mean() if self.n_docs else 1.0
        norm = self.k1 * (1 - self.b + self.b * lengths[rows_a] / avgdl)
        weights = idf[cols_a] * tf_a * (self.k1 + 1) / (tf_a + norm)
        self.W = sparse.csc_matrix((weights, (rows_a, cols_a)), shape=(self.n_docs, len(self.vocab)))
        return self

    def scores(self, query: str) -> np.ndarray:
        q = Counter(t for t in tokenize(query) if t in self.vocab)
        if not q:
            return np.zeros(self.n_docs)
        cols = [self.vocab[t] for t in q]
        qtf = np.array([q[t] for t in q], dtype=np.float64)
        return np.asarray(self.W[:, cols] @ qtf).ravel()

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        if top_k >= len(s):
            order = np.argsort(-s, kind="stable")
        else:
            part = np.argpartition(-s, top_k)[:top_k]
            order = part[np.argsort(-s[part], kind="stable")]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"k1": self.k1, "b": self.b, "vocab": self.vocab, "W": self.W, "n": self.n_docs}, f, protocol=5)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        # Chỉ nạp file do chính bạn tạo bằng `vifc build-index` (pickle không an toàn với file lạ).
        with open(path, "rb") as f:
            st = pickle.load(f)
        idx = cls(st["k1"], st["b"])
        idx.vocab, idx.W, idx.n_docs = st["vocab"], st["W"], st["n"]
        return idx
