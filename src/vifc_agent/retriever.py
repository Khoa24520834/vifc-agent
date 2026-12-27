"""Truy xuất lai: BM25 + dense, gộp thứ hạng bằng Reciprocal Rank Fusion (RRF).

RRF không cần chuẩn hoá điểm giữa hai hệ: điểm(đoạn) = Σ 1 / (k + hạng_trong_từng_hệ).
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from vifc_agent.bm25 import BM25Index
from vifc_agent.prompts import EvidenceItem

log = logging.getLogger(__name__)


@dataclass
class Hit:
    pid: str
    article_id: str
    text: str
    url: str
    score: float
    rank: int
    sources: dict = field(default_factory=dict)  # {"bm25": hạng, "dense": hạng}

    def to_evidence(self, eid: str) -> EvidenceItem:
        return EvidenceItem(eid, self.text, self.url, self.article_id, round(self.score, 5))


class Retriever:
    def __init__(self, passages: pd.DataFrame, bm25: BM25Index | None = None, dense=None, encoder=None,
                 mode: str = "hybrid", rrf_k: int = 60, depth: int = 100):
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"mode không hợp lệ: {mode}")
        p = passages.reset_index(drop=True)
        self.pids = p["pid"].tolist()
        self.article_ids = p["article_id"].tolist()
        self.texts = p["text"].tolist()
        self.urls = p["url"].tolist() if "url" in p else [""] * len(p)
        if dense is not None and dense.ids != self.pids:
            raise ValueError("Vector dense không khớp kho đoạn hiện tại (kho đã dựng lại?). "
                             "Hãy xuất lại dữ liệu và nhúng lại trên Colab.")
        if mode == "dense" and dense is None:
            raise ValueError("Chưa có chỉ mục dense. Xem README: mục nhúng trên Google Colab.")
        if mode in ("bm25", "hybrid") and bm25 is None:
            raise ValueError("Chưa có chỉ mục BM25. Hãy chạy `vifc build-index`.")
        if mode == "hybrid" and dense is None:
            log.warning("Chưa có chỉ mục dense: chế độ hybrid tạm chỉ dùng BM25.")
        self.bm25, self.dense, self.encoder = bm25, dense, encoder
        self.mode, self.rrf_k, self.depth = mode, rrf_k, depth
        self._lock = threading.Lock()
        self.stats = {"queries": 0, "dense_used": 0, "dense_missing_vector": 0}

    @property
    def effective_mode(self) -> str:
        return "bm25" if self.mode == "hybrid" and self.dense is None else self.mode

    def search(self, query: str, k: int = 5, exclude: set[str] | frozenset = frozenset()) -> list[Hit]:
        lists: dict[str, list[int]] = {}
        if self.mode in ("bm25", "hybrid") and self.bm25 is not None:
            lists["bm25"] = [i for i, _ in self.bm25.search(query, self.depth)]
        dense_used = missing = False
        if self.mode in ("dense", "hybrid") and self.dense is not None and self.encoder is not None:
            vec = self.encoder.encode(query)
            if vec is not None:
                lists["dense"] = [i for i, _ in self.dense.search(vec, self.depth)]
                dense_used = True
            else:
                missing = True
        with self._lock:
            self.stats["queries"] += 1
            self.stats["dense_used"] += dense_used
            self.stats["dense_missing_vector"] += missing
        fused: dict[int, float] = defaultdict(float)
        src: dict[int, dict] = defaultdict(dict)
        for name, ranked in lists.items():
            for r, i in enumerate(ranked, 1):
                fused[i] += 1.0 / (self.rrf_k + r)
                src[i][name] = r
        hits: list[Hit] = []
        for i in sorted(fused, key=lambda j: (-fused[j], j)):
            if self.pids[i] in exclude:
                continue
            hits.append(Hit(self.pids[i], self.article_ids[i], self.texts[i], self.urls[i], fused[i],
                            len(hits) + 1, src[i]))
            if len(hits) >= k:
                break
        return hits

    def article_passages(self, article_id: str) -> list[Hit]:
        """Mọi đoạn của một bài báo, theo thứ tự trong bài (cho hành động "đọc cả bài" của agent)."""
        idx = [i for i, a in enumerate(self.article_ids) if a == article_id]
        return [Hit(self.pids[i], article_id, self.texts[i], self.urls[i], 0.0, r) for r, i in enumerate(idx, 1)]

    @classmethod
    def from_settings(cls, settings, mode: str = "hybrid", allow_local_model: bool = True) -> "Retriever":
        from vifc_agent.corpus import load_passages
        from vifc_agent.dense import DenseIndex, make_query_encoder
        passages = load_passages(settings.corpus_dir)
        bm25_path = settings.index_dir / "bm25.pkl"
        bm25 = BM25Index.load(bm25_path) if bm25_path.exists() and mode != "dense" else None
        dense_dir = settings.index_dir / "dense"
        dense = encoder = None
        if mode != "bm25" and (dense_dir / "meta.json").exists():
            dense = DenseIndex.load(dense_dir)
            encoder = make_query_encoder(dense_dir, allow_local_model)
        return cls(passages, bm25, dense, encoder, mode=mode)
