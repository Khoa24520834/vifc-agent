"""Chỉ mục vector (dense). Vector đoạn văn được tính trên Google Colab (BGE-M3) rồi nhập về máy.

Bộ mã hoá truy vấn theo thứ tự ưu tiên:
1. Bảng vector tính sẵn (mọi mệnh đề của ViFactCheck đã được nhúng trên Colab).
2. Model chạy trên máy (cần `pip install sentence-transformers`) cho truy vấn mới, ví dụ truy vấn
   agent tự viết lại. Không có thì truy vấn đó chỉ dùng BM25.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path

import numpy as np

from vifc_agent.text import normalize_vi, tokenize

log = logging.getLogger(__name__)
DENSE_FILES = ("passage_emb.npy", "passage_ids.json", "query_emb.npy", "query_keys.json", "meta.json")


def text_key(text: str) -> str:
    return hashlib.sha1(normalize_vi(text).encode("utf-8")).hexdigest()


def _l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


class DenseIndex:
    def __init__(self, emb: np.ndarray, ids: list[str], meta: dict | None = None):
        if len(emb) != len(ids):
            raise ValueError(f"Số vector ({len(emb)}) khác số ID ({len(ids)})")
        self.emb = _l2norm(emb)
        self.ids = list(ids)
        self.meta = meta or {}

    @classmethod
    def load(cls, dense_dir: Path) -> "DenseIndex":
        d = Path(dense_dir)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        ids = json.loads((d / "passage_ids.json").read_text(encoding="utf-8"))
        return cls(np.load(d / "passage_emb.npy"), ids, meta)

    def search(self, qvec: np.ndarray, top_k: int = 10) -> list[tuple[int, float]]:
        s = self.emb @ _l2norm(qvec).ravel()
        k = min(top_k, len(s))
        part = np.argpartition(-s, k - 1)[:k]
        order = part[np.argsort(-s[part], kind="stable")]
        return [(int(i), float(s[i])) for i in order]


class PrecomputedEncoder:
    """Tra vector tính sẵn theo SHA-1 của văn bản đã chuẩn hoá."""

    def __init__(self, emb: np.ndarray, keys: list[str]):
        self.emb = _l2norm(emb)
        self.index = {k: i for i, k in enumerate(keys)}

    @classmethod
    def load(cls, dense_dir: Path) -> "PrecomputedEncoder | None":
        d = Path(dense_dir)
        if not (d / "query_emb.npy").exists():
            return None
        return cls(np.load(d / "query_emb.npy"), json.loads((d / "query_keys.json").read_text(encoding="utf-8")))

    def encode(self, text: str) -> np.ndarray | None:
        i = self.index.get(text_key(text))
        return None if i is None else self.emb[i]


class SentenceTransformerEncoder:
    """Nạp model khi cần lần đầu; nếu không cài được thì trả None (truy vấn chỉ dùng BM25)."""

    def __init__(self, model_name: str, query_prefix: str = "", device: str | None = None):
        self.model_name, self.query_prefix, self.device = model_name, query_prefix, device
        self._model = None
        self._failed = False
        self._lock = threading.Lock()

    def encode(self, text: str) -> np.ndarray | None:
        with self._lock:
            if self._failed:
                return None
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer
                    self._model = SentenceTransformer(self.model_name, device=self.device)
                except Exception as e:
                    log.warning("Không nạp được model %s (%s); truy vấn mới sẽ chỉ dùng BM25.", self.model_name, e)
                    self._failed = True
                    return None
            vec = self._model.encode([self.query_prefix + text], normalize_embeddings=True)
        return np.asarray(vec[0], dtype=np.float32)


class HashingEncoder:
    """Bộ mã hoá giả (băm token) để KIỂM THỬ đường ống dense; không có ý nghĩa ngữ nghĩa."""

    name = "hashing-test"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
        return _l2norm(v)

    def encode_many(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.encode(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class ChainEncoder:
    def __init__(self, encoders: list):
        self.encoders = [e for e in encoders if e is not None]

    def encode(self, text: str) -> np.ndarray | None:
        for enc in self.encoders:
            v = enc.encode(text)
            if v is not None:
                return v
        return None


def write_dense_dir(out_dir: Path, passage_ids: list[str], passage_emb: np.ndarray, query_keys: list[str],
                    query_emb: np.ndarray, meta: dict) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "passage_emb.npy", np.asarray(passage_emb, dtype=np.float16))
    np.save(out / "query_emb.npy", np.asarray(query_emb, dtype=np.float16))
    (out / "passage_ids.json").write_text(json.dumps(passage_ids), encoding="utf-8")
    (out / "query_keys.json").write_text(json.dumps(query_keys), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def make_query_encoder(dense_dir: Path, allow_local_model: bool = True):
    meta = json.loads((Path(dense_dir) / "meta.json").read_text(encoding="utf-8"))
    pre = PrecomputedEncoder.load(dense_dir)
    if meta.get("model") == HashingEncoder.name:
        return ChainEncoder([pre, HashingEncoder(int(meta.get("dim", 256)))])
    local = (SentenceTransformerEncoder(meta["model"], meta.get("query_prefix", ""))
             if allow_local_model and meta.get("model") else None)
    return ChainEncoder([pre, local])
