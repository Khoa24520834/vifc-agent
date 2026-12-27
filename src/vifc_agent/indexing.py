"""Dựng kho + chỉ mục BM25, trao đổi dữ liệu nhúng với Colab, đánh giá truy xuất (Recall@k)."""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from vifc_agent.bm25 import BM25Index
from vifc_agent.corpus import build_corpus, load_passages, save_corpus
from vifc_agent.data import load_all
from vifc_agent.dense import DENSE_FILES, HashingEncoder, text_key, write_dense_dir
from vifc_agent.text import coverage

HIT_KS = (1, 3, 5, 10)


def build_index(settings, window: int = 3, stride: int = 2) -> dict:
    t0 = time.perf_counter()
    df = load_all(settings.raw_dir)
    articles, passages = build_corpus(df, window, stride)
    save_corpus(articles, passages, settings.corpus_dir, {"window": window, "stride": stride})
    BM25Index().fit(passages["text"].tolist()).save(settings.index_dir / "bm25.pkl")
    words_per_passage = passages["text"].map(lambda s: len(s.split()))
    return {"articles": len(articles), "passages": len(passages),
            "sentences_per_article_mean": round(float(articles["n_sentences"].mean()), 1),
            "words_per_passage_mean": round(float(words_per_passage.mean()), 1),
            "words_per_passage_p95": float(words_per_passage.quantile(0.95)),
            "seconds": round(time.perf_counter() - t0, 1)}


def all_queries(settings) -> pd.DataFrame:
    """Mọi mệnh đề (mọi split), khử trùng theo SHA-1 văn bản: để nhúng sẵn trên Colab."""
    df = load_all(settings.raw_dir)
    q = pd.DataFrame({"key": df["claim"].map(text_key), "text": df["claim"]})
    return q.drop_duplicates("key").reset_index(drop=True)


def export_embed_input(settings) -> Path:
    passages = load_passages(settings.corpus_dir)[["pid", "text"]]
    out_dir = settings.index_dir / "embed_input"
    out_dir.mkdir(parents=True, exist_ok=True)
    passages.to_parquet(out_dir / "passages.parquet", index=False)
    all_queries(settings).to_parquet(out_dir / "queries.parquet", index=False)
    zip_path = settings.index_dir / "vifc_embed_input.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("passages.parquet", "queries.parquet"):
            zf.write(out_dir / name, arcname=name)
    return zip_path


def _validate_dense(dense_dir: Path, settings) -> dict:
    meta = json.loads((dense_dir / "meta.json").read_text(encoding="utf-8"))
    ids = json.loads((dense_dir / "passage_ids.json").read_text(encoding="utf-8"))
    emb = np.load(dense_dir / "passage_emb.npy", mmap_mode="r")
    qemb = np.load(dense_dir / "query_emb.npy", mmap_mode="r")
    qkeys = json.loads((dense_dir / "query_keys.json").read_text(encoding="utf-8"))
    expected = load_passages(settings.corpus_dir)["pid"].tolist()
    problems = []
    if ids != expected:
        problems.append("danh sách đoạn không khớp kho hiện tại")
    if emb.shape[0] != len(ids):
        problems.append(f"{emb.shape[0]} vector đoạn nhưng {len(ids)} ID")
    if qemb.shape[0] != len(qkeys):
        problems.append(f"{qemb.shape[0]} vector truy vấn nhưng {len(qkeys)} khoá")
    if emb.shape[1] != qemb.shape[1]:
        problems.append("số chiều vector đoạn và truy vấn khác nhau")
    if problems:
        raise ValueError("Dữ liệu nhúng không hợp lệ: " + "; ".join(problems))
    return {"model": meta.get("model"), "dim": int(emb.shape[1]), "passages": len(ids), "queries": len(qkeys)}


def import_embeddings(settings, source: Path) -> dict:
    """Nhập kết quả nhúng từ Colab (file zip hoặc thư mục). Chỉ lấy đúng các file mong đợi."""
    source = Path(source)
    target = settings.index_dir / "dense"
    tmp = settings.index_dir / "dense_incoming"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if source.is_dir():
        for name in DENSE_FILES:
            shutil.copy2(source / name, tmp / name)
    else:
        with zipfile.ZipFile(source) as zf:
            members = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
            missing = [n for n in DENSE_FILES if n not in members]
            if missing:
                raise ValueError(f"File zip thiếu: {missing}")
            for name in DENSE_FILES:  # đọc theo tên, không giải nén đường dẫn tuỳ ý (chống zip-slip)
                (tmp / name).write_bytes(zf.read(members[name]))
    info = _validate_dense(tmp, settings)
    shutil.rmtree(target, ignore_errors=True)
    tmp.rename(target)
    return info


def embed_local(settings, model_name: str, batch_size: int = 32, device: str | None = None,
                passage_prefix: str = "", query_prefix: str = "") -> dict:
    """Nhúng ngay trên máy (thay cho Colab) — hợp với máy có GPU. `hashing-test` chỉ để kiểm thử."""
    passages = load_passages(settings.corpus_dir)
    queries = all_queries(settings)
    t0 = time.perf_counter()
    if model_name == HashingEncoder.name:
        enc = HashingEncoder()
        p_emb, q_emb, dim = enc.encode_many(passages["text"].tolist()), enc.encode_many(queries["text"].tolist()), enc.dim
    else:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name, device=device)
        kw = {"batch_size": batch_size, "normalize_embeddings": True, "show_progress_bar": True}
        p_emb = model.encode([passage_prefix + t for t in passages["text"]], **kw)
        q_emb = model.encode([query_prefix + t for t in queries["text"]], **kw)
        dim = int(p_emb.shape[1])
    meta = {"model": model_name, "dim": dim, "query_prefix": query_prefix, "passage_prefix": passage_prefix,
            "created": datetime.now().isoformat(timespec="seconds"), "where": "local"}
    write_dense_dir(settings.index_dir / "dense", passages["pid"].tolist(), p_emb, queries["key"].tolist(), q_emb, meta)
    return {"model": model_name, "dim": dim, "passages": len(passages), "queries": len(queries),
            "seconds": round(time.perf_counter() - t0, 1)}


def retrieval_record(hits, row: dict, k_cov: int = 5) -> dict:
    rank = next((h.rank for h in hits if h.article_id == row.get("article_id")), None)
    gold_ev = row.get("evidence") or ""
    cov = coverage(gold_ev, " ".join(h.text for h in hits[:k_cov])) if gold_ev else None
    return {"gold_article_rank": rank, "evidence_coverage": None if cov is None else round(cov, 4),
            "retrieved": [h.pid for h in hits]}


def retrieval_eval(retriever, df: pd.DataFrame, k_cov: int = 5) -> dict:
    depth = max(HIT_KS)
    recs = []
    t0 = time.perf_counter()
    for row in df.to_dict("records"):
        r = retrieval_record(retriever.search(row["claim"], k=depth), row, k_cov)
        r["label"] = row["label"]
        recs.append(r)
    elapsed = time.perf_counter() - t0

    def block(sub):
        if not sub:
            return {}
        ranks = [r["gold_article_rank"] for r in sub]
        out = {f"hit@{k}": round(sum(1 for x in ranks if x is not None and x <= k) / len(sub), 4) for k in HIT_KS}
        out["mrr@10"] = round(sum(1 / x for x in ranks if x is not None) / len(sub), 4)
        covs = [r["evidence_coverage"] for r in sub if r["evidence_coverage"] is not None]
        out[f"evidence_coverage@{k_cov}"] = round(float(np.mean(covs)), 4) if covs else None
        out["n"] = len(sub)
        return out

    return {"mode": retriever.effective_mode, "all": block(recs),
            "supported_refuted": block([r for r in recs if r["label"] != "NEI"]),
            "nei": block([r for r in recs if r["label"] == "NEI"]),
            "ms_per_query": round(elapsed / max(len(recs), 1) * 1000, 2), "retriever_stats": dict(retriever.stats)}


def retrieval_markdown(results: list[dict], meta: dict) -> str:
    lines = ["# Đánh giá truy xuất", "", f"- Tập: {meta['split']}, {meta['n']} mệnh đề; kho {meta['passages']} đoạn "
             f"từ {meta['articles']} bài báo", f"- Dense: {meta.get('dense_model') or 'chưa có'}", "",
             "Hit@k: bài báo gốc của mệnh đề có nằm trong top-k đoạn không. Độ phủ: tỉ lệ âm tiết của bằng chứng "
             "chuẩn xuất hiện trong top-5 đoạn.", "",
             "| Phương pháp | Tập con | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Độ phủ@5 | ms/truy vấn |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for res in results:
        for name, key in (("tất cả", "all"), ("S+R", "supported_refuted"), ("NEI", "nei")):
            b = res.get(key) or {}
            if not b:
                continue
            cov = b.get("evidence_coverage@5")
            lines.append(f"| {res['mode']} | {name} | {b['n']} | " + " | ".join(f"{b[f'hit@{k}']:.3f}" for k in HIT_KS)
                         + f" | {b['mrr@10']:.3f} | {'-' if cov is None else f'{cov:.3f}'} | {res['ms_per_query']} |")
    return "\n".join(lines) + "\n"
