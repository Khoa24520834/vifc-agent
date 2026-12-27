import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from vifc_agent.bm25 import BM25Index
from vifc_agent.cli import main
from vifc_agent.corpus import build_corpus, load_passages
from vifc_agent.data import load_all, load_or_create_sample
from vifc_agent.dense import DENSE_FILES, DenseIndex, HashingEncoder, text_key
from vifc_agent.indexing import (
    build_index, embed_local, export_embed_input, import_embeddings, retrieval_eval, retrieval_record,
)
from vifc_agent.retriever import Hit, Retriever


@pytest.fixture
def indexed(settings):
    build_index(settings)
    return settings


def test_corpus_dedup_and_passages(settings):
    arts, ps = build_corpus(load_all(settings.raw_dir), window=3, stride=2)
    assert len(arts) == 9 and ps["pid"].is_unique
    for p in ps.itertuples():
        assert p.text in arts.set_index("article_id").loc[p.article_id, "text"]
    # bài 5 câu -> đoạn [0,3), [2,5)
    five = arts[arts["n_sentences"] == 5].iloc[0]
    spans = ps[ps["article_id"] == five.article_id][["sent_start", "sent_end"]].values.tolist()
    assert spans == [[0, 3], [2, 5]]


def test_bm25_ranks_and_roundtrip(tmp_path):
    docs = ["thiết bị lọc nước năng lượng mặt trời", "xe buýt điện sân bay", "lúa đông xuân năng suất"]
    idx = BM25Index().fit(docs)
    assert idx.search("lọc nước bằng năng lượng mặt trời", 3)[0][0] == 0
    assert idx.search("không khớp từ nào xyz", 3) == []
    idx.save(tmp_path / "b.pkl")
    again = BM25Index.load(tmp_path / "b.pkl")
    assert np.allclose(again.scores("xe buýt"), idx.scores("xe buýt"))


def test_rrf_fusion_and_exclude():
    ps = pd.DataFrame({"pid": ["p0", "p1", "p2"], "article_id": ["a", "b", "c"], "text": ["x y", "y z", "z w"]})

    class FakeBM25:
        def search(self, q, k):
            return [(0, 3.0), (1, 2.0)]

    class FakeDense:
        ids = ["p0", "p1", "p2"]

        def search(self, v, k):
            return [(1, 0.9), (2, 0.8)]

    class Enc:
        def encode(self, t):
            return np.ones(2)

    r = Retriever(ps, FakeBM25(), FakeDense(), Enc(), mode="hybrid")
    hits = r.search("q", k=3)
    assert [h.pid for h in hits] == ["p1", "p0", "p2"]      # p1 có mặt ở cả hai danh sách
    assert hits[0].sources == {"bm25": 2, "dense": 1}
    assert [h.pid for h in r.search("q", k=3, exclude={"p1"})] == ["p0", "p2"]
    assert r.stats["dense_used"] == 2


def test_hybrid_without_dense_falls_back_to_bm25(indexed):
    r = Retriever.from_settings(indexed, mode="hybrid")
    assert r.effective_mode == "bm25"
    with pytest.raises(ValueError, match="dense"):
        Retriever.from_settings(indexed, mode="dense")


def test_dense_pipeline_with_hashing_encoder(indexed):
    info = embed_local(indexed, HashingEncoder.name)
    assert info["passages"] == len(load_passages(indexed.corpus_dir))
    r = Retriever.from_settings(indexed, mode="dense")
    claim = load_all(indexed.raw_dir)["claim"].iloc[0]
    assert r.encoder.encode(claim) is not None             # tra từ bảng tính sẵn
    assert r.search(claim, k=3)


def test_retrieval_eval_bm25_finds_gold_article(indexed):
    df = load_or_create_sample(indexed, "test", 500)
    res = retrieval_eval(Retriever.from_settings(indexed, mode="bm25"), df)
    assert res["all"]["n"] == 12 and res["all"]["hit@10"] >= res["all"]["hit@1"]
    assert res["supported_refuted"]["hit@5"] >= 0.9
    assert res["all"]["evidence_coverage@5"] > 0.5


def test_retrieval_record():
    hits = [Hit("p1", "b", "khác", "", 1, 1), Hit("p2", "a", "lọc 200 lít nước", "", 0.5, 2)]
    rec = retrieval_record(hits, {"article_id": "a", "evidence": "lọc 200 lít nước"})
    assert rec["gold_article_rank"] == 2 and rec["evidence_coverage"] == 1.0


def _fake_colab_zip(settings, path, pids=None, extra=None):
    ps = load_passages(settings.corpus_dir)
    pids = pids if pids is not None else ps["pid"].tolist()
    enc = HashingEncoder(16)
    claims = load_all(settings.raw_dir)["claim"].drop_duplicates()
    files = {
        "passage_emb.npy": enc.encode_many(ps["text"].tolist()[: len(pids)]).astype(np.float16),
        "query_emb.npy": enc.encode_many(claims.tolist()).astype(np.float16),
    }
    with zipfile.ZipFile(path, "w") as zf:
        for name, arr in files.items():
            import io
            buf = io.BytesIO()
            np.save(buf, arr)
            zf.writestr(name, buf.getvalue())
        zf.writestr("passage_ids.json", json.dumps(pids))
        zf.writestr("query_keys.json", json.dumps([text_key(c) for c in claims]))
        zf.writestr("meta.json", json.dumps({"model": "BAAI/bge-m3", "dim": 16}))
        for name, data in (extra or {}).items():
            zf.writestr(name, data)


def test_import_colab_zip_validates_and_blocks_zip_slip(indexed, tmp_path):
    good = tmp_path / "vifc_dense.zip"
    _fake_colab_zip(indexed, good, extra={"../../evil.txt": "x"})
    info = import_embeddings(indexed, good)
    assert info["dim"] == 16 and sorted(p.name for p in (indexed.index_dir / "dense").iterdir()) == sorted(DENSE_FILES)
    assert not (tmp_path.parent / "evil.txt").exists()
    assert DenseIndex.load(indexed.index_dir / "dense").emb.dtype == np.float32
    bad = tmp_path / "bad.zip"
    _fake_colab_zip(indexed, bad, pids=["sai-1", "sai-2"])
    with pytest.raises(ValueError, match="không khớp"):
        import_embeddings(indexed, bad)
    assert (indexed.index_dir / "dense" / "meta.json").exists()   # bản cũ còn nguyên


def test_export_embed_input(indexed):
    path = export_embed_input(indexed)
    with zipfile.ZipFile(path) as zf:
        assert sorted(zf.namelist()) == ["passages.parquet", "queries.parquet"]


def test_cli_day3_flow(settings, capsys):
    root = str(settings.root)
    assert main(["build-index", "--root", root]) == 0
    assert main(["embed", "--root", root, "--model", "hashing-test"]) == 0
    assert main(["retrieval-eval", "--root", root, "--modes", "bm25,dense,hybrid"]) == 0
    out = capsys.readouterr().out
    assert "| bm25 | tất cả |" in out and "| hybrid | tất cả |" in out
