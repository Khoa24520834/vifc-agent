"""Kiểm tra bổ sung sau giai đoạn 3 (truy xuất). Không gọi API, không ghi đè reports/retrieval_eval.md.

Chạy từ thư mục dự án:  python scripts/phase3_checks.py
1. So BM25, dense, hybrid trên toàn bộ dev (để CHỌN) và trên mẫu test (chỉ để báo cáo), có kiểm định cặp.
2. Độ phủ chặt: chỉ tính các đoạn thuộc bài gốc; kèm mức nền khi lấy 5 đoạn của một bài ngẫu nhiên khác.
3. Danh sách mệnh đề test trượt bài gốc khỏi top-5.
Kết quả in ra màn hình và ghi vào reports/phase3_checks.md.
"""

from __future__ import annotations

import argparse

import numpy as np

from vifc_agent.config import Settings
from vifc_agent.corpus import load_passages
from vifc_agent.data import load_or_create_sample, load_split
from vifc_agent.retriever import Retriever
from vifc_agent.text import coverage

MODES = ("bm25", "dense", "hybrid")


def clean(text: object, limit: int = 180) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + " …"


def paired_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 5000) -> tuple[float, float, float]:
    """Chênh lệch trung bình x - y trên cùng mệnh đề, khoảng tin cậy bootstrap 95%."""
    d = x - y
    rng = np.random.default_rng(0)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="thư mục dự án")
    ap.add_argument("--n", type=int, default=500, help="cỡ mẫu test")
    args = ap.parse_args()
    s = Settings.load(args.root)
    out: list[str] = []

    def say(line: str = "") -> None:
        print(line)
        out.append(line)

    retrievers = {m: Retriever.from_settings(s, mode=m, allow_local_model=False) for m in MODES}
    by_article = load_passages(s.corpus_dir).groupby("article_id")["text"].apply(list).to_dict()
    articles = sorted(by_article)
    sets = {"dev": load_split("dev", s.raw_dir), "test": load_or_create_sample(s, "test", args.n)}
    hits_all: dict = {}

    say("# Kiểm tra bổ sung giai đoạn 3 (truy xuất)")
    for name, df in sets.items():
        rows = df.to_dict("records")
        say()
        say(f"## {name}: {len(rows)} mệnh đề" + (" (dùng để chọn cách truy xuất)" if name == "dev" else " (chỉ để báo cáo)"))
        say()
        say("| Phương pháp | Hit@1 | Hit@5 | MRR@10 | Phủ@5, mọi đoạn | Phủ@5, chỉ đoạn bài gốc | "
            "Phủ ≥ 0,95 bằng đoạn bài gốc | Số bài khác nhau trong top-5 |")
        say("|---|---|---|---|---|---|---|---|")
        res: dict = {}
        for m in MODES:
            h5, mrr, h1, cov, strict, n_art = [], [], [], [], [], []
            for r in rows:
                hits = retrievers[m].search(r["claim"], k=10)
                hits_all[(name, m, r["uid"])] = hits
                rank = next((h.rank for h in hits if h.article_id == r["article_id"]), None)
                h1.append(rank == 1)
                h5.append(rank is not None and rank <= 5)
                mrr.append(1 / rank if rank else 0.0)
                n_art.append(len({h.article_id for h in hits[:5]}))
                if r["evidence"]:
                    cov.append(coverage(r["evidence"], " ".join(h.text for h in hits[:5])))
                    strict.append(coverage(r["evidence"], " ".join(
                        h.text for h in hits[:5] if h.article_id == r["article_id"])))
            res[m] = {"Hit@5": np.array(h5, float), "MRR@10": np.array(mrr), "phủ chặt": np.array(strict)}
            say(f"| {m} | {np.mean(h1):.3f} | {np.mean(h5):.3f} ({sum(h5)}/{len(h5)}) | {np.mean(mrr):.3f} | "
                f"{np.mean(cov):.3f} | {np.mean(strict):.3f} | {np.mean(np.array(strict) >= 0.95):.3f} | {np.mean(n_art):.2f} |")
        rng = np.random.default_rng(0)
        base = []
        for r in rows:
            if r["evidence"] and len(articles) > 1:
                other = r["article_id"]
                while other == r["article_id"]:
                    other = articles[int(rng.integers(len(articles)))]
                base.append(coverage(r["evidence"], " ".join(by_article[other][:5])))
        say()
        say(f"Mức nền: 5 đoạn đầu của một bài ngẫu nhiên khác đã phủ {np.mean(base):.3f} số âm tiết của Evidence.")
        say()
        say("So cặp trên cùng mệnh đề (chênh lệch, khoảng tin cậy 95%):")
        for a, b in (("bm25", "hybrid"), ("bm25", "dense"), ("hybrid", "dense")):
            parts = []
            for metric in ("Hit@5", "MRR@10", "phủ chặt"):
                d, lo, hi = paired_ci(res[a][metric], res[b][metric])
                parts.append(f"{metric} {d:+.3f} [{lo:+.3f}; {hi:+.3f}]")
            say(f"- {a} − {b}: " + ", ".join(parts))

    say()
    say("## Mệnh đề test trượt bài gốc khỏi top-5")
    rows = sets["test"].to_dict("records")
    miss = {m: [r for r in rows if all(h.article_id != r["article_id"] for h in hits_all[("test", m, r["uid"])][:5])]
            for m in MODES}
    ids = {m: {r["uid"] for r in v} for m, v in miss.items()}
    say()
    say("Số ca trượt: " + ", ".join(f"{m} {len(ids[m])}" for m in MODES)
        + f"; BM25 và dense cùng trượt {len(ids['bm25'] & ids['dense'])}; cả ba cùng trượt "
        f"{len(ids['bm25'] & ids['dense'] & ids['hybrid'])}")
    for r in rows:
        who = [m for m in MODES if r["uid"] in ids[m]]
        if "bm25" in who or "hybrid" in who:
            top = hits_all[("test", who[0], r["uid"])]
            say(f"- {r['uid']} {r['label']} | trượt ở: {', '.join(who)}")
            say(f"  Mệnh đề: {clean(r['claim'])}")
            say(f"  Evidence: {clean(r['evidence'])}")
            if top:
                say(f"  Đoạn hạng 1 ({who[0]}): {clean(top[0].text)}")

    path = s.reports_dir / "phase3_checks.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nĐã ghi {path}")


if __name__ == "__main__":
    main()
