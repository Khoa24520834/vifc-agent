"""Baseline chỉ nhìn mệnh đề: câu chữ của mệnh đề có để lộ nhãn không? Không gọi API.

Huấn luyện TF-IDF (âm tiết và cặp âm tiết) + hồi quy logistic 3 lớp chỉ trên cột mệnh đề của tập train,
chọn hệ số C trên dev, chấm trên mẫu test đã dùng cho A/B/B_ctx và trên toàn bộ test,
rồi so từng mệnh đề với cấu hình A (cũng không có bằng chứng).

Chạy từ thư mục dự án:  python scripts/claim_only_baseline.py
Kết quả in ra màn hình và ghi vào reports/claim_only_baseline.md.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp

from vifc_agent.compare import latest_runs
from vifc_agent.config import Settings
from vifc_agent.data import load_or_create_sample, load_split
from vifc_agent.labels import LABELS
from vifc_agent.metrics import bootstrap_ci, classification_metrics
from vifc_agent.text import tokenize

C_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


class Tfidf:
    """TF-IDF kiểu sublinear (1 + log tf), idf làm trơn, chuẩn hoá L2 từng dòng."""

    def __init__(self, docs: list[list[str]], min_df: int = 2):
        df = Counter(t for d in docs for t in set(d))
        if sum(c >= min_df for c in df.values()) < 50:  # dữ liệu giả lập rất nhỏ
            min_df = 1
        self.terms = sorted(t for t, c in df.items() if c >= min_df)
        self.index = {t: i for i, t in enumerate(self.terms)}
        n = len(docs)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1.0 for t in self.terms])

    def transform(self, docs: list[list[str]]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for r, d in enumerate(docs):
            tf = Counter(self.index[t] for t in d if t in self.index)
            if not tf:
                continue
            idx = np.fromiter(tf.keys(), dtype=np.int64, count=len(tf))
            v = (1.0 + np.log(np.fromiter(tf.values(), dtype=float, count=len(tf)))) * self.idf[idx]
            v /= np.linalg.norm(v)
            rows += [r] * len(idx)
            cols += idx.tolist()
            vals += v.tolist()
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(docs), len(self.terms)))


def fit_softmax(X: sparse.csr_matrix, y: np.ndarray, c: float, k: int = 3, maxiter: int = 500):
    """Hồi quy logistic đa lớp, phạt L2 (1/C)·||W||²/2 trên trọng số, không phạt hệ số chặn. Tối ưu L-BFGS."""
    n, d = X.shape
    Y = np.eye(k)[y]
    lam = 1.0 / c

    def loss_grad(theta: np.ndarray):
        W, b = theta[: d * k].reshape(d, k), theta[d * k:]
        Z = X @ W + b
        lse = logsumexp(Z, axis=1, keepdims=True)
        loss = float((lse.ravel() - Z[np.arange(n), y]).sum() + 0.5 * lam * np.sum(W * W))
        G = np.exp(Z - lse) - Y
        return loss, np.concatenate([(X.T @ G + lam * W).ravel(), G.sum(axis=0)])

    res = minimize(loss_grad, np.zeros(d * k + k), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return res.x[: d * k].reshape(d, k), res.x[d * k:]


def predict(X, W, b) -> list[str]:
    return [LABELS[i] for i in np.argmax(X @ W + b, axis=1)]


def latest_predictions(runs_dir: Path, config: str, n: int, model: str) -> dict[str, dict] | None:
    runs = [r for r in latest_runs(runs_dir, "test", model)
            if r[0]["config"] == config and r[1]["n"] == n and not r[0].get("tag")]
    return {r["uid"]: r for r in runs[-1][2]} if runs else None


def clean(text: object, limit: int) -> str:
    s = " ".join(str(text or "").split()).replace("|", "/")
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + " …"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="thư mục dự án")
    ap.add_argument("--n", type=int, default=500, help="cỡ mẫu test đã dùng cho A, B, B_ctx")
    ap.add_argument("--top", type=int, default=12, help="số từ mạnh nhất in cho mỗi nhãn")
    ap.add_argument("--examples", type=int, default=6, help="số ví dụ REFUTED mà A đoán đúng")
    args = ap.parse_args()
    s = Settings.load(args.root)

    train, dev, test = (load_split(x, s.raw_dir) for x in ("train", "dev", "test"))
    sample = load_or_create_sample(s, "test", args.n)
    toks = {name: [tokenize(t) for t in df["claim"]] for name, df in
            (("train", train), ("dev", dev), ("test", test), ("sample", sample))}
    vec = Tfidf(toks["train"])
    X = {name: vec.transform(t) for name, t in toks.items()}
    code = {lab: i for i, lab in enumerate(LABELS)}
    y_train = np.array([code[v] for v in train["label"]])

    out: list[str] = []

    def say(line: str = "") -> None:
        print(line)
        out.append(line)

    say("# Baseline chỉ nhìn mệnh đề (không LLM, không bằng chứng)")
    say()
    say(f"TF-IDF âm tiết + cặp âm tiết ({len(vec.terms):,} đặc trưng), hồi quy logistic 3 lớp; "
        f"huấn luyện trên {len(train):,} mệnh đề train, chọn C trên {len(dev):,} mệnh đề dev.")
    best = None
    tried = []
    for c in C_GRID:
        W, b = fit_softmax(X["train"], y_train, c)
        f1 = classification_metrics(dev["label"], predict(X["dev"], W, b))["macro_f1"]
        tried.append(f"C={c:g}: {f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, c, W, b)
    f1_dev, c_best, W, b = best
    say("Macro-F1 trên dev theo C: " + ", ".join(tried) + f" -> chọn C = {c_best:g}")

    pred_s = predict(X["sample"], W, b)
    m_s = classification_metrics(sample["label"], pred_s)
    lo, hi = bootstrap_ci(sample["label"], pred_s)
    m_t = classification_metrics(test["label"], predict(X["test"], W, b))
    per = m_s["per_label"]
    say()
    say("## Kết quả")
    say()
    say(f"- Mẫu test {m_s['n']} mệnh đề (cùng mẫu với A, B, B_ctx): macro-F1 {m_s['macro_f1']:.3f} "
        f"[{lo:.3f}; {hi:.3f}], accuracy {m_s['accuracy']:.3f}, F1 S/R/N "
        f"{per['SUPPORTED']['f1']:.3f} / {per['REFUTED']['f1']:.3f} / {per['NEI']['f1']:.3f}")
    say(f"- Toàn bộ test {m_t['n']:,} mệnh đề: macro-F1 {m_t['macro_f1']:.3f}, accuracy {m_t['accuracy']:.3f}")
    say("- Mốc so sánh: đoán ngẫu nhiên đều ba nhãn được macro-F1 khoảng 0,33. Dữ liệu chia theo mệnh đề, "
        "nên tên riêng của một bài cũng có trong các mệnh đề train cùng bài.")
    say()
    say("Ma trận nhầm lẫn trên mẫu (hàng = nhãn gốc, cột = dự đoán S / R / N):")
    for lab, row in zip(LABELS, m_s["confusion"]["matrix"]):
        say(f"    {lab:<9} " + " ".join(f"{v:>4}" for v in row))

    a = latest_predictions(s.runs_dir, "A", args.n, s.model_name)
    if a is None:
        say()
        say(f"(Chưa có lượt chạy A với n = {args.n}: bỏ qua phần so sánh với A.)")
    else:
        uids = list(sample["uid"])
        gold = dict(zip(sample["uid"], sample["label"]))
        mine = dict(zip(uids, pred_s))
        both = [u for u in uids if u in a]
        say()
        say("## So từng mệnh đề với A (cũng không có bằng chứng)")
        say()
        m_a = classification_metrics([gold[u] for u in both], [a[u]["pred"] for u in both])
        say(f"Ma trận nhầm lẫn của A trên {len(both)} mệnh đề (macro-F1 {m_a['macro_f1']:.3f}):")
        for lab, row in zip(LABELS, m_a["confusion"]["matrix"]):
            say(f"    {lab:<9} " + " ".join(f"{v:>4}" for v in row))
        say()
        t = Counter((gold[u], a[u]["pred"] == gold[u], mine[u] == gold[u]) for u in both)
        for g in LABELS:
            say(f"    {g:<9} | cả hai đúng {t[(g, True, True)]:>3} | chỉ A đúng {t[(g, True, False)]:>3} | "
                f"chỉ claim-only đúng {t[(g, False, True)]:>3} | cả hai sai {t[(g, False, False)]:>3}")
        ok_a = [u for u in both if a[u]["pred"] == gold[u] and gold[u] != "NEI"]
        also = sum(mine[u] == gold[u] for u in ok_a)
        say(f"Trong {len(ok_a)} mệnh đề SUPPORTED/REFUTED mà A đoán đúng, claim-only cũng đúng {also} "
            f"({also / len(ok_a):.0%})." if ok_a else "A không đoán đúng mệnh đề SUPPORTED/REFUTED nào.")

        refuted_ok = [u for u in ok_a if gold[u] == "REFUTED"]
        if refuted_ok:
            say()
            say(f"Ví dụ REFUTED mà A bác bỏ đúng ({min(args.examples, len(refuted_ok))} trong {len(refuted_ok)}): "
                "lý do nêu sự thật cụ thể là dấu hiệu trí nhớ, lý do chỉ bám vào câu chữ là dấu hiệu từ ngữ.")
            for u in refuted_ok[: args.examples]:
                say(f"- {u} | claim-only: {mine[u]} | {clean(a[u]['claim'], 160)}")
                say(f"  -> A: {clean(a[u].get('rationale'), 240)}")

    say()
    say("## Từ và cặp từ đẩy mạnh nhất về mỗi nhãn (số mệnh đề train chứa từ đó: S / R / N)")
    by_label = {lab: Counter() for lab in LABELS}
    for lab, d in zip(train["label"], toks["train"]):
        by_label[lab].update(set(d))
    k = len(LABELS)
    for j, lab in enumerate(LABELS):
        contrast = W[:, j] - (W.sum(axis=1) - W[:, j]) / (k - 1)
        top = np.argsort(-contrast)[: args.top]
        items = []
        for i in top:
            term = vec.terms[i]
            counts = " / ".join(str(by_label[x][term]) for x in LABELS)
            items.append(f"“{term.replace('_', ' ')}” ({counts})")
        say(f"- {lab}: " + ", ".join(items))

    path = s.reports_dir / "claim_only_baseline.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nĐã ghi {path}")


if __name__ == "__main__":
    main()
