"""Độ đo phân loại (macro-F1, accuracy, ma trận nhầm lẫn), khoảng tin cậy bootstrap,
so sánh cặp hai cấu hình, thống kê độ trễ và ước tính chi phí. Không phụ thuộc scikit-learn."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from vifc_agent.labels import LABELS


def _encode(y: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    idx = {lab: i for i, lab in enumerate(labels)}
    return np.array([idx[v] for v in y], dtype=np.int64)


def _cm_from_codes(t: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(t * k + p, minlength=k * k).reshape(k, k)


def _f1s(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    pred, gold = cm.sum(axis=0), cm.sum(axis=1)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, gold, out=np.zeros_like(tp), where=gold > 0)
    return np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS) -> float:
    k = len(labels)
    return float(_f1s(_cm_from_codes(_encode(y_true, labels), _encode(y_pred, labels), k)).mean())


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str],
                           labels: Sequence[str] = LABELS) -> dict:
    """Hàng của ma trận nhầm lẫn = nhãn đúng, cột = nhãn dự đoán. Macro-F1 lấy trung bình trên đủ 3 nhãn."""
    k = len(labels)
    t, p = _encode(y_true, labels), _encode(y_pred, labels)
    cm = _cm_from_codes(t, p, k)
    tp = np.diag(cm)
    pred, gold = cm.sum(axis=0), cm.sum(axis=1)
    f1 = _f1s(cm)
    per = {}
    for i, lab in enumerate(labels):
        per[lab] = {"precision": round(float(tp[i] / pred[i]) if pred[i] else 0.0, 4),
                    "recall": round(float(tp[i] / gold[i]) if gold[i] else 0.0, 4),
                    "f1": round(float(f1[i]), 4), "support": int(gold[i])}
    n = int(cm.sum())
    return {
        "n": n,
        "accuracy": round(float(tp.sum() / n) if n else 0.0, 4),
        "macro_f1": round(float(f1.mean()), 4),
        "weighted_f1": round(float((f1 * gold).sum() / n) if n else 0.0, 4),
        "per_label": per,
        "confusion": {"labels": list(labels), "matrix": cm.tolist()},
    }


def bootstrap_ci(y_true: Sequence[str], y_pred: Sequence[str], n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05, labels: Sequence[str] = LABELS) -> tuple[float, float]:
    """Khoảng tin cậy (1 - alpha) của macro-F1 bằng bootstrap phân vị."""
    k = len(labels)
    t, p = _encode(y_true, labels), _encode(y_pred, labels)
    if len(t) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        scores[b] = _f1s(_cm_from_codes(t[idx], p[idx], k)).mean()
    lo, hi = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return round(float(lo), 4), round(float(hi), 4)


def paired_bootstrap(y_true: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str],
                     n_boot: int = 2000, seed: int = 0, labels: Sequence[str] = LABELS) -> dict:
    """So sánh cặp trên CÙNG tập mẫu: chênh lệch macro-F1 (B - A), khoảng tin cậy 95% và P(B > A)."""
    k = len(labels)
    t, a, b = (_encode(x, labels) for x in (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        diffs[i] = (_f1s(_cm_from_codes(t[idx], b[idx], k)).mean()
                    - _f1s(_cm_from_codes(t[idx], a[idx], k)).mean())
    observed = _f1s(_cm_from_codes(t, b, k)).mean() - _f1s(_cm_from_codes(t, a, k)).mean()
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"delta_macro_f1": round(float(observed), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_b_better": round(float((diffs > 0).mean()), 4)}


def latency_stats(values: Sequence[float]) -> dict:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {"mean": None, "p50": None, "p95": None}
    return {"mean": round(float(arr.mean()), 3), "p50": round(float(np.median(arr)), 3),
            "p95": round(float(np.quantile(arr, 0.95)), 3)}


def estimate_cost(usage: dict, price_in_per_m: float | None, price_out_per_m: float | None) -> float | None:
    """Gemini tính token thinking theo giá output. Trả None nếu chưa khai báo giá."""
    if price_in_per_m is None or price_out_per_m is None:
        return None
    out_tokens = usage.get("output_tokens", 0) + usage.get("thinking_tokens", 0)
    return round(usage.get("prompt_tokens", 0) / 1e6 * price_in_per_m + out_tokens / 1e6 * price_out_per_m, 4)
