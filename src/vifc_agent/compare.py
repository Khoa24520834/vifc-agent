"""Bảng so sánh các lượt chạy và kiểm định cặp (paired bootstrap) so với một cấu hình gốc."""

from __future__ import annotations

from pathlib import Path

from vifc_agent.metrics import paired_bootstrap
from vifc_agent.runner import is_valid_run, list_runs, load_run

ORDER = {"A": 0, "B": 1, "B_ctx": 2, "C": 3, "D": 4}


def latest_runs(runs_dir: Path, split: str | None = None, model: str | None = None) -> list[tuple[dict, dict, list[dict]]]:
    """Lượt chạy mới nhất cho mỗi (cấu hình, model, split, n, tag); bỏ lượt hỏng (nhiều lỗi gọi LLM)."""
    latest: dict[tuple, tuple] = {}
    for d in list_runs(runs_dir):
        meta, metrics, records = load_run(d)
        if (split and meta["split"] != split) or (model and meta["settings"]["model"] != model) \
                or not is_valid_run(metrics):
            continue
        key = (meta["config"], meta["settings"]["model"], meta["split"], metrics["n"], meta.get("tag"))
        latest[key] = (meta | {"dir": d.name}, metrics, records)
    return sorted(latest.values(), key=lambda x: (ORDER.get(x[0]["config"], 9), x[0]["dir"]))


def comparable_runs(runs_dir: Path, split: str | None = None,
                    n: int | None = None, model: str | None = None) -> tuple[list[tuple[dict, dict, list[dict]]], int]:
    """Các lượt chạy so sánh được với nhau: cùng cỡ mẫu n.

    Lượt chạy thử bằng `--limit` có n nhỏ hơn mẫu đầy đủ; trộn chúng vào bảng làm kiểm định cặp hỏng
    (khác tập mệnh đề). n=None: lấy cỡ mẫu lớn nhất. Trả về (các lượt giữ lại, số lượt bị bỏ qua).
    """
    runs = latest_runs(runs_dir, split, model)
    if not runs:
        return [], 0
    size = n if n is not None else max(m["n"] for _, m, _ in runs)
    kept = [r for r in runs if r[1]["n"] == size]
    return kept, len(runs) - len(kept)


def comparison_markdown(runs, baseline: str | None = None, skipped: int = 0) -> str:
    if not runs:
        return "Chưa có lượt chạy nào trong reports/runs.\n"
    lines = ["# So sánh các cấu hình", "",
             "| Cấu hình | Model | n | Accuracy | Macro-F1 [KTC 95%] | F1 S / R / N | Hit@5 | Token/mệnh đề | "
             "Chi phí (USD) | P50 / P95 (s) | Lỗi |", "|---" * 11 + "|"]
    for meta, m, _ in runs:
        f1 = " / ".join(f"{m['per_label'][k]['f1']:.3f}" for k in ("SUPPORTED", "REFUTED", "NEI"))
        hit = m["retrieval"]["all"].get("article_hit@5") if m.get("retrieval") else None
        cost = m.get("cost_usd_if_uncached")
        lat = m["latency_s"]
        name = meta["config"] + (f" ({meta['tag']})" if meta.get("tag") else "")
        lines.append(
            f"| {name} | {meta['settings']['model']} | {m['n']} | {m['accuracy']:.3f} | "
            f"**{m['macro_f1']:.3f}** [{m['macro_f1_ci95'][0]:.3f}, {m['macro_f1_ci95'][1]:.3f}] | {f1} | "
            f"{'-' if hit is None else f'{hit:.3f}'} | {m['tokens_per_claim']:,} | "
            f"{'-' if cost is None else cost} | {lat['p50']} / {lat['p95']} | {m['errors']} |")
    if any(meta["settings"]["backend"] == "mock" for meta, _, _ in runs):
        lines += ["", "> Có lượt chạy bằng backend mock: chỉ để kiểm tra chương trình."]
    lines += ["", "Chi phí tính như khi không có cache (để so sánh công bằng giữa các cấu hình)."]
    if skipped:
        sizes = sorted({m["n"] for _, m, _ in runs})
        lines.append(f"Chỉ gồm các lượt chạy có n = {', '.join(map(str, sizes))}; bỏ qua {skipped} lượt chạy "
                     "có cỡ mẫu khác (thường là lượt chạy thử bằng --limit). Chọn cỡ khác bằng --n.")

    models = list(dict.fromkeys(meta["settings"]["model"] for meta, _, _ in runs))
    if baseline:
        # so với cấu hình gốc của CÙNG model; ưu tiên lượt không gắn tag (biến thể như fewshot3 không làm gốc)
        pairs = []
        for model in models:
            group = [r for r in runs if r[0]["settings"]["model"] == model]
            cands = [r for r in group if r[0]["config"] == baseline]
            base = next((r for r in cands if not r[0].get("tag")), cands[0] if cands else None)
            pairs += [(_name(r[0], models), base, r) for r in group if base and r is not base]
        lines += _paired_table(f"So sánh cặp với cấu hình {baseline}", pairs)
    if len(models) > 1:
        pairs = []
        for r in runs:
            base = next(x for x in runs if x[0]["config"] == r[0]["config"] and x[0].get("tag") == r[0].get("tag"))
            if base is not r:
                pairs.append((f"{_name(r[0], models)} so với {base[0]['settings']['model']}", base, r))
        lines += _paired_table("Cùng cấu hình, khác model", pairs)
    return "\n".join(lines) + "\n"


def _name(meta: dict, models: list[str]) -> str:
    return meta["config"] + (f" ({meta['tag']})" if meta.get("tag") else "") \
        + (f" · {meta['settings']['model']}" if len(models) > 1 else "")


def _paired_table(title: str, pairs) -> list[str]:
    if not pairs:
        return []
    lines = ["", f"## {title} (paired bootstrap, 2000 lần)", "",
             "| Cấu hình | Δ Macro-F1 | KTC 95% | P(tốt hơn) |", "|---|---|---|---|"]
    for name, (_, _, b_recs), (_, _, recs) in pairs:
        b_pred = {r["uid"]: r["pred"] for r in b_recs}
        if {r["uid"] for r in recs} != set(b_pred):
            lines.append(f"| {name} | (khác tập mẫu, bỏ qua) | | |")
            continue
        res = paired_bootstrap([r["gold"] for r in recs], [b_pred[r["uid"]] for r in recs], [r["pred"] for r in recs])
        lines.append(f"| {name} | {res['delta_macro_f1']:+.4f} | "
                     f"[{res['ci95'][0]:+.4f}, {res['ci95'][1]:+.4f}] | {res['p_b_better']:.3f} |")
    return lines + ["", "KTC không chứa 0 thì chênh lệch có ý nghĩa ở mức 5%."]
