"""So các biến thể của C và D trên cùng một mẫu. Không gọi API, chỉ đọc kết quả đã lưu.

Chạy từ thư mục dự án:  python scripts/ablation.py --split dev --n 400
Biến thể dùng --judge facts có thêm một dòng "nhãn model tự chọn": cùng lượt gọi, nhưng lấy nhãn model ghi ra
thay cho nhãn do code suy ra từ từng chi tiết. Kết quả ghi vào reports/ablation_<split>_n<n>.md.
"""

from __future__ import annotations

import argparse
from collections import Counter

from vifc_agent.compare import latest_runs
from vifc_agent.config import Settings
from vifc_agent.labels import LABELS
from vifc_agent.metrics import bootstrap_ci, classification_metrics, paired_bootstrap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="thư mục dự án")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--baseline", default="C", help="tên dòng làm gốc cho phép so cặp")
    args = ap.parse_args()
    s = Settings.load(args.root)
    runs = [r for r in latest_runs(s.runs_dir, args.split, s.model_name) if r[1]["n"] == args.n]
    if not runs:
        raise SystemExit(f"Model {s.model_name}: chưa có lượt chạy nào trên {args.split} với n = {args.n}.")
    rows: list[tuple[str, dict, dict, dict]] = []   # tên, meta, metrics, uid -> (gold, pred)
    for meta, m, recs in runs:
        name = meta["config"] + (f" {meta['tag']}" if meta.get("tag") else "")
        rows.append((name, meta, m, {r["uid"]: (r["gold"], r["pred"]) for r in recs}))
        if meta["options"].get("judge") == "facts":
            rows.append((f"{name} · nhãn model tự chọn", meta, m,
                         {r["uid"]: (r["gold"], r.get("label_llm") or r["pred"]) for r in recs}))
    out: list[str] = []

    def say(line: str = "") -> None:
        print(line)
        out.append(line)

    say(f"# Biến thể trên {args.split}, {args.n} mệnh đề, model {s.model_name}")
    say()
    say("| Biến thể | Macro-F1 [KTC 95%] | Đúng S / R / N | N→S | N→R | S→N | R→N | Token/mệnh đề | USD | Lỗi |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for name, _, m, pred in rows:
        gold, hat = zip(*pred.values())
        lo, hi = bootstrap_ci(gold, hat, seed=s.seed)
        c = Counter(zip(gold, hat))
        say(f"| {name} | {classification_metrics(gold, hat)['macro_f1']:.3f} [{lo:.3f}; {hi:.3f}] | "
            + " / ".join(str(c[(g, g)]) for g in LABELS)
            + f" | {c[('NEI', 'SUPPORTED')]} | {c[('NEI', 'REFUTED')]} | {c[('SUPPORTED', 'NEI')]} | {c[('REFUTED', 'NEI')]}"
              f" | {m['tokens_per_claim']:,.0f} | {m['cost_usd_if_uncached']} | {m['errors']} |")
    base = next((r for r in rows if r[0] == args.baseline), None)
    if base:
        say()
        say(f"So cặp với {args.baseline} (paired bootstrap, 2000 lần):")
        for name, _, _, pred in rows:
            if name == base[0]:
                continue
            if set(pred) != set(base[3]):
                say(f"- {name}: khác tập mẫu, bỏ qua")
                continue
            us = list(pred)
            r = paired_bootstrap([pred[u][0] for u in us], [base[3][u][1] for u in us], [pred[u][1] for u in us])
            say(f"- {name}: Δ macro-F1 {r['delta_macro_f1']:+.3f} [{r['ci95'][0]:+.3f}; {r['ci95'][1]:+.3f}]")
    agents = [(n, m["agent"]) for n, _, m, _ in rows if m.get("agent") and "nhãn model" not in n]
    if agents:
        say()
        say("Vòng lặp agent:")
        for name, a in agents:
            say(f"- {name}: trung bình {a['mean_rounds']} vòng, phân bố {a['rounds_hist']}, lý do dừng {a['stop_reasons']}")
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    path = s.reports_dir / f"ablation_{args.split}_n{args.n}.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nĐã ghi {path}")


if __name__ == "__main__":
    main()
