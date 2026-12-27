"""Chấm cuối trên toàn bộ tập test, tách mệnh đề CHƯA dùng khỏi mẫu 500 đã xem khi thiết kế. Không gọi API.

Cần chạy trước với --n 1447: B, C, C --judge facts --tag facts, D --judge facts --read-article --tag read-facts.
Số chính của báo cáo là nhóm "chưa dùng"; "toàn bộ test" để đặt cạnh số của bài báo gốc.

Chạy từ thư mục dự án:  python scripts/final_eval.py
Kết quả in ra màn hình và ghi vào reports/final_eval.md.
"""

from __future__ import annotations

import argparse
from collections import Counter

from vifc_agent.compare import latest_runs
from vifc_agent.config import Settings
from vifc_agent.data import load_or_create_sample, load_split
from vifc_agent.labels import LABELS
from vifc_agent.metrics import bootstrap_ci, classification_metrics, paired_bootstrap

PAIRS = (("C facts", "C"), ("D read-facts", "C facts"), ("D read-facts", "C"), ("D read-facts", "B"), ("C facts", "B"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="thư mục dự án")
    ap.add_argument("--seen-n", type=int, default=500, help="cỡ mẫu test đã dùng khi thiết kế")
    args = ap.parse_args()
    s = Settings.load(args.root)
    test = load_split("test", s.raw_dir)
    n = len(test)
    seen = set(load_or_create_sample(s, "test", args.seen_n)["uid"])
    runs: dict[str, tuple[dict, dict]] = {}
    for meta, m, recs in latest_runs(s.runs_dir, "test", s.model_name):
        if m["n"] == n:
            runs[meta["config"] + (f" {meta['tag']}" if meta.get("tag") else "")] = (m, {r["uid"]: r for r in recs})
    if not runs:
        raise SystemExit(f"Model {s.model_name}: chưa có lượt chạy nào trên đủ {n} mệnh đề test (dùng --n {n}).")
    out: list[str] = []

    def say(line: str = "") -> None:
        print(line)
        out.append(line)

    uids = list(test["uid"])
    groups = (("Chưa dùng khi thiết kế (số chính)", [u for u in uids if u not in seen]),
              (f"Mẫu {len(seen)} đã xem", [u for u in uids if u in seen]), ("Toàn bộ test", uids))
    say(f"# Kết quả cuối trên test, model {s.model_name}")
    for title, us in groups:
        if not us:
            continue
        gold = [runs[next(iter(runs))][1][u]["gold"] for u in us]
        g = Counter(gold)
        say()
        say(f"## {title}: {len(us)} mệnh đề (S {g['SUPPORTED']}, R {g['REFUTED']}, N {g['NEI']})")
        say()
        say("| Cấu hình | Accuracy | Macro-F1 [KTC 95%] | F1 S / R / N | Đúng S / R / N |")
        say("|---|---|---|---|---|")
        for name, (_, recs) in runs.items():
            pred = [recs[u]["pred"] for u in us]
            m = classification_metrics(gold, pred)
            lo, hi = bootstrap_ci(gold, pred, seed=s.seed)
            c = Counter(a for a, b in zip(gold, pred) if a == b)
            say(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} [{lo:.3f}; {hi:.3f}] | "
                + " / ".join(f"{m['per_label'][x]['f1']:.3f}" for x in LABELS) + " | "
                + " / ".join(str(c[x]) for x in LABELS) + " |")
        say()
        for a, b in PAIRS:
            if a in runs and b in runs:
                r = paired_bootstrap(gold, [runs[b][1][u]["pred"] for u in us], [runs[a][1][u]["pred"] for u in us])
                say(f"- {a} − {b}: {r['delta_macro_f1']:+.3f} [{r['ci95'][0]:+.3f}; {r['ci95'][1]:+.3f}]")
    say()
    say("## Chi phí và tốc độ (tính như không có cache)")
    say()
    say("| Cấu hình | Token/mệnh đề | USD cho cả tập | USD/1.000 mệnh đề | P50 / P95 (giây) | Lỗi |")
    say("|---|---|---|---|---|---|")
    for name, (m, _) in runs.items():
        cost = m["cost_usd_if_uncached"]
        per = f"{cost / n * 1000:.2f}" if cost is not None else "-"
        say(f"| {name} | {m['tokens_per_claim']:,.0f} | {cost} | {per} | "
            f"{m['latency_s']['p50']} / {m['latency_s']['p95']} | {m['errors']} |")
        if m.get("agent"):
            say(f"|   ↳ vòng lặp: TB {m['agent']['mean_rounds']} vòng, dừng vì {m['agent']['stop_reasons']} | | | | | |")
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "final_eval.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nĐã ghi {s.reports_dir / 'final_eval.md'}")


if __name__ == "__main__":
    main()
