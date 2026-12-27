"""Kiểm tra bổ sung sau khi chạy cấu hình C. Không gọi API, chỉ đọc kết quả đã lưu.

Chạy từ thư mục dự án:  python scripts/phase4_checks.py
1. C trên nhóm mệnh đề A đã đúng và nhóm A sai.
2. C theo chất lượng truy xuất: trượt bài gốc / đúng bài nhưng thiếu một phần Evidence / đủ Evidence.
3. Bảng chéo C với B và với B_ctx theo nhãn.
4. Các lỗi của C mà B hoặc B_ctx đoán đúng (lỗi do bộ đoạn C nhận được).
Kết quả in ra màn hình và ghi vào reports/phase4_checks.md.
"""

from __future__ import annotations

import argparse
from collections import Counter

from vifc_agent.compare import latest_runs
from vifc_agent.config import Settings
from vifc_agent.labels import LABELS
from vifc_agent.text import coverage


def clean(text: object, limit: int = 200) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + " …"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="thư mục dự án")
    ap.add_argument("--n", type=int, default=500, help="cỡ mẫu của các lượt chạy")
    ap.add_argument("--tag", default=None, help="tag của lượt chạy C cần xem (mặc định: lượt không có tag)")
    ap.add_argument("--examples", type=int, default=10)
    args = ap.parse_args()
    s = Settings.load(args.root)
    runs: dict[str, dict] = {}
    for meta, metrics, recs in latest_runs(s.runs_dir, "test", s.model_name):
        want = args.tag if meta["config"] == "C" else None
        if metrics["n"] == args.n and meta.get("tag") == want:
            runs[meta["config"]] = {r["uid"]: r for r in recs}
            if meta["config"] == "C":
                c_opts = meta["options"]
    missing = [c for c in ("A", "B", "B_ctx", "C") if c not in runs]
    if missing:
        raise SystemExit(f"Model {s.model_name}: chưa có lượt chạy {', '.join(missing)} với n = {args.n}" + (f", tag {args.tag}" if args.tag else ""))
    a, b, x, c = (runs[k] for k in ("A", "B", "B_ctx", "C"))
    uids = [u for u in c if u in a and u in b and u in x]
    out: list[str] = []

    def say(line: str = "") -> None:
        print(line)
        out.append(line)

    def acc(run: dict, us: list[str]) -> str:
        return f"{sum(run[u]['correct'] for u in us) / len(us):.3f}" if us else "-"

    def table(groups: list[tuple[str, list[str]]]) -> None:
        say("| Nhóm | Số mệnh đề | A | B | B_ctx | C |")
        say("|---|---|---|---|---|---|")
        for name, us in groups:
            say(f"| {name} | {len(us)} | " + " | ".join(acc(r, us) for r in (a, b, x, c)) + " |")

    say("# Kiểm tra bổ sung giai đoạn 4 (cấu hình C)")
    say()
    say(f"Model {s.model_name}. Tuỳ chọn của C: {c_opts}; {len(uids)} mệnh đề. Các ô là accuracy.")
    say()
    say("## 1. Theo việc A (không bằng chứng) đúng hay sai")
    say()
    table([("A đúng", [u for u in uids if a[u]["correct"]]), ("A sai", [u for u in uids if not a[u]["correct"]])])

    groups: dict[str, list[str]] = {"miss": [], "part": [], "full": []}
    for u in uids:
        gold_text = " ".join(e["text"] for e in c[u]["evidence"] if e.get("article_id") == c[u]["article_id"])
        if not gold_text:
            groups["miss"].append(u)
        else:
            groups["full" if coverage(c[u]["gold_evidence"], gold_text) >= 0.95 else "part"].append(u)
    say()
    say("## 2. Theo chất lượng truy xuất của C")
    say()
    table([("Trượt bài gốc", groups["miss"]), ("Đúng bài, thiếu một phần Evidence", groups["part"]),
           ("Phủ ≥ 0,95 Evidence", groups["full"])])

    say()
    say("## 3. Bảng chéo theo nhãn")
    for name, ref in (("B", b), ("B_ctx", x)):
        t = Counter((c[u]["gold"], ref[u]["correct"], c[u]["correct"]) for u in uids)
        say()
        for g in LABELS:
            say(f"    {g:<9} | cả hai đúng {t[(g, True, True)]:>3} | chỉ {name} đúng {t[(g, True, False)]:>3} | "
                f"chỉ C đúng {t[(g, False, True)]:>3} | cả hai sai {t[(g, False, False)]:>3}")

    lost = [u for u in uids if not c[u]["correct"] and (b[u]["correct"] or x[u]["correct"])]
    say()
    say(f"## 4. {len(lost)} mệnh đề C sai mà B hoặc B_ctx đúng")
    kinds = Counter(f"{c[u]['gold']} -> {c[u]['pred']}" for u in lost)
    say("Kiểu lỗi: " + (", ".join(f"{k}: {v}" for k, v in kinds.most_common()) or "không có"))
    where = {u: name for name, us in (("trượt bài", groups["miss"]), ("thiếu Evidence", groups["part"]),
                                      ("đủ Evidence", groups["full"])) for u in us}
    for u in lost[: args.examples]:
        r = c[u]
        say(f"- {u} {r['gold']} -> {r['pred']} | {where[u]} | {clean(r['claim'])}")
        say(f"  Evidence: {clean(r['gold_evidence'])}")
        say(f"  Lý do của C: {clean(r['rationale'], 260)}")

    s.reports_dir.mkdir(parents=True, exist_ok=True)
    path = s.reports_dir / "phase4_checks.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nĐã ghi {path}")


if __name__ == "__main__":
    main()
