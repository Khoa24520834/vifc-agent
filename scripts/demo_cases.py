"""Chọn mệnh đề để demo từ lượt chạy cuối của agent D. Không gọi API.

Các mệnh đề này đã nằm trong cache, nên trên giao diện chúng trả lời gần như tức thì và không tốn tiền.

Chạy từ thư mục dự án:  python scripts/demo_cases.py
Kết quả in ra màn hình và ghi vào reports/demo_cases.md.
"""

from __future__ import annotations

import argparse

from vifc_agent.compare import latest_runs
from vifc_agent.config import Settings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="thư mục dự án")
    ap.add_argument("--tag", default="read-facts")
    ap.add_argument("--per-group", type=int, default=3)
    args = ap.parse_args()
    s = Settings.load(args.root)
    runs = [r for r in latest_runs(s.runs_dir, "test", s.model_name) if r[0]["config"] == "D" and r[0].get("tag") == args.tag]
    if not runs:
        raise SystemExit(f"Model {s.model_name}: chưa có lượt chạy D với tag {args.tag}.")
    recs = max(runs, key=lambda r: r[1]["n"])[2]

    def nice(r: dict) -> bool:
        return not r.get("error") and 40 <= len(r["claim"]) <= 220 and 2 <= len(r.get("details") or []) <= 5

    def order(r: dict):   # ưu tiên tự tin cao, mệnh đề ngắn; uid để kết quả luôn như nhau
        return (-r["confidence"], len(r["claim"]), r["uid"])

    read = lambda r: r["agent"]["stop_reason"] == "article_read"  # noqa: E731
    groups = [
        ("Đúng, SUPPORTED: mọi chi tiết đều có bằng chứng", lambda r: r["correct"] and r["gold"] == "SUPPORTED"),
        ("Đúng, REFUTED: chỉ ra chi tiết bị sửa", lambda r: r["correct"] and r["gold"] == "REFUTED"),
        ("Đúng, NEI: agent đọc cả bài mà vẫn thiếu", lambda r: r["correct"] and r["gold"] == "NEI" and read(r)),
        ("Đúng, REFUTED nhờ đi thêm một vòng",
         lambda r: r["correct"] and r["gold"] == "REFUTED" and r["agent"]["rounds"] > 1),
        ("SAI, NEI → REFUTED: dùng để nói về hạn chế", lambda r: r["gold"] == "NEI" and r["pred"] == "REFUTED"),
    ]
    out = [f"# Mệnh đề gợi ý cho demo (agent D, {len(recs)} mệnh đề test)", "",
           "Trên giao diện, gõ mã (vd test-00123) vào ô chọn mệnh đề mẫu. Đọc lại nội dung trước khi demo."]
    for title, cond in groups:
        out += ["", f"## {title}"]
        chosen = sorted((r for r in recs if nice(r) and cond(r)), key=order)[: args.per_group]
        for r in chosen:
            out.append(f"- **{r['uid']}** ({r['agent']['rounds']} vòng, tự tin {r['confidence']:.2f}) {' '.join(r['claim'].split())}")
            out += [f"  - {d['status']}: {d['detail']} {d['evidence_ids'] or ''}".rstrip() for d in r["details"]]
        if not chosen:
            out.append("- (không có mệnh đề phù hợp)")
    text = "\n".join(out) + "\n"
    print(text)
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "demo_cases.md").write_text(text, encoding="utf-8")
    print(f"Đã ghi {s.reports_dir / 'demo_cases.md'}")


if __name__ == "__main__":
    main()
