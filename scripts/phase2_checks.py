"""Kiểm tra bổ sung sau giai đoạn 2 (A, B, B_ctx). Không gọi API, chỉ đọc kết quả đã lưu.

Chạy từ thư mục dự án:  python scripts/phase2_checks.py
1. Bảng chéo B và B_ctx theo nhãn.
2. Các mệnh đề cả B và B_ctx đều sai -> reports/hard_cases_B_Bctx.md (thêm cột để chấm tay).
3. B_ctx: mệnh đề có bài chạm trần 20 đoạn (có thể bị cắt) so với phần còn lại.
4. A: các mệnh đề đoán đúng SUPPORTED/REFUTED và lý do, để xem model dựa vào trí nhớ hay vào câu chữ.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from vifc_agent.compare import latest_runs
from vifc_agent.config import Settings

LABELS = ("SUPPORTED", "REFUTED", "NEI")


def load_run(runs_dir: Path, config: str, n: int, model: str) -> dict[str, dict]:
    runs = [r for r in latest_runs(runs_dir, "test", model)
            if r[0]["config"] == config and r[1]["n"] == n and not r[0].get("tag")]
    if not runs:
        raise SystemExit(f"Model {model}: chưa có lượt chạy {config} với n = {n} trong {runs_dir}")
    return {r["uid"]: r for r in runs[-1][2]}


def clean(text: object, limit: int = 400) -> str:
    s = " ".join(str(text or "").split()).replace("|", "/")
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + " …"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="thư mục dự án")
    ap.add_argument("--n", type=int, default=500, help="cỡ mẫu của các lượt chạy")
    ap.add_argument("--examples", type=int, default=8, help="số ví dụ lý do của A")
    args = ap.parse_args()
    root = Path(args.root)
    runs = root / "reports" / "runs"
    model = Settings.load(root).model_name
    print(f"Model {model}")
    a, b, x = (load_run(runs, c, args.n, model) for c in ("A", "B", "B_ctx"))
    uids = [u for u in b if u in x and u in a]

    print("1. Bảng chéo B và B_ctx")
    t = Counter((b[u]["gold"], b[u]["correct"], x[u]["correct"]) for u in uids)
    for g in LABELS:
        print(f"   {g:<9} | cả hai đúng {t[(g, True, True)]:>3} | chỉ B đúng {t[(g, True, False)]:>3} | "
              f"chỉ B_ctx đúng {t[(g, False, True)]:>3} | cả hai sai {t[(g, False, False)]:>3}")
    either = sum(b[u]["correct"] or x[u]["correct"] for u in uids)
    print(f"   Ít nhất một cấu hình đúng: {either} / {len(uids)}")

    hard = [u for u in uids if not b[u]["correct"] and not x[u]["correct"]]
    lines = ["# Mệnh đề cả B và B_ctx đều sai", "",
             "Cột cuối để chấm tay: model sai thật / nhãn đáng ngờ / ranh giới REFUTED–NEI mơ hồ.", "",
             "| uid | Nhãn gốc | B | B_ctx | A | Mệnh đề | Câu Evidence | Lý do của B | Chấm lại |",
             "|---|---|---|---|---|---|---|---|---|"]
    for u in hard:
        lines.append(f"| {u} | {b[u]['gold']} | {b[u]['pred']} | {x[u]['pred']} | {a[u]['pred']} | "
                     f"{clean(b[u]['claim'])} | {clean(b[u].get('gold_evidence'))} | {clean(b[u].get('rationale'), 300)} | |")
    out = root / "reports" / "hard_cases_B_Bctx.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pairs = Counter((b[u]["pred"], x[u]["pred"]) for u in hard).most_common()
    print(f"\n2. {len(hard)} mệnh đề cả hai đều sai -> {out}")
    print("   Cặp dự đoán (B, B_ctx) thường gặp:", ", ".join(f"{p[0]}/{p[1]}: {c}" for p, c in pairs))

    cut = [u for u in uids if len(x[u].get("evidence") or []) >= 20]
    rest = [u for u in uids if len(x[u].get("evidence") or []) < 20]

    def acc(us: list[str]) -> str:
        return f"{sum(x[u]['correct'] for u in us) / len(us):.3f}" if us else "-"

    print(f"\n3. B_ctx: {len(cut)} mệnh đề có bài chạm trần 20 đoạn (có thể bị cắt), accuracy {acc(cut)}; "
          f"{len(rest)} mệnh đề còn lại, accuracy {acc(rest)}")

    ok = [a[u] for u in uids if a[u]["correct"] and a[u]["gold"] != "NEI"]
    print(f"\n4. A đoán đúng {len(ok)} mệnh đề SUPPORTED/REFUTED không cần bằng chứng; {args.examples} ví dụ:")
    for r in ok[:args.examples]:
        print(f"   - {r['uid']} {r['gold']} | {clean(r['claim'], 110)}\n     -> {clean(r['rationale'], 220)}")


if __name__ == "__main__":
    main()
