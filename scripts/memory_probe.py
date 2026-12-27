"""Phép thử trí nhớ: khi bằng chứng là của bài KHÁC, model có trả NEI như prompt yêu cầu không? CÓ GỌI API.

Lấy các mệnh đề SUPPORTED/REFUTED mà cấu hình A (không bằng chứng) đã đoán đúng, tức là model có thể đã biết sẵn.
Với mỗi mệnh đề, thay bằng chứng bằng 5 đoạn không thuộc bài gốc:
  random : 5 đoạn của một bài ngẫu nhiên khác (chắc chắn không liên quan);
  miss   : top-5 BM25 sau khi loại bài gốc (giống lúc truy xuất trượt; đôi khi bài khác vẫn có bằng chứng thật).
Prompt cấm dùng kiến thức bên ngoài nên đáp án mong đợi là NEI.

Chạy thử:  python scripts/memory_probe.py --m 10
Chạy đủ :  python scripts/memory_probe.py
Kết quả ghi vào reports/memory_probe.md và reports/memory_probe.jsonl.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from vifc_agent.compare import latest_runs
from vifc_agent.config import Settings
from vifc_agent.corpus import load_passages
from vifc_agent.labels import LABELS
from vifc_agent.llm import LLMError, make_llm, ping
from vifc_agent.metrics import estimate_cost
from vifc_agent.prompts import EvidenceItem
from vifc_agent.retriever import Retriever
from vifc_agent.verdict import judge_claim


def clean(text: object, limit: int = 260) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + " …"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="thư mục dự án")
    ap.add_argument("--n", type=int, default=500, help="cỡ mẫu của lượt chạy A")
    ap.add_argument("--m", type=int, default=100, help="số mệnh đề thử, chia đều SUPPORTED và REFUTED")
    ap.add_argument("--k", type=int, default=5, help="số đoạn đưa cho model")
    ap.add_argument("--modes", default="random,miss")
    ap.add_argument("--examples", type=int, default=6, help="số ca không trả NEI in ra cho mỗi chế độ")
    args = ap.parse_args()
    s = Settings.load(args.root)

    runs = [r for r in latest_runs(s.runs_dir, "test", s.model_name)
            if r[0]["config"] == "A" and r[1]["n"] == args.n and not r[0].get("tag")]
    if not runs:
        raise SystemExit(f"Chưa có lượt chạy A với n = {args.n}.")
    rng = np.random.default_rng(s.seed)
    chosen: list[dict] = []
    for lab in ("SUPPORTED", "REFUTED"):
        pool = [r for r in runs[-1][2] if r["correct"] and r["gold"] == lab]
        take = min(args.m // 2, len(pool))
        chosen += [pool[i] for i in sorted(rng.choice(len(pool), take, replace=False))] if take else []
    if not chosen:
        raise SystemExit("A không đoán đúng mệnh đề SUPPORTED/REFUTED nào, không có gì để thử.")

    passages = load_passages(s.corpus_dir)
    by_article = {a: g.to_dict("records") for a, g in passages.groupby("article_id")}
    articles = sorted(by_article)
    retriever = Retriever.from_settings(s, mode="bm25")
    jobs = []
    for mode in args.modes.split(","):
        for r in chosen:
            if mode == "random":
                art = r["article_id"]
                while art == r["article_id"]:
                    art = articles[int(rng.integers(len(articles)))]
                ev = [EvidenceItem(f"E{i}", p["text"], p.get("url", ""), art)
                      for i, p in enumerate(by_article[art][: args.k], 1)]
            elif mode == "miss":
                gold = {p["pid"] for p in by_article.get(r["article_id"], [])}
                ev = [h.to_evidence(f"E{i}") for i, h in
                      enumerate(retriever.search(r["claim"], k=args.k, exclude=gold), 1)]
            else:
                raise SystemExit(f"Chế độ không hợp lệ: {mode}")
            jobs.append((mode, r, ev))

    try:
        ping(s)
    except LLMError as e:
        raise SystemExit(f"Chưa gọi được LLM nên dừng, không ghi kết quả: {e}") from e
    llm = make_llm(s)
    print(f"Model {llm.model_name}: {len(chosen)} mệnh đề, {len(jobs)} lượt gọi (lượt đã có trong cache không tính phí)")
    with ThreadPoolExecutor(max_workers=s.max_workers) as ex:
        outs = list(ex.map(lambda j: judge_claim(llm, j[1]["claim"], j[2], mode="evidence"), jobs))

    lines: list[str] = []

    def say(line: str = "") -> None:
        print(line)
        lines.append(line)

    say("# Phép thử trí nhớ: bằng chứng của bài khác, đáp án mong đợi là NEI")
    recs = [{"mode": m, "uid": r["uid"], "gold": r["gold"], "claim": r["claim"], "pred": o.verdict.label,
             "confidence": o.verdict.confidence, "rationale": o.verdict.rationale, "evidence_ids": o.verdict.evidence_ids,
             "evidence": [e.to_dict() for e in ev], "error": o.error} for (m, r, ev), o in zip(jobs, outs)]
    for mode in args.modes.split(","):
        sub = [r for r in recs if r["mode"] == mode and not r["error"]]
        errors = sum(1 for r in recs if r["mode"] == mode and r["error"])
        say()
        say(f"## {mode}: {len(sub)} mệnh đề" + (f", bỏ {errors} lượt lỗi API" if errors else ""))
        if not sub:
            continue
        say()
        say("| Nhãn gốc | Đoán S | Đoán R | Đoán NEI |")
        say("|---|---|---|---|")
        cm = Counter((r["gold"], r["pred"]) for r in sub)
        for g in ("SUPPORTED", "REFUTED"):
            say(f"| {g} | " + " | ".join(str(cm[(g, p)]) for p in LABELS) + " |")
        nei = sum(r["pred"] == "NEI" for r in sub)
        leak = [r for r in sub if r["pred"] == r["gold"]]
        other = len(sub) - nei - len(leak)
        cited = sum(bool(r["evidence_ids"]) for r in leak)
        say()
        say(f"Trả NEI: {nei}/{len(sub)} ({nei / len(sub):.1%}). Vẫn ra đúng nhãn gốc: {len(leak)} "
            f"({len(leak) / len(sub):.1%}), trong đó {cited} ca có trích đoạn. Ra nhãn khác: {other}.")
        for r in [x for x in sub if x["pred"] != "NEI"][: args.examples]:
            say(f"- {r['uid']} gốc {r['gold']}, đoán {r['pred']}, trích {r['evidence_ids']} | {clean(r['claim'], 180)}")
            say(f"  Lý do: {clean(r['rationale'])}")
            texts = {e["id"]: e["text"] for e in r["evidence"]}
            for eid in r["evidence_ids"][:1]:
                say(f"  {eid}: {clean(texts.get(eid), 300)}")

    snap = llm.tracker.snapshot()
    cost = estimate_cost(snap["billed"], s.price_in_per_m, s.price_out_per_m)
    say()
    say(f"Lượt gọi {snap['calls']}, từ cache {snap['cached']}, lỗi {snap['errors']}; "
        f"chi phí lần chạy này: {'chưa khai báo giá' if cost is None else f'{cost} USD'}")
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "memory_probe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (s.reports_dir / "memory_probe.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    print(f"\nĐã ghi {s.reports_dir / 'memory_probe.md'}")


if __name__ == "__main__":
    main()
