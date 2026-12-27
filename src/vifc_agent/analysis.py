"""Phân tích lỗi một lượt chạy: kiểu lỗi, theo chủ đề, hiệu chỉnh độ tin cậy, lỗi do truy xuất hay suy luận,
theo lý do dừng của agent, kèm ví dụ minh hoạ cho phụ lục báo cáo."""

from __future__ import annotations

from collections import Counter, defaultdict

from vifc_agent.labels import LABELS
from vifc_agent.text import normalize_topic

BUCKETS = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]


def _acc(rs: list[dict]) -> float:
    return sum(r["correct"] for r in rs) / len(rs) if rs else 0.0


def _cut(text: str, n: int = 220) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def calibration(records: list[dict]) -> tuple[list[dict], float]:
    rows, ece = [], 0.0
    for lo, hi in BUCKETS:
        rs = [r for r in records if lo <= (r.get("confidence") or 0) < hi]
        if not rs:
            continue
        acc = _acc(rs)
        conf = sum(r["confidence"] for r in rs) / len(rs)
        ece += len(rs) / len(records) * abs(acc - conf)
        rows.append({"bucket": f"[{lo:.1f}, {min(hi, 1.0):.1f}]", "n": len(rs), "accuracy": acc, "confidence": conf})
    return rows, ece


def analyze_run(meta: dict, metrics: dict, records: list[dict], max_examples: int = 4) -> str:
    wrong = [r for r in records if not r["correct"]]
    lines = [f"# Phân tích lỗi · cấu hình {meta['config']} ({meta['description']})", "",
             f"Model `{meta['settings']['model']}` · {metrics['n']} mệnh đề · macro-F1 **{metrics['macro_f1']:.4f}** · "
             f"sai {len(wrong)} ({len(wrong) / max(len(records), 1):.1%})", ""]
    if meta["settings"]["backend"] == "mock":
        lines += ["> Backend mock: chỉ để kiểm tra chương trình.", ""]

    types = Counter((r["gold"], r["pred"]) for r in wrong)
    lines += ["## 1. Kiểu lỗi (nhãn đúng → dự đoán)", "", "| Kiểu lỗi | Số mệnh đề | Tỉ lệ trong các lỗi |", "|---|---|---|"]
    lines += [f"| {g} → {p} | {n} | {n / len(wrong):.1%} |" for (g, p), n in types.most_common()] or ["| (không có lỗi) | 0 | - |"]

    by_topic = defaultdict(list)
    for r in records:  # gộp biến thể (THỂ THAO = Thể thao), kể cả với kết quả chạy từ bản cũ
        by_topic[normalize_topic(r.get("topic") or "") or "(trống)"].append(r)
    lines += ["", "## 2. Theo chủ đề", "", "| Chủ đề | n | Accuracy | Lỗi phổ biến nhất |", "|---|---|---|---|"]
    for topic, rs in sorted(by_topic.items(), key=lambda kv: -len(kv[1])):
        common = Counter((r["gold"], r["pred"]) for r in rs if not r["correct"]).most_common(1)
        top = f"{common[0][0][0]} → {common[0][0][1]} ({common[0][1]})" if common else "-"
        lines.append(f"| {topic}{' *' if len(rs) < 10 else ''} | {len(rs)} | {_acc(rs):.3f} | {top} |")
    lines += ["", "\\* ít hơn 10 mệnh đề: số liệu dao động mạnh, không nên kết luận."]

    rows, ece = calibration(records)
    lines += ["", "## 3. Độ tin cậy có đáng tin không (hiệu chỉnh)", "",
              "| Khoảng độ tin cậy | n | Accuracy | Độ tin cậy TB |", "|---|---|---|---|"]
    lines += [f"| {r['bucket']} | {r['n']} | {r['accuracy']:.3f} | {r['confidence']:.3f} |" for r in rows]
    lines += ["", f"ECE (sai số hiệu chỉnh kỳ vọng) = **{ece:.3f}**; càng gần 0 thì độ tin cậy model tự báo càng khớp "
                  "với tỉ lệ đúng thực tế."]

    with_ret = [r for r in records if r.get("retrieval") and "final_evidence_hit" in r["retrieval"]]
    if with_ret:
        hit = [r for r in with_ret if r["retrieval"]["final_evidence_hit"]]
        miss = [r for r in with_ret if not r["retrieval"]["final_evidence_hit"]]
        ret_err = sum(1 for r in miss if not r["correct"])
        rea_err = sum(1 for r in hit if not r["correct"])
        lines += ["", "## 4. Lỗi do truy xuất hay do suy luận", "",
                  "| Bằng chứng cuối có bài gốc? | n | Accuracy | Số lỗi |", "|---|---|---|---|",
                  f"| Có | {len(hit)} | {_acc(hit):.3f} | {rea_err} (lỗi suy luận) |",
                  f"| Không | {len(miss)} | {_acc(miss):.3f} | {ret_err} (lỗi truy xuất) |", "",
                  f"Trong {ret_err + rea_err} lỗi: {ret_err} lỗi xảy ra khi bài gốc không được đưa vào bằng chứng, "
                  f"{rea_err} lỗi xảy ra dù bằng chứng đã có bài gốc. Với mệnh đề NEI, không lấy được bài gốc vẫn có "
                  "thể dẫn tới nhãn đúng."]
        nei_miss = [r for r in miss if r["gold"] == "NEI"]
        if nei_miss:
            lines.append(f"(Có {len(nei_miss)} mệnh đề NEI không có bài gốc trong bằng chứng; accuracy nhóm này "
                         f"{_acc(nei_miss):.3f}.)")

    agents = [r for r in records if r.get("agent")]
    if agents:
        by_stop, by_rounds = defaultdict(list), defaultdict(list)
        for r in agents:
            by_stop[r["agent"]["stop_reason"]].append(r)
            by_rounds[r["agent"]["rounds"]].append(r)
        lines += ["", "## 5. Agent: theo lý do dừng và số vòng", "", "| Lý do dừng | n | Accuracy |", "|---|---|---|"]
        lines += [f"| {k} | {len(v)} | {_acc(v):.3f} |" for k, v in sorted(by_stop.items(), key=lambda kv: -len(kv[1]))]
        lines += ["", "| Số vòng | n | Accuracy | Token TB |", "|---|---|---|---|"]
        for k, v in sorted(by_rounds.items()):
            tok = sum(sum((r.get("usage") or {}).values()) for r in v) / len(v)
            lines.append(f"| {k} | {len(v)} | {_acc(v):.3f} | {tok:,.0f} |")
        lines += ["", "Lưu ý: mệnh đề khó thường cần nhiều vòng hơn, nên accuracy thấp ở nhóm nhiều vòng không có nghĩa "
                      "là vòng lặp gây hại; muốn kết luận cần so sánh cặp C và D trên cùng mệnh đề."]

    failures = [r for r in records if r.get("error")]
    if failures:
        lines += ["", f"## Lỗi gọi LLM ({len(failures)})", ""]
        lines += [f"- `{r['uid']}`: {_cut(r['error'], 160)}" for r in failures[:10]]

    lines += ["", "## Ví dụ minh hoạ", ""]
    for (g, p), _ in types.most_common(3):
        lines += [f"### {g} → {p}", ""]
        for r in [x for x in wrong if (x["gold"], x["pred"]) == (g, p)][:max_examples]:
            ev = r.get("evidence") or []
            used = set(r.get("evidence_ids") or [])
            shown = [e for e in ev if e["id"] in used] or ev[:1]
            rank = (r.get("retrieval") or {}).get("gold_article_rank")
            lines += [f"- **{r['uid']}** ({r.get('topic', '')}): {_cut(r['claim'], 200)}",
                      f"  - Lý do của model: {_cut(r['rationale'], 220)}",
                      f"  - Bằng chứng chuẩn: {_cut(r.get('gold_evidence', ''), 220) or '(trống)'}"]
            if shown:
                lines.append(f"  - Bằng chứng model thấy ({shown[0]['id']}): {_cut(shown[0]['text'], 220)}")
            if r.get("retrieval"):
                lines.append(f"  - Hạng của bài gốc trong kết quả truy xuất: {rank if rank else 'không có trong top-10'}")
            if r.get("agent"):
                lines.append(f"  - Agent: {r['agent']['rounds']} vòng, dừng vì {r['agent']['stop_reason']}; "
                             f"truy vấn: {' | '.join(_cut(q, 80) for q in r['agent']['queries'])}")
        lines.append("")
    if not wrong:
        lines.append("Không có lỗi.")
    return "\n".join(lines) + "\n"


__all__ = ["LABELS", "analyze_run", "calibration"]
