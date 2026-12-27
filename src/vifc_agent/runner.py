"""Chạy một cấu hình trên tập mẫu (song song), lưu dự đoán, tính độ đo, viết tóm tắt."""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from vifc_agent import prompts
from vifc_agent.labels import LABELS, VI_NAMES
from vifc_agent.metrics import bootstrap_ci, classification_metrics, estimate_cost, latency_stats
from vifc_agent.pipelines import Pipeline

log = logging.getLogger(__name__)
HIT_KS = (1, 3, 5, 10)
MAX_CONSECUTIVE_ERRORS = 10   # lỗi liên tiếp nhiều như vậy là lỗi hệ thống (mạng, khoá, vùng), không phải do mệnh đề
MAX_ERROR_SHARE = 0.05        # lượt chạy có tỉ lệ lỗi cao hơn mức này không đem đi so sánh


class RunAborted(RuntimeError):
    """Lượt chạy bị dừng vì lỗi gọi LLM hàng loạt; không lưu kết quả."""


def is_valid_run(metrics: dict) -> bool:
    return metrics.get("errors", 0) <= MAX_ERROR_SHARE * max(metrics.get("n", 0), 1)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


def safe_settings(settings) -> dict:
    """Cấu hình để lưu kèm kết quả — tuyệt đối không có khoá API."""
    out = {"backend": settings.llm_backend, "model": settings.model_name,
           "temperature": settings.temperature, "seed": settings.seed}
    if settings.llm_backend == "openrouter":
        out.update(reasoning_effort=settings.reasoning_effort, provider_order=list(settings.provider_order),
                   provider_fallbacks=settings.provider_fallbacks, max_output_tokens=settings.max_output_tokens)
    elif settings.llm_backend == "gemini":
        out.update(thinking_level=settings.thinking_level, thinking_budget=settings.thinking_budget)
    return out


def _sum_usage(records: list[dict], field: str) -> dict:
    total = Counter()
    for r in records:
        total.update(r.get(field) or {})
    return {k: int(total.get(k, 0)) for k in ("prompt_tokens", "output_tokens", "thinking_tokens")}


def retrieval_summary(records: list[dict]) -> dict | None:
    rs = [r for r in records if r.get("retrieval")]
    if not rs:
        return None

    def block(sub: list[dict]) -> dict:
        if not sub:
            return {}
        ranks = [r["retrieval"].get("gold_article_rank") for r in sub]
        out = {f"article_hit@{k}": round(sum(1 for x in ranks if x is not None and x <= k) / len(sub), 4)
               for k in HIT_KS}
        covs = [r["retrieval"].get("evidence_coverage") for r in sub if r["retrieval"].get("evidence_coverage") is not None]
        out["evidence_coverage_mean"] = round(sum(covs) / len(covs), 4) if covs else None
        finals = [r["retrieval"]["final_evidence_hit"] for r in sub if "final_evidence_hit" in r["retrieval"]]
        out["final_evidence_hit"] = round(sum(finals) / len(finals), 4) if finals else None
        out["n"] = len(sub)
        return out

    return {"all": block(rs), "supported_refuted": block([r for r in rs if r["gold"] != "NEI"]),
            "nei": block([r for r in rs if r["gold"] == "NEI"])}


def agent_summary(records: list[dict]) -> dict | None:
    rs = [r["agent"] for r in records if r.get("agent")]
    if not rs:
        return None
    rounds = [a["rounds"] for a in rs]
    return {"mean_rounds": round(sum(rounds) / len(rounds), 3), "max_rounds": max(rounds),
            "rounds_hist": dict(sorted(Counter(rounds).items())),
            "stop_reasons": dict(Counter(a["stop_reason"] for a in rs).most_common())}


def summarize(records: list[dict], settings) -> dict:
    y_true = [r["gold"] for r in records]
    y_pred = [r["pred"] for r in records]
    m = classification_metrics(y_true, y_pred)
    m["macro_f1_ci95"] = list(bootstrap_ci(y_true, y_pred, seed=settings.seed))
    usage, billed = _sum_usage(records, "usage"), _sum_usage(records, "billed")
    calls = sum(r.get("llm_calls", 0) for r in records)
    cached = sum(r.get("cached_calls", 0) for r in records)
    n = max(len(records), 1)
    m.update({
        "errors": sum(1 for r in records if r.get("error")),
        "hallucinated_ids": sum(len(r.get("dropped_ids") or []) for r in records),
        "llm_calls": calls, "cached_calls": cached,
        "usage_total": usage, "usage_billed": billed,
        "tokens_per_claim": round(sum(usage.values()) / n, 1),
        "cost_usd_billed": estimate_cost(billed, settings.price_in_per_m, settings.price_out_per_m),
        "cost_usd_if_uncached": estimate_cost(usage, settings.price_in_per_m, settings.price_out_per_m),
        "latency_s": latency_stats([r.get("latency_s") for r in records]),
        "retrieval": retrieval_summary(records),
        "agent": agent_summary(records),
    })
    return m


def summary_markdown(meta: dict, m: dict) -> str:
    lo, hi = m["macro_f1_ci95"]
    lines = [f"# Cấu hình {meta['config']}: {meta['description']}", "",
             f"- Model: `{meta['settings']['model']}` (backend {meta['settings']['backend']})",
             f"- Tập: {meta['split']}, {m['n']} mệnh đề (mẫu `{meta['sample']}`)",
             f"- Tuỳ chọn: `{json.dumps(meta['options'], ensure_ascii=False)}`",
             f"- Prompt: {meta['prompt_versions']}", ""]
    if meta["settings"]["backend"] == "mock":
        lines += ["> Chạy bằng backend **mock**: chỉ kiểm tra chương trình, không phải kết quả thí nghiệm.", ""]
    if meta.get("synthetic"):
        lines += ["> Dữ liệu **giả lập**.", ""]
    lines += ["## Kết quả", "", "| Accuracy | Macro-F1 | KTC 95% (bootstrap) | Weighted-F1 |", "|---|---|---|---|",
              f"| {m['accuracy']:.4f} | **{m['macro_f1']:.4f}** | [{lo:.4f}, {hi:.4f}] | {m['weighted_f1']:.4f} |", "",
              "| Nhãn | Precision | Recall | F1 | Số mẫu |", "|---|---|---|---|---|"]
    for lab in LABELS:
        p = m["per_label"][lab]
        lines.append(f"| {lab} ({VI_NAMES[lab]}) | {p['precision']:.3f} | {p['recall']:.3f} | {p['f1']:.3f} | {p['support']} |")
    cm = m["confusion"]["matrix"]
    lines += ["", "Ma trận nhầm lẫn (hàng = nhãn đúng, cột = dự đoán):", "",
              "| | " + " | ".join(LABELS) + " |", "|---" * 4 + "|"]
    lines += [f"| **{lab}** | " + " | ".join(str(x) for x in cm[i]) + " |" for i, lab in enumerate(LABELS)]
    if m.get("retrieval"):
        r = m["retrieval"]["all"]
        lines += ["", "## Truy xuất", "",
                  "| Tập con | n | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Độ phủ bằng chứng | Bằng chứng cuối có bài gốc |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, key in (("Tất cả", "all"), ("SUPPORTED + REFUTED", "supported_refuted"), ("NEI", "nei")):
            b = m["retrieval"].get(key) or {}
            if b:
                cov, fin = b.get("evidence_coverage_mean"), b.get("final_evidence_hit")
                lines.append(f"| {name} | {b['n']} | " + " | ".join(f"{b[f'article_hit@{k}']:.3f}" for k in HIT_KS)
                             + f" | {cov if cov is not None else '-'} | {fin if fin is not None else '-'} |")
        lines += ["", f"Hit@k = tỉ lệ mệnh đề có bài báo gốc nằm trong top-k đoạn được truy xuất "
                      f"(đã tính trên {r['n']} mệnh đề). Cột cuối: bài gốc có nằm trong các đoạn đưa cho bước phán quyết."]
    if m.get("agent"):
        a = m["agent"]
        lines += ["", "## Vòng lặp agent", "", f"- Số vòng trung bình: {a['mean_rounds']} (tối đa {a['max_rounds']})",
                  f"- Phân bố số vòng: {a['rounds_hist']}", f"- Lý do dừng: {a['stop_reasons']}"]
    ub, ut = m["usage_billed"], m["usage_total"]
    lat = m["latency_s"]
    lines += ["", "## Chi phí và độ trễ", "",
              f"- Lượt gọi LLM: {m['llm_calls']} (đọc từ cache: {m['cached_calls']}); lỗi: {m['errors']}; "
              f"ID bằng chứng bịa đã loại: {m['hallucinated_ids']}",
              f"- Token tổng (prompt/output/thinking): {ut['prompt_tokens']:,} / {ut['output_tokens']:,} / "
              f"{ut['thinking_tokens']:,}; trung bình {m['tokens_per_claim']:,} token/mệnh đề",
              f"- Token tính phí lần chạy này: {ub['prompt_tokens']:,} / {ub['output_tokens']:,} / {ub['thinking_tokens']:,}",
              f"- Chi phí ước tính: {m['cost_usd_billed'] if m['cost_usd_billed'] is not None else 'chưa khai báo giá trong .env'}"
              + (f" USD (nếu không có cache: {m['cost_usd_if_uncached']} USD)" if m['cost_usd_billed'] is not None else ""),
              f"- Độ trễ mỗi mệnh đề (giây): TB {lat['mean']}, P50 {lat['p50']}, P95 {lat['p95']}"]
    return "\n".join(lines) + "\n"


def run_eval(pipeline: Pipeline, df: pd.DataFrame, settings, *, split: str, sample_name: str,
             workers: int | None = None, tag: str | None = None, synthetic: bool = False,
             progress: bool = True) -> tuple[Path, dict]:
    workers = max(1, workers or settings.max_workers)
    rows = df.to_dict("records")
    records: list[dict | None] = [None] * len(rows)

    def work(i: int) -> tuple[int, dict]:
        row = rows[i]
        t0 = time.perf_counter()
        try:
            out = pipeline.predict(row)
        except Exception as e:  # một mệnh đề lỗi không được làm hỏng cả lượt chạy
            log.exception("Lỗi khi xử lý %s", row["uid"])
            out = {"pred": "NEI", "confidence": 0.0, "rationale": "", "evidence": [], "evidence_ids": [],
                   "usage": {}, "billed": {}, "latency_s": None, "llm_calls": 0, "cached_calls": 0,
                   "error": f"{type(e).__name__}: {e}"}
        rec = {"uid": row["uid"], "claim": row["claim"], "gold": row["label"], "topic": row.get("topic", ""),
               "article_id": row.get("article_id"), "gold_evidence": row.get("evidence", ""), **out}
        rec["correct"] = rec["pred"] == rec["gold"]
        rec["wall_s"] = round(time.perf_counter() - t0, 3)
        return i, rec

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(work, i) for i in range(len(rows))]
        streak = 0
        for fut in tqdm(as_completed(futures), total=len(futures), disable=not progress,
                        desc=f"Cấu hình {pipeline.name}", unit="mệnh đề"):
            i, rec = fut.result()
            records[i] = rec
            streak = streak + 1 if rec.get("error") else 0
            if streak >= min(MAX_CONSECUTIVE_ERRORS, len(rows)):
                for f in futures:
                    f.cancel()
                raise RunAborted(f"{streak} mệnh đề liên tiếp gọi LLM thất bại nên đã dừng, không lưu kết quả. "
                                 f"Lỗi cuối: {rec['error']}")
    done = [r for r in records if r is not None]
    metrics = summarize(done, settings)
    metrics["wall_time_s"] = round(time.perf_counter() - t_start, 2)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{pipeline.name}_{split}_n{len(done)}_{_slug(settings.model_name)}_{stamp}" + (f"_{_slug(tag)}" if tag else "")
    run_dir = settings.runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"config": pipeline.name, "description": pipeline.description, "split": split, "sample": sample_name,
            "options": pipeline.options(), "settings": safe_settings(settings), "synthetic": synthetic,
            "prompt_versions": {"judge": prompts.JUDGE_VERSION, "assess": prompts.ASSESS_VERSION}
            | ({"facts": prompts.FACTS_VERSION} if pipeline.options().get("judge") == "facts" else {}),
            "created": stamp, "tag": tag}
    (run_dir / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in done:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "summary.md").write_text(summary_markdown(meta, metrics), encoding="utf-8")
    return run_dir, metrics


def load_run(run_dir: Path) -> tuple[dict, dict, list[dict]]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return meta, metrics, records


def list_runs(runs_dir: Path) -> list[Path]:
    if not Path(runs_dir).exists():
        return []
    return sorted((p for p in Path(runs_dir).iterdir() if (p / "metrics.json").exists()),
                  key=lambda p: json.loads((p / "config.json").read_text(encoding="utf-8"))["created"])
