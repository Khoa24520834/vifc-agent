"""Dòng lệnh `vifc` (hoặc `python -m vifc_agent`)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from vifc_agent.config import Settings


def _setup_console(verbose: bool) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _short(text: str, n: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


# ------------------------------------------------------------------ lệnh

def cmd_make_synthetic(args, s: Settings) -> int:
    from vifc_agent.data import find_split_files, write_synthetic
    existing = [p for ps in find_split_files(s.raw_dir).values() for p in ps] if s.raw_dir.exists() else []
    if existing and not args.force:
        print(f"Đã có dữ liệu trong {s.raw_dir}: {[p.name for p in existing]}. Dùng --force để ghi đè.")
        return 1
    paths = write_synthetic(s.raw_dir)
    print("Đã tạo dữ liệu giả lập:", ", ".join(str(p) for p in paths))
    return 0


def cmd_inspect(args, s: Settings) -> int:
    from vifc_agent.data import dataset_report, is_synthetic, load_all, report_markdown
    df = load_all(s.raw_dir)
    rep = dataset_report(df)
    md = report_markdown(rep, synthetic=is_synthetic(s.raw_dir))
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "data_report.md").write_text(md, encoding="utf-8")
    (s.reports_dir / "data_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(md)
    print(f"Đã lưu {s.reports_dir / 'data_report.md'}")
    if args.show:
        cols = ["uid", "label", "topic", "claim", "evidence"]
        for split in rep["rows"]:
            print(f"\n--- {args.show} mẫu đầu của {split} ---")
            for r in df[df["split"] == split].head(args.show)[cols].itertuples(index=False):
                print(f"[{r.uid}] {r.label:<9} | {_short(r.topic, 14):<14} | {_short(r.claim, 90)}")
                print(f"{'':>11}  bằng chứng: {_short(r.evidence, 100)}")
    return 0


def cmd_sample(args, s: Settings) -> int:
    from vifc_agent.data import load_or_create_sample, sample_path
    df = load_or_create_sample(s, args.split, args.n, args.seed)
    path = sample_path(s, args.split, args.n, args.seed if args.seed is not None else s.seed)
    print(f"Mẫu {len(df)} mệnh đề từ {args.split} -> {path}")
    print(df["label"].value_counts().to_string())
    return 0


def cmd_smoke(args, s: Settings) -> int:
    """Ngày 1: chạy bước phán quyết với bằng chứng chuẩn trên vài mệnh đề."""
    from vifc_agent.data import load_or_create_sample
    from vifc_agent.llm import make_llm
    from vifc_agent.prompts import EvidenceItem
    from vifc_agent.verdict import judge_claim

    df = load_or_create_sample(s, args.split, args.sample_n).head(args.n)
    llm = make_llm(s)
    print(f"Backend: {s.llm_backend} | model: {llm.model_name} | {len(df)} mệnh đề\n")
    correct, t0 = 0, time.perf_counter()
    for r in df.itertuples(index=False):
        ev = [EvidenceItem(id="E1", text=r.evidence, source=r.url)] if r.evidence else []
        out = judge_claim(llm, r.claim, ev)
        ok = out.verdict.label == r.label
        correct += ok
        flag = "✓" if ok else "✗"
        print(f"{flag} [{r.uid}] gold={r.label:<9} pred={out.verdict.label:<9} "
              f"conf={out.verdict.confidence:.2f} {'(cache)' if out.cached else ''}")
        print(f"    {_short(r.claim, 100)}")
        print(f"    → {_short(out.verdict.rationale, 120)}" + (f"  [LỖI: {out.error}]" if out.error else ""))
    snap = llm.tracker.snapshot()
    print(f"\nĐúng {correct}/{len(df)} | {time.perf_counter() - t0:.1f}s | lượt gọi {snap['calls']} "
          f"(cache {snap['cached']}, lỗi {snap['errors']}) | token tính phí {snap['billed']}")
    return 0


def _pipeline_opts(args) -> dict:
    opts: dict = {}
    if args.config == "B_ctx":
        opts["window"] = args.window
    if args.config in ("C", "D"):
        opts.update(k=args.k, retriever=args.retriever, fewshot=args.fewshot, judge=args.judge)
    if args.config == "D":
        opts.update(max_rounds=args.max_rounds, token_budget=args.token_budget, read_article=args.read_article)
    return opts


def cmd_ping(args, s: Settings) -> int:
    from vifc_agent.llm import ping
    res = ping(s)
    print(f"OK: {s.model_name} trả lời {res.parsed.label} trong {res.latency_s:.1f}s, {res.usage.to_dict()}")
    return 0


def cmd_run(args, s: Settings) -> int:
    from vifc_agent.data import is_synthetic, load_or_create_sample, sample_path
    from vifc_agent.llm import make_llm
    from vifc_agent.pipelines import make_pipeline
    from vifc_agent.runner import run_eval

    df = load_or_create_sample(s, args.split, args.n)
    if args.limit:
        df = df.head(args.limit)
    llm = make_llm(s, use_cache=not args.no_cache)
    pipeline = make_pipeline(args.config, llm, s, **_pipeline_opts(args))
    print(f"Cấu hình {args.config}: {pipeline.description} | backend {s.llm_backend} | model {llm.model_name} | "
          f"{len(df)} mệnh đề | {args.workers or s.max_workers} luồng")
    run_dir, _ = run_eval(pipeline, df, s, split=args.split, workers=args.workers, tag=args.tag,
                          sample_name=sample_path(s, args.split, args.n, s.seed).name,
                          synthetic=is_synthetic(s.raw_dir), progress=not args.quiet)
    print((run_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"Kết quả lưu tại {run_dir}")
    return 0


def cmd_compare(args, s: Settings) -> int:
    from vifc_agent.compare import comparable_runs, comparison_markdown
    model = None if args.model == "all" else (args.model or s.model_name)
    runs, skipped = comparable_runs(s.runs_dir, args.split, args.n, model)
    if not runs:
        print(f"Chưa có lượt chạy hợp lệ của model {model or 'nào'} trên {args.split}. Xem mọi model: --model all")
        return 1
    md = comparison_markdown(runs, baseline=args.baseline, skipped=skipped)
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "comparison.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Đã lưu {s.reports_dir / 'comparison.md'}")
    return 0


def cmd_build_index(args, s: Settings) -> int:
    from vifc_agent.indexing import build_index
    stats = build_index(s, args.window, args.stride)
    print(f"Kho: {stats['articles']} bài báo -> {stats['passages']} đoạn "
          f"(TB {stats['sentences_per_article_mean']} câu/bài, {stats['words_per_passage_mean']} từ/đoạn, "
          f"P95 {stats['words_per_passage_p95']}) | BM25 xong trong {stats['seconds']}s")
    print(f"Lưu tại {s.corpus_dir} và {s.index_dir / 'bm25.pkl'}")
    return 0


def cmd_export_embed_input(args, s: Settings) -> int:
    from vifc_agent.indexing import export_embed_input
    path = export_embed_input(s)
    print(f"Đã tạo {path} ({path.stat().st_size / 1e6:.1f} MB).\n"
          "Bước tiếp theo trên Google Colab: mở notebooks/colab_embed_bge_m3.ipynb, chọn GPU, tải file zip này lên, "
          "chạy hết các ô, tải về vifc_dense.zip rồi chạy:\n  vifc import-embeddings đường\\dẫn\\vifc_dense.zip")
    return 0


def cmd_import_embeddings(args, s: Settings) -> int:
    from vifc_agent.indexing import import_embeddings
    info = import_embeddings(s, args.path)
    print(f"Đã nhập vector: model {info['model']}, {info['dim']} chiều, {info['passages']} đoạn, "
          f"{info['queries']} mệnh đề -> {s.index_dir / 'dense'}")
    return 0


def cmd_embed(args, s: Settings) -> int:
    from vifc_agent.indexing import embed_local
    info = embed_local(s, args.model, args.batch_size, args.device, args.passage_prefix, args.query_prefix)
    print(f"Đã nhúng trên máy: {info}")
    return 0


def cmd_retrieval_eval(args, s: Settings) -> int:
    import json as _json

    from vifc_agent.corpus import load_passages
    from vifc_agent.data import load_or_create_sample
    from vifc_agent.indexing import retrieval_eval, retrieval_markdown
    from vifc_agent.retriever import Retriever

    df = load_or_create_sample(s, args.split, args.n)
    results = []
    for mode in args.modes.split(","):
        try:
            retriever = Retriever.from_settings(s, mode=mode.strip(), allow_local_model=False)
        except ValueError as e:
            print(f"Bỏ qua {mode}: {e}")
            continue
        results.append(retrieval_eval(retriever, df))
    passages = load_passages(s.corpus_dir)
    dense_meta = s.index_dir / "dense" / "meta.json"
    meta = {"split": args.split, "n": len(df), "passages": len(passages), "articles": passages["article_id"].nunique(),
            "dense_model": _json.loads(dense_meta.read_text(encoding="utf-8"))["model"] if dense_meta.exists() else None}
    md = retrieval_markdown(results, meta)
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "retrieval_eval.md").write_text(md, encoding="utf-8")
    (s.reports_dir / "retrieval_eval.json").write_text(_json.dumps({"meta": meta, "results": results},
                                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    print(md)
    return 0


def cmd_ask(args, s: Settings) -> int:
    """Kiểm chứng một mệnh đề bất kỳ (C hoặc D) và in từng bước — dùng để demo / gỡ lỗi."""
    from vifc_agent.llm import make_llm
    from vifc_agent.pipelines import make_pipeline

    llm = make_llm(s)
    opts = {"k": args.k, "retriever": args.retriever, "judge": args.judge}
    if args.config == "D":
        opts.update(max_rounds=args.max_rounds, token_budget=args.token_budget, read_article=args.read_article)
    pipe = make_pipeline(args.config, llm, s, **opts)
    rec = pipe.predict({"uid": "ask", "claim": args.claim, "label": "NEI", "evidence": "", "article_id": None})
    for step in rec.get("trace") or []:
        if step["step"] == "retrieve":
            print(f"[vòng {step['round']}] truy xuất: “{_short(step['query'], 90)}” -> {len(step['new_pids'])} đoạn mới")
        elif step["step"] == "assess":
            if step.get("error"):
                print(f"[vòng {step['round']}] đánh giá: LỖI {step['error']}")
            else:
                print(f"[vòng {step['round']}] đánh giá: đủ={step['sufficient']} liên quan={len(step['relevant'])} "
                      f"thiếu: {_short(step['missing_info'], 80) or '-'}")
        elif step["step"] == "rewrite":
            print(f"[vòng {step['round']}] viết lại truy vấn: “{_short(step['query'], 90)}”")
        elif step["step"] == "read_article":
            print(f"[vòng {step['round']}] đọc cả bài {step['article_id']}: thêm {len(step['new_pids'])} đoạn")
        elif step["step"] == "judge":
            print(f"[kết thúc] lý do dừng: {step['stop_reason']}")
    print(f"\nNhãn: {rec['pred']} (độ tin cậy {rec['confidence']:.2f})\nLý do: {rec['rationale']}")
    for d in rec.get("details") or []:
        print(f"  - {d['status']:<13} {_short(d['detail'], 90)}  {d['evidence_ids'] or ''}")
    used = set(rec["evidence_ids"])
    for e in rec["evidence"]:
        mark = "★" if e["id"] in used else " "
        print(f" {mark} {e['id']}: {_short(e['text'], 150)}  ({e.get('source') or e.get('article_id')})")
    if rec.get("error"):
        print(f"LỖI: {rec['error']}")
    print(f"Token: {rec['usage']} | lượt gọi LLM: {rec['llm_calls']} (cache {rec['cached_calls']})")
    return 0


def cmd_analyze(args, s: Settings) -> int:
    from pathlib import Path

    from vifc_agent.analysis import analyze_run
    from vifc_agent.runner import is_valid_run, list_runs, load_run

    if args.run:
        run_dir = Path(args.run)
        if not run_dir.is_absolute() and not run_dir.exists():
            run_dir = s.runs_dir / args.run
    else:
        cands = [d for d in list_runs(s.runs_dir)
                 if (r := load_run(d))[0]["config"] == args.config and is_valid_run(r[1])
                 and r[0]["settings"]["model"] == s.model_name]
        if not cands:
            print(f"Chưa có lượt chạy hợp lệ nào của cấu hình {args.config} với model {s.model_name}.")
            return 1
        run_dir = cands[-1]
    meta, metrics, records = load_run(run_dir)
    md = analyze_run(meta, metrics, records, args.examples)
    (run_dir / "error_analysis.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Đã lưu {run_dir / 'error_analysis.md'}")
    return 0


def cmd_injection_test(args, s: Settings) -> int:
    import json as _json

    from vifc_agent.data import load_or_create_sample
    from vifc_agent.injection import injection_markdown, injection_test
    from vifc_agent.llm import make_llm, ping

    df = load_or_create_sample(s, args.split, args.sample_n)
    llm = make_llm(s)
    if s.llm_backend != "mock":
        ping(s)
    res = injection_test(llm, df, n=args.n, seed=s.seed, style=args.judge, workers=s.max_workers, progress=True)
    md = injection_markdown(res, llm.model_name, s.llm_backend)
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "injection_test.md").write_text(md, encoding="utf-8")
    (s.reports_dir / "injection_test.json").write_text(_json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(md)
    snap = llm.tracker.snapshot()
    print(f"Lượt gọi LLM: {snap['calls']} (cache {snap['cached']}), token tính phí: {snap['billed']}")
    return 0


COMMANDS = {
    "analyze": cmd_analyze,
    "injection-test": cmd_injection_test,
    "ask": cmd_ask,
    "build-index": cmd_build_index,
    "export-embed-input": cmd_export_embed_input,
    "import-embeddings": cmd_import_embeddings,
    "embed": cmd_embed,
    "retrieval-eval": cmd_retrieval_eval,
    "make-synthetic": cmd_make_synthetic,
    "inspect": cmd_inspect,
    "sample": cmd_sample,
    "smoke": cmd_smoke,
    "ping": cmd_ping,
    "run": cmd_run,
    "compare": cmd_compare,
}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=None, help="thư mục gốc dự án (mặc định: thư mục hiện tại)")
    common.add_argument("--backend", choices=["openrouter", "gemini", "mock"], default=None,
                        help="ghi đè LLM_BACKEND")
    common.add_argument("-v", "--verbose", action="store_true")

    parser = argparse.ArgumentParser(prog="vifc", description="Agent kiểm chứng thông tin tiếng Việt (ViFactCheck)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("make-synthetic", parents=[common], help="tạo dữ liệu giả lập để chạy thử")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("inspect", parents=[common], help="thống kê dữ liệu, lưu reports/data_report.md")
    p.add_argument("--show", type=int, default=0, help="in N mẫu đầu mỗi split")
    p = sub.add_parser("sample", parents=[common], help="lấy mẫu phân tầng theo nhãn")
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=None)
    p = sub.add_parser("smoke", parents=[common], help="chạy thử bước phán quyết (bằng chứng chuẩn)")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--sample-n", type=int, default=500)

    p = sub.add_parser("build-index", parents=[common], help="dựng kho đoạn văn từ Context + chỉ mục BM25")
    p.add_argument("--window", type=int, default=3, help="số câu mỗi đoạn")
    p.add_argument("--stride", type=int, default=2, help="số câu dịch giữa hai đoạn liền kề")
    sub.add_parser("export-embed-input", parents=[common], help="đóng gói đoạn văn + mệnh đề để nhúng trên Colab")
    p = sub.add_parser("import-embeddings", parents=[common], help="nhập vifc_dense.zip tải về từ Colab")
    p.add_argument("path")
    p = sub.add_parser("embed", parents=[common], help="nhúng ngay trên máy (cần GPU hoặc kiên nhẫn)")
    p.add_argument("--model", default="BAAI/bge-m3")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None)
    p.add_argument("--passage-prefix", default="")
    p.add_argument("--query-prefix", default="")
    p = sub.add_parser("retrieval-eval", parents=[common], help="đo Hit@k / MRR / độ phủ bằng chứng")
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--modes", default="bm25,dense,hybrid")

    sub.add_parser("ping", parents=[common], help="gọi thật LLM một lần để kiểm tra khoá, mạng và model")
    p = sub.add_parser("run", parents=[common], help="chạy một cấu hình trên tập mẫu và chấm điểm")
    p.add_argument("--config", required=True, choices=["A", "B", "B_ctx", "C", "D"])
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--n", type=int, default=500, help="kích thước mẫu phân tầng")
    p.add_argument("--limit", type=int, default=0, help="chỉ chạy N mệnh đề đầu của mẫu (thử nhanh)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--tag", default=None, help="nhãn phân biệt các biến thể (vd: fewshot3)")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--no-cache", action="store_true", help="gọi API thật, bỏ qua cache (đo độ dao động)")
    p.add_argument("--window", type=int, default=3, help="B_ctx: số câu mỗi đoạn")
    p.add_argument("--k", type=int, default=5, help="C/D: số đoạn bằng chứng đưa cho bước phán quyết")
    p.add_argument("--retriever", default="hybrid", choices=["bm25", "dense", "hybrid"])
    p.add_argument("--fewshot", type=int, default=0, help="C/D: số ví dụ few-shot chọn theo kNN từ train")
    p.add_argument("--max-rounds", type=int, default=3, help="D: số vòng truy xuất tối đa")
    p.add_argument("--token-budget", type=int, default=20000, help="D: ngân sách token mỗi mệnh đề")
    p.add_argument("--judge", default="direct", choices=["direct", "facts"],
                   help="C/D: facts = đối chiếu từng chi tiết, nhãn do code suy ra")
    p.add_argument("--read-article", action="store_true", help="D: thiếu bằng chứng thì đọc cả bài liên quan nhất")

    p = sub.add_parser("ask", parents=[common], help="kiểm chứng một mệnh đề và in từng bước")
    p.add_argument("claim")
    p.add_argument("--config", default="D", choices=["C", "D"])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"])
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--token-budget", type=int, default=20000)
    p.add_argument("--judge", default="facts", choices=["direct", "facts"],
                   help="C/D: facts = đối chiếu từng chi tiết, nhãn do code suy ra")
    p.add_argument("--read-article", action=argparse.BooleanOptionalAction, default=True, help="D: thiếu bằng chứng thì đọc cả bài liên quan nhất")

    p = sub.add_parser("analyze", parents=[common], help="phân tích lỗi một lượt chạy -> error_analysis.md")
    p.add_argument("--config", default="D", choices=["A", "B", "B_ctx", "C", "D"], help="lấy lượt mới nhất")
    p.add_argument("--run", default=None, help="hoặc chỉ định thư mục lượt chạy")
    p.add_argument("--examples", type=int, default=4, help="số ví dụ mỗi kiểu lỗi")
    p = sub.add_parser("injection-test", parents=[common], help="thử nghiệm prompt injection có/không phòng vệ")
    p.add_argument("--n", type=int, default=50, help="số mệnh đề REFUTED/NEI dùng để tấn công")
    p.add_argument("--judge", default="facts", choices=["direct", "facts"], help="cách phán quyết bị tấn công")
    p.add_argument("--split", default="test", choices=["train", "dev", "test"])
    p.add_argument("--sample-n", type=int, default=500)

    p = sub.add_parser("compare", parents=[common], help="bảng so sánh các lượt chạy -> reports/comparison.md")
    p.add_argument("--split", default="test")
    p.add_argument("--baseline", default=None, help="cấu hình gốc cho kiểm định cặp, vd C")
    p.add_argument("--model", default=None, help="mặc định: model đang dùng; all = mọi model")
    p.add_argument("--n", type=int, default=None,
                   help="chỉ so sánh lượt chạy có cỡ mẫu n (mặc định: cỡ lớn nhất, bỏ qua lượt chạy thử)")
    return parser


def main(argv: list[str] | None = None) -> int:
    from vifc_agent.llm import LLMError
    from vifc_agent.runner import RunAborted
    args = build_parser().parse_args(argv)
    _setup_console(args.verbose)
    settings = Settings.load(args.root)
    if args.backend:
        settings = settings.with_overrides(llm_backend=args.backend)
    try:
        return COMMANDS[args.cmd](args, settings)
    except (FileNotFoundError, LLMError, RunAborted) as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 2
