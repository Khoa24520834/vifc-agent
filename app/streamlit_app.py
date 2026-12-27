"""Giao diện demo: `streamlit run app/streamlit_app.py` (chạy từ thư mục gốc dự án)."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # chạy được cả khi chưa `pip install -e .`

from vifc_agent.config import Settings  # noqa: E402
from vifc_agent.labels import LABELS, VI_NAMES  # noqa: E402

DETAIL_VI = {"SUPPORTED": "✅ có bằng chứng", "CONTRADICTED": "❌ bị mâu thuẫn", "NOT_MENTIONED": "❔ không được nhắc tới"}
COLORS = {"SUPPORTED": "#1a7f37", "REFUTED": "#cf222e", "NEI": "#6e7781"}
STOP_VI = {"sufficient": "đủ bằng chứng", "max_rounds": "hết số vòng", "article_read": "đã đọc cả bài", "token_budget": "hết ngân sách token",
           "repeated_query": "truy vấn lặp lại", "no_new_evidence": "không còn đoạn mới", "llm_error": "lỗi LLM",
           None: "-"}

st.set_page_config(page_title="Kiểm chứng thông tin tiếng Việt", page_icon="🔎", layout="wide")


def md_escape(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$])", r"\\\1", str(text))


def badge(label: str) -> str:
    return (f"<span style='background:{COLORS[label]};color:white;padding:4px 12px;border-radius:12px;"
            f"font-weight:600'>{label} · {VI_NAMES[label]}</span>")


@st.cache_resource
def get_settings() -> Settings:
    return Settings.load(os.getenv("VIFC_ROOT") or ROOT)


@st.cache_resource
def get_pipeline(config: str, retriever: str, k: int, max_rounds: int, fewshot: int, judge: str,
                 read_article: bool):
    from vifc_agent.llm import make_llm
    from vifc_agent.pipelines import make_pipeline
    s = get_settings()
    opts = {"k": k, "retriever": retriever, "fewshot": fewshot, "judge": judge}
    if config == "D":
        opts.update(max_rounds=max_rounds, read_article=read_article)
    return make_pipeline(config, make_llm(s), s, **opts)


@st.cache_data
def load_sample() -> pd.DataFrame:
    from vifc_agent.data import load_or_create_sample
    try:
        s = get_settings()
        full = s.samples_dir / f"test_n1447_seed{s.seed}.parquet"  # đã chấm cuối: mọi mệnh đề test đều có trong cache
        return load_or_create_sample(s, "test", 1447 if full.exists() else 500)
    except FileNotFoundError:
        return pd.DataFrame()


def status(s: Settings) -> dict:
    dense_meta = s.index_dir / "dense" / "meta.json"
    return {"Dữ liệu": s.raw_dir.exists() and any(s.raw_dir.glob("*.parquet")),
            "Kho đoạn + BM25": (s.index_dir / "bm25.pkl").exists(),
            "Vector dense": dense_meta.exists()}


s = get_settings()
st.title("🔎 Agent kiểm chứng thông tin tiếng Việt")
st.caption(f"ViFactCheck · backend `{s.llm_backend}` · model `{s.model_name}`")

with st.sidebar:
    st.header("Cấu hình")
    st.caption("Mặc định là agent D bản chấm cuối: BM25, top-5, đối chiếu từng chi tiết, đọc cả bài khi thiếu bằng chứng.")
    config = st.radio("Pipeline", ["D", "C"], format_func=lambda c: {"C": "C · RAG một lượt",
                                                                     "D": "D · Agent lặp (LangGraph)"}[c])
    retriever = st.selectbox("Truy xuất", ["bm25", "hybrid", "dense"])
    k = st.slider("Số đoạn bằng chứng (k)", 1, 10, 5)
    max_rounds = st.slider("Số vòng tối đa (D)", 1, 5, 3, disabled=config != "D")
    judge = st.selectbox("Cách phán quyết", ["facts", "direct"],
                         format_func={"facts": "Đối chiếu từng chi tiết", "direct": "Trực tiếp"}.get)
    read_article = st.checkbox("Đọc cả bài khi thiếu bằng chứng (D)", value=True, disabled=config != "D")
    fewshot = st.slider("Số ví dụ few-shot", 0, 5, 0)
    st.divider()
    for name, ok in status(s).items():
        st.write(("✅ " if ok else "⚠️ ") + name)
    if s.llm_backend == "mock":
        st.info("Đang dùng backend mock (luật đơn giản, chỉ để thử giao diện).")

tab_check, tab_results, tab_arch = st.tabs(["Kiểm chứng", "Kết quả thí nghiệm", "Kiến trúc"])

# ------------------------------------------------------------------ tab 1
with tab_check:
    sample = load_sample()
    row: dict = {"uid": "ui", "label": "NEI", "evidence": "", "article_id": None}
    choice = None
    if not sample.empty:
        options = ["(tự nhập)"] + [f"{r.uid} · {r.claim[:90]}" for r in sample.itertuples()]
        choice = st.selectbox("Chọn mệnh đề mẫu từ tập test", options, key="sample_choice")
    default = "" if not choice or choice == "(tự nhập)" else sample.iloc[options.index(choice) - 1]["claim"]
    claim = st.text_area("Mệnh đề cần kiểm chứng", value=default, height=90)
    if choice and choice != "(tự nhập)":
        row = sample.iloc[options.index(choice) - 1].to_dict()
    if st.button("Kiểm chứng", type="primary", disabled=not claim.strip(), key="check_btn"):
        try:
            pipe = get_pipeline(config, retriever, k, max_rounds, fewshot, judge, read_article)
        except (ValueError, FileNotFoundError, RuntimeError) as e:
            st.error(f"Chưa chạy được: {e}")
            st.stop()
        row = row | {"claim": claim.strip()}
        if row.get("claim") != default:  # người dùng sửa mệnh đề: bỏ thông tin của mẫu gốc
            row |= {"label": "NEI", "evidence": "", "article_id": None}
        with st.spinner("Đang truy xuất và suy luận..."):
            rec = pipe.predict(row)
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown(badge(rec["pred"]), unsafe_allow_html=True)
            st.markdown(f"**Lý do:** {md_escape(rec['rationale'])}")
        with c2:
            st.metric("Độ tin cậy", f"{rec['confidence']:.2f}")
            if row.get("article_id"):
                st.write(f"Nhãn đúng: **{row['label']}**", "✅" if row["label"] == rec["pred"] else "❌")
        if rec.get("error"):
            st.error(rec["error"])
        if rec.get("details"):
            st.subheader("Đối chiếu từng chi tiết")
            st.dataframe(pd.DataFrame([{"Chi tiết của mệnh đề": d["detail"], "Kết quả": DETAIL_VI[d["status"]],
                                        "Bằng chứng": ", ".join(d["evidence_ids"]) or "-"} for d in rec["details"]]),
                         hide_index=True)
        st.subheader("Bằng chứng")
        used = set(rec["evidence_ids"])
        for e in rec["evidence"]:
            gold = " · 📌 bài gốc" if row.get("article_id") and e.get("article_id") == row["article_id"] else ""
            with st.container(border=True):
                st.markdown(f"**{e['id']}**{' ★ được dùng' if e['id'] in used else ''}{gold}")
                st.markdown(md_escape(e["text"]))
                if e.get("source"):
                    st.caption(e["source"])
        if rec.get("trace"):
            with st.expander(f"Các bước của agent · {rec['agent']['rounds']} vòng · dừng vì: "
                             f"{STOP_VI.get(rec['agent']['stop_reason'], rec['agent']['stop_reason'])}", expanded=True):
                for step in rec["trace"]:
                    if step["step"] == "retrieve":
                        st.markdown(f"🔍 **Vòng {step['round']} · truy xuất**: {md_escape(step['query'])} "
                                    f"→ {len(step['new_pids'])} đoạn mới")
                    elif step["step"] == "assess":
                        if step.get("error"):
                            st.markdown(f"⚠️ **Đánh giá lỗi**: {md_escape(step['error'])}")
                        else:
                            st.markdown(f"🧐 **Đánh giá**: {'đã đủ' if step['sufficient'] else 'chưa đủ'} bằng chứng, "
                                        f"{len(step['relevant'])} đoạn liên quan"
                                        + (f"; thiếu: {md_escape(step['missing_info'])}" if step["missing_info"] else ""))
                    elif step["step"] == "read_article":
                        st.markdown(f"📖 **Vòng {step['round']} · đọc cả bài**: thêm {len(step['new_pids'])} đoạn")
                    elif step["step"] == "rewrite":
                        st.markdown(f"✏️ **Viết lại truy vấn**: {md_escape(step['query'])}")
                    elif step["step"] == "judge":
                        st.markdown(f"⚖️ **Phán quyết**: {step['label']}")
        u = rec["usage"]
        st.caption(f"Token: prompt {u.get('prompt_tokens', 0):,} · output {u.get('output_tokens', 0):,} · thinking "
                   f"{u.get('thinking_tokens', 0):,} · lượt gọi LLM {rec['llm_calls']} (cache {rec['cached_calls']})")

# ------------------------------------------------------------------ tab 2
with tab_results:
    from vifc_agent.compare import latest_runs
    runs = latest_runs(s.runs_dir, "test", s.model_name)
    final = s.reports_dir / "final_eval.md"
    if final.exists():
        with st.expander("Kết quả chấm cuối (reports/final_eval.md)", expanded=True):
            st.markdown(re.sub(r"^#+ ", "#### ", final.read_text(encoding="utf-8"), flags=re.M))
    if runs:
        sizes = sorted({m["n"] for _, m, _ in runs}, reverse=True)
        size = st.selectbox("Cỡ mẫu", sizes, key="run_size") if len(sizes) > 1 else sizes[0]
        runs = [r for r in runs if r[1]["n"] == size]
    if not runs:
        st.info("Chưa có kết quả của model đang dùng. Chạy `vifc run --config A` (B, B_ctx, C, D) rồi tải lại trang.")
    else:
        table = pd.DataFrame([{
            "Cấu hình": meta["config"] + (f" ({meta['tag']})" if meta.get("tag") else ""), "Model": meta["settings"]["model"],
            "n": m["n"], "Accuracy": m["accuracy"], "Macro-F1": m["macro_f1"],
            "KTC 95%": f"[{m['macro_f1_ci95'][0]:.3f}, {m['macro_f1_ci95'][1]:.3f}]",
            **{f"F1 {lab}": m["per_label"][lab]["f1"] for lab in LABELS},
            "Hit@5": (m.get("retrieval") or {}).get("all", {}).get("article_hit@5"),
            "Token/mệnh đề": m["tokens_per_claim"], "P50 (s)": m["latency_s"]["p50"], "Lỗi": m["errors"],
        } for meta, m, _ in runs])
        st.dataframe(table, hide_index=True)
        if any(meta["settings"]["backend"] == "mock" for meta, _, _ in runs):
            st.warning("Có lượt chạy bằng backend mock: chỉ để kiểm tra chương trình.")
        names = [f"{meta['config']} · {meta['dir']}" for meta, _, _ in runs]
        pick = st.selectbox("Xem chi tiết lượt chạy", names, key="run_pick")
        meta, m, recs = runs[names.index(pick)]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Ma trận nhầm lẫn** (hàng = nhãn đúng, cột = dự đoán)")
            st.dataframe(pd.DataFrame(m["confusion"]["matrix"], index=LABELS, columns=LABELS))
        with c2:
            st.markdown("**Theo nhãn**")
            st.dataframe(pd.DataFrame(m["per_label"]).T)
        if m.get("agent"):
            st.write("Lý do dừng:", {STOP_VI.get(k2, k2): v for k2, v in m["agent"]["stop_reasons"].items()})
        wrong = [r for r in recs if not r["correct"]]
        st.markdown(f"**Các mệnh đề dự đoán sai ({len(wrong)})**")
        if wrong:
            st.dataframe(pd.DataFrame([{"uid": r["uid"], "Nhãn đúng": r["gold"], "Dự đoán": r["pred"],
                                        "Chủ đề": r.get("topic", ""), "Mệnh đề": r["claim"], "Lý do": r["rationale"]}
                                       for r in wrong]), hide_index=True)

# ------------------------------------------------------------------ tab 3
with tab_arch:
    st.markdown("""
**Cấu hình thí nghiệm:** A không truy xuất · B bằng chứng chuẩn (cận trên) · B_ctx cả bài báo gốc ·
C RAG một lượt · D agent lặp.

**Agent D** (LangGraph): LLM chỉ *đề xuất* đoạn nào liên quan và bằng chứng đã đủ chưa; nút `decide` viết bằng code chọn
bước tiếp theo. Đã có đoạn liên quan nhưng còn thiếu: đọc cả bài đó. Chưa có đoạn nào liên quan: viết lại truy vấn. Dừng khi
đủ bằng chứng · đã đọc cả bài · hết số vòng · hết ngân sách token · truy vấn lặp / không có đoạn mới · lỗi LLM. Trạng thái
(truy vấn, các đoạn đã thấy, token) do đồ thị giữ, không phải LLM.

**Phán quyết theo chi tiết:** LLM tách mệnh đề thành từng chi tiết và đối chiếu với bằng chứng; code suy ra nhãn. Có chi tiết
mâu thuẫn → REFUTED; không mâu thuẫn nhưng có chi tiết không được nhắc tới → NEI; mọi chi tiết đều có bằng chứng → SUPPORTED.

**An toàn:** nội dung bài báo được bọc thẻ và coi là dữ liệu; ký tự `< >` bị thay để văn bản không giả mạo được thẻ;
ID bằng chứng do model bịa bị loại; khoá API chỉ nằm trong `.env` trên máy.
""")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f6f8fa", fontname="Helvetica"];
  START [shape=circle, label="", width=0.25, fillcolor="#24292f"]; END [shape=doublecircle, label="", width=0.2, fillcolor="#24292f"];
  retrieve [label="retrieve\\n(BM25, top-5)"]; assess [label="assess\\n(LLM: đủ chưa?)"];
  decide [label="decide\\n(code chọn bước)", fillcolor="#fff8c5"]; rewrite [label="rewrite\\n(truy vấn mới)"];
  judge [label="judge\\n(LLM: từng chi tiết,\\ncode: nhãn)"]; read [label="read_article\\n(đọc cả bài)"];
  START -> retrieve -> assess -> decide; decide -> read [label="thiếu, có đoạn liên quan"]; read -> assess;
  decide -> rewrite [label="chưa có đoạn liên quan"]; rewrite -> retrieve;
  decide -> judge [label="dừng"]; retrieve -> judge [label="không có đoạn mới", style=dashed]; judge -> END;
}
""")
