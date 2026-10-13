"""
workflow.py
------------
Hai LangGraph Agent dùng chung node log và cv_guard:

  CV -> Job (mặc định, đúng đề bài FA26AI45 — gợi ý việc làm cho ứng viên):
      parse_cv -> [reparse] -> review -> retrieve_jobs <-> [adjust] -> rank_jobs -> explain_jobs -> verify -> career_advice
      -> log_to_db  (nhánh điều kiện / thử lại: agent/controller.py)
  JD -> CV (tính năng phụ cho nhà tuyển dụng — "Resume Screening"):
      parse_jd -> retrieve_candidates -> check_cv_integrity -> rank_candidates -> generate_explanation -> log_to_db

CHẠY (từ src/)
  python -m agent.workflow --demo --cv-file cv.pdf                   # CV -> Job (PDF / DOCX / ảnh)
  python -m agent.workflow --eval --n-samples 30                      # eval CV -> Job (CV text từ Resume.csv)
  python -m agent.workflow --mode jd2cv --demo --jd-file jd.txt       # JD -> CV
  python -m agent.workflow --mode jd2cv --eval --jd-source csv --jd-csv jds.csv

EVAL (weak label theo ngành, cùng quy ước Eval/category_labels.py):
  CV -> Job: job relevant nếu ngành suy từ TITLE job chứa Category của CV. Không biết hết job relevant
             trong 94k job nên chỉ báo P@K, MRR, Hit@K (không có recall); job có title không suy được ngành
             bị tính là không relevant (tỉ lệ này được báo kèm).
  JD -> CV : CV relevant nếu Category thuộc ngành suy từ title JD.
Cần Postgres `cv_matching` (job_postings) và Ollama đang chạy.
"""

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from langgraph.graph import END, StateGraph

from agent.job_nodes import (career_advice_node, explain_jobs_node, parse_cv_node, rank_jobs_node,
                             retrieve_jobs_node)
from agent.nodes import (
    candidate_retrieval_node,
    cv_integrity_node,
    db_logging_node,
    explainable_reasoning_node,
    jd_parsing_node,
    reranking_node,
)
from agent.state import AgentState

_SRC_DIR = Path(os.path.abspath(__file__)).parent.parent
_REPO_ROOT = _SRC_DIR.parent
_LOG_DIR = _REPO_ROOT / "logs"

DEFAULT_EVAL_K = 5
DEFAULT_EVAL_N_SAMPLES = 30
DEMO_JD = ("Registered Nurse for ICU. BSN required, 2+ years of acute care experience, "
           "patient assessment, medication administration, BLS/ACLS certification.")
DEMO_CV = _SRC_DIR / "parsers" / "Eval" / "cv_synth" / "pdf" / "cv_000.pdf"


def _linear_graph(steps):
    """steps: [(tên, node)] nối tuần tự rồi END."""
    g = StateGraph(AgentState)
    for name, fn in steps:
        g.add_node(name, fn)
    g.set_entry_point(steps[0][0])
    for (a, _), (b, _) in zip(steps, steps[1:]):
        g.add_edge(a, b)
    g.add_edge(steps[-1][0], END)
    return g.compile()


def build_job_recommendation_agent(skip_parse: bool = False, checkpointer=None):
    """CV -> Job (đúng đề bài), có bộ điều khiển agent (agent/controller.py):

        parse_cv ─┬─(LLM lỗi / thiếu hồ sơ, ≤1 lần)─► reparse_cv ─┐
                  └──────────────────────────────────────────────┴─► review_profile (interrupt nếu human_review)
                                                                      ─► record_feedback (bản máy đọc vs bản sửa)
        retrieve_jobs ─┬─(lỗi DB / 0 job / khớp kém)─► adjust_retrieval ─► retrieve_jobs
                       ├─(hết cách)─► accept_result ─► rank_jobs | explain_jobs (khi 0 job)
                       └─(ok)─► rank_jobs ─► explain_jobs ─► verify_explanations ─► career_advice ─► log_to_db

    checkpointer: bắt buộc khi state["human_review"] = True (web: InMemorySaver, resume bằng Command(resume=...)).
    skip_parse=True: vào thẳng retrieve_jobs (giữ cho code / eval cũ)."""
    from agent.controller import (accept_result_node, adjust_retrieval_node, record_feedback_node, reparse_cv_node,
                                  review_profile_node,
                                  route_after_accept, route_after_parse, route_after_retrieve, verify_explanations_node)

    g = StateGraph(AgentState)
    for name, fn in [("parse_cv", parse_cv_node), ("reparse_cv", reparse_cv_node), ("review_profile", review_profile_node),
                     ("record_feedback", record_feedback_node),
                     ("retrieve_jobs", retrieve_jobs_node), ("adjust_retrieval", adjust_retrieval_node),
                     ("accept_result", accept_result_node), ("rank_jobs", rank_jobs_node),
                     ("explain_jobs", explain_jobs_node), ("verify_explanations", verify_explanations_node),
                     ("career_advice", career_advice_node), ("log_to_db", db_logging_node)]:
        g.add_node(name, fn)
    g.set_entry_point("retrieve_jobs" if skip_parse else "parse_cv")
    g.add_conditional_edges("parse_cv", route_after_parse, ["reparse_cv", "review_profile"])
    g.add_conditional_edges("reparse_cv", route_after_parse, ["reparse_cv", "review_profile"])
    g.add_edge("review_profile", "record_feedback")
    g.add_edge("record_feedback", "retrieve_jobs")
    g.add_conditional_edges("retrieve_jobs", route_after_retrieve, ["adjust_retrieval", "accept_result", "rank_jobs"])
    g.add_edge("adjust_retrieval", "retrieve_jobs")
    g.add_conditional_edges("accept_result", route_after_accept, ["rank_jobs", "explain_jobs"])
    for a, b in [("rank_jobs", "explain_jobs"), ("explain_jobs", "verify_explanations"),
                 ("verify_explanations", "career_advice"), ("career_advice", "log_to_db")]:
        g.add_edge(a, b)
    g.add_edge("log_to_db", END)
    return g.compile(checkpointer=checkpointer)


def build_candidate_search_agent():
    """JD -> CV (tìm ứng viên cho nhà tuyển dụng)."""
    return _linear_graph([("parse_jd", jd_parsing_node), ("retrieve_candidates", candidate_retrieval_node),
                          ("check_cv_integrity", cv_integrity_node), ("rank_candidates", reranking_node),
                          ("generate_explanation", explainable_reasoning_node), ("log_to_db", db_logging_node)])


# Tên cũ (eval_pipeline.py và code cũ gọi) — vẫn là agent JD -> CV.
build_recruitment_agent = build_candidate_search_agent


def _eval_modules():
    sys.path.insert(0, str(_SRC_DIR / "embeddings" / "Eval"))
    import embedding_benchmark as eb  # noqa: E402
    from category_labels import CATEGORY_KEYWORDS, categories_for_title  # noqa: E402
    from metrics import average_metrics, evaluate_single_query  # noqa: E402

    return eb, CATEGORY_KEYWORDS, categories_for_title, average_metrics, evaluate_single_query


def _result(pipeline: str, note: str, k: int, rows: list, start: float, metric_keys) -> dict:
    _, _, _, average_metrics, _ = _eval_modules()
    return {"pipeline": pipeline, "method_note": note, "k": k, "n_samples": len(rows),
            "elapsed_seconds": round(time.perf_counter() - start, 2),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "averaged_metrics": average_metrics([{m: r[m] for m in metric_keys} for r in rows]),
            "per_query": rows}


# ---------------------------------------------------------------------------
# EVAL CV -> Job
# ---------------------------------------------------------------------------
def run_job_evaluation(k: int = DEFAULT_EVAL_K, n_samples: int = DEFAULT_EVAL_N_SAMPLES, seed: int = 42) -> dict:
    eb, _, categories_for_title, _, evaluate_single_query = _eval_modules()
    cv = eb.load_cvs(eb.DEFAULT_CV_CSV, None, seed)
    # Cân bằng ngành: xoay vòng các ngành, mỗi lượt lấy 1 CV ngẫu nhiên.
    rng = random.Random(seed)
    groups = {c: rng.sample(list(g.index), len(g)) for c, g in cv.groupby("Category")}
    picked, cats = [], sorted(groups)
    while len(picked) < n_samples and any(groups.values()):
        for c in cats:
            if groups[c] and len(picked) < n_samples:
                picked.append(groups[c].pop())

    app = build_job_recommendation_agent()
    rows, start = [], time.perf_counter()
    for i in picked:
        cat = cv.at[i, "Category"]
        try:
            st = app.invoke({"mode": "cv_to_job", "cv_raw_text": cv.at[i, "Resume_str"], "top_k": k, "persist": False})
            report, logs = st.get("final_ranking_report", []), st.get("execution_logs", [])
        except Exception as e:
            report, logs = [], [f"app.invoke() lỗi: {type(e).__name__}: {e}"]
            print(f"[eval] Lỗi với CV {cv.at[i, 'ID']}: {e}")
        ids = [j["id"] for j in report]
        job_cats = [sorted(categories_for_title(j["name"])) for j in report]
        relevant = {jid for jid, jc in zip(ids, job_cats) if cat in jc}
        m = evaluate_single_query(ids, relevant, k)
        rows.append({"cv_id": cv.at[i, "ID"], "category": cat,
                     "retrieved": [{"job_id": j["id"], "title": j["name"], "cats": c} for j, c in zip(report, job_cats)],
                     "unlabeled_jobs": sum(1 for c in job_cats if not c),
                     "precision_at_k": m["precision_at_k"], "mrr": m["mrr"], "hit_rate_at_k": m["hit_rate_at_k"],
                     "execution_logs": logs})
        print(f"[eval] {len(rows)}/{len(picked)} CV {cat}: P@{k}={m['precision_at_k']:.2f} MRR={m['mrr']:.2f}", flush=True)

    res = _result("build_job_recommendation_agent().invoke() — CV -> Job (cv_parser + search.py + Qwen explain)",
                  "Weak label: job relevant nếu ngành suy từ title job chứa Category của CV. Không có recall "
                  "(không biết tổng số job relevant trong 94k job).", k, rows, start,
                  ("precision_at_k", "mrr", "hit_rate_at_k"))
    n_jobs = sum(len(r["retrieved"]) for r in rows) or 1
    res["unlabeled_job_ratio"] = round(sum(r["unlabeled_jobs"] for r in rows) / n_jobs, 4)
    return res


# ---------------------------------------------------------------------------
# EVAL JD -> CV
# ---------------------------------------------------------------------------
def run_evaluation(k: int = DEFAULT_EVAL_K, n_samples: int = DEFAULT_EVAL_N_SAMPLES, seed: int = 42,
                   jd_source: str = "pg", jd_csv: str = None) -> dict:
    eb, CATEGORY_KEYWORDS, _, _, evaluate_single_query = _eval_modules()
    from cv_search import get_index  # noqa: E402  (nodes.py đã thêm src/embeddings vào sys.path)

    # Cân bằng ngành giống benchmark: lấy dư (~2 x n/24 JD mỗi ngành, thứ tự đã xáo) rồi giữ n_samples JD đầu.
    per_cat = 2 * -(-n_samples // len(CATEGORY_KEYWORDS))
    jd = eb.load_jds(jd_source, Path(jd_csv) if jd_csv else None, per_category=per_cat, seed=seed)
    rel = eb.relevant_sets(jd, get_index().cv)
    keep = [i for i, r in enumerate(rel) if r][:n_samples]
    if not keep:
        raise RuntimeError("Không có JD nào gán được ngành — kiểm tra nguồn JD (Postgres/CSV).")

    app = build_candidate_search_agent()
    rows, start = [], time.perf_counter()
    for i in keep:
        row = jd.iloc[i]
        try:
            st = app.invoke({"mode": "jd_to_cv", "raw_jd_text": row["text"], "top_k": k, "persist": False})
            ranked = [c["id"] for c in st.get("final_ranking_report", [])]
            logs = st.get("execution_logs", [])
        except Exception as e:
            ranked, logs = [], [f"app.invoke() lỗi: {type(e).__name__}: {e}"]
            print(f"[eval] Lỗi với job_id={row['job_id']}: {e}")
        rows.append({"job_id": row["job_id"], "title": row["title"], "categories": sorted(row["cats"]),
                     "n_relevant": len(rel[i]), "retrieved_top_k": ranked, "execution_logs": logs,
                     **evaluate_single_query(ranked, rel[i], k)})

    return _result("build_candidate_search_agent().invoke() — JD -> CV (cv_search + cv_guard)",
                   "Weak label theo ngành: CV relevant nếu Category thuộc ngành suy từ title JD. "
                   "Mỗi JD có ~100 CV relevant nên recall@K thô thấp; đọc MRR / Hit@K / P@K.", k, rows, start,
                   ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_rate_at_k"))


# ---------------------------------------------------------------------------
# In / ghi kết quả
# ---------------------------------------------------------------------------
def _format_eval_report(result: dict) -> str:
    m, k = result["averaged_metrics"], result["k"]
    names = {"precision_at_k": f"Precision@{k}", "recall_at_k": f"Recall@{k}", "mrr": "MRR",
             "ndcg_at_k": f"nDCG@{k}", "hit_rate_at_k": f"Hit Rate@{k}"}
    lines = ["=" * 72, f"EVAL — {result['pipeline']}", "=" * 72,
             f"Timestamp (UTC): {result['timestamp_utc']}",
             f"K = {k} | N = {result['n_samples']} | Thời gian chạy = {result['elapsed_seconds']}s",
             f"Method note: {result['method_note']}", "-" * 72]
    lines += [f"{names[key]:<14}: {m[key]:.4f}" for key in names if key in m]
    if "unlabeled_job_ratio" in result:
        lines.append(f"Job không suy được ngành: {result['unlabeled_job_ratio']:.1%} (tính là không relevant)")
    lines += ["-" * 72, "Ví dụ 3 truy vấn đầu tiên:"]
    for row in result["per_query"][:3]:
        lines.append("  - " + json.dumps({kk: vv for kk, vv in row.items() if kk != "execution_logs"},
                                         ensure_ascii=False)[:400])
    lines.append("=" * 72)
    return "\n".join(lines)


def _write_eval_logs(result: dict, tag: str):
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = _LOG_DIR / f"eval_{tag}_{ts_tag}.json"
    log_path = _LOG_DIR / f"eval_{tag}_{ts_tag}.log"
    payload = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    json_path.write_text(payload, encoding="utf-8")
    (_LOG_DIR / f"eval_{tag}_latest.json").write_text(payload, encoding="utf-8")
    log_path.write_text(_format_eval_report(result) + "\n", encoding="utf-8")
    return log_path, json_path


def _print_report(result: dict) -> None:
    print("\n--- KẾT QUẢ AGENT ---")
    if result.get("parsed_cv"):
        print("parsed_cv:", json.dumps(result["parsed_cv"], ensure_ascii=False))
    if result.get("parsed_jd"):
        print("parsed_jd:", result.get("parsed_jd"))
    for i, c in enumerate(result.get("final_ranking_report", []), 1):
        extra = c.get("company") or c.get("category")
        print(f"{i}. {c['name']} [{extra}] score={c['score']}")
        if c.get("matched_skills") or c.get("missing_skills"):
            print(f"   khớp: {c.get('matched_skills')} | thiếu: {c.get('missing_skills')}")
        print(f"   {c['reason']}")
    print("token_usage:", result.get("token_usage"))
    print("\nexecution_logs:")
    for line in result.get("execution_logs", []):
        print("  -", line)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="AI Recruitment Agent — CV -> Job (mặc định) hoặc JD -> CV")
    cli.add_argument("--mode", choices=["cv2job", "jd2cv"], default="cv2job")
    cli.add_argument("--demo", action="store_true", help="Chạy 1 lần và in báo cáo")
    cli.add_argument("--eval", action="store_true", help="Eval end-to-end trên N mẫu")
    cli.add_argument("--cv-file", help=f"(cv2job demo) CV PDF/DOCX/ảnh; mặc định {DEMO_CV.name} tổng hợp")
    cli.add_argument("--jd-file", help="(jd2cv demo) file .txt chứa JD; bỏ trống = JD mẫu")
    cli.add_argument("--k", type=int, default=DEFAULT_EVAL_K, help="Số kết quả trả về / K của metric")
    cli.add_argument("--no-persist", action="store_true", help="(demo) không ghi agent_runs")
    cli.add_argument("--n-samples", type=int, default=DEFAULT_EVAL_N_SAMPLES)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--jd-source", choices=["pg", "csv"], default="pg", help="(jd2cv eval)")
    cli.add_argument("--jd-csv", default=None, help="(jd2cv eval) CSV job_id,title,description")
    a = cli.parse_args()
    if not (a.demo or a.eval):
        cli.error("chọn --demo hoặc --eval")

    if a.mode == "cv2job" and a.demo:
        _print_report(build_job_recommendation_agent().invoke(
            {"mode": "cv_to_job", "cv_file": a.cv_file or str(DEMO_CV), "top_k": a.k, "persist": not a.no_persist}))
    elif a.mode == "jd2cv" and a.demo:
        jd_text = Path(a.jd_file).read_text(encoding="utf-8") if a.jd_file else DEMO_JD
        _print_report(build_candidate_search_agent().invoke(
            {"mode": "jd_to_cv", "raw_jd_text": jd_text, "top_k": a.k, "persist": not a.no_persist}))
    else:
        if a.mode == "jd2cv":
            if a.jd_source == "csv" and not a.jd_csv:
                cli.error("--jd-source csv cần --jd-csv")
            res = run_evaluation(a.k, a.n_samples, a.seed, a.jd_source, a.jd_csv)
        else:
            res = run_job_evaluation(a.k, a.n_samples, a.seed)
        print(_format_eval_report(res))
        log_path, json_path = _write_eval_logs(res, "cv2job" if a.mode == "cv2job" else "workflow")
        print(f"\nĐã ghi log:\n  {log_path}\n  {json_path}")
