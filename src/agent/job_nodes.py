"""
job_nodes.py
-------------
Node của Agent gợi ý việc làm CV -> Job (đúng đề bài FA26AI45):

  parse_cv      → parsers/cv_parser.py: PDF/DOCX (text layer, lọc chữ ẩn qua cv_guard) hoặc ảnh/scan (PP-OCR)
                  → Qwen trích JSON {name, email, phone, title, years_experience, education, skills}
  retrieve_jobs → embeddings/search.py::weighted_hybrid_search_top_k() trên bảng job_postings (pgvector + FTS)
  rank_jobs     → giữ thứ tự hybrid; gắn cảnh báo nếu cv_guard đánh giá CV high/critical
  explain_jobs  → MỘT lần gọi Qwen cho cả top-K: kỹ năng khớp / thiếu + lý do; token thật từ Ollama.
                  Kết quả LLM bị kiểm bằng chứng: kỹ năng "khớp" phải có trong CV, "thiếu" phải có trong JD.
                  LLM lỗi -> giải thích rule-based.
  log_to_db     → nodes.db_logging_node (bảng agent_runs, mode = "cv_to_job")
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

import requests

from agent.nodes import _log  # nodes.py cũng thiết lập sys.path cho embeddings/parsers
from agent.state import AgentState

DEFAULT_TOP_K = 5
_MAX_CV_QUERY_CHARS = 2000
_MAX_JOB_CHARS_FOR_LLM = 1200
_DEMOTE_LEVELS = {"high", "critical"}


# --------------------------------------------------------------------------
# 1. Parse CV
# --------------------------------------------------------------------------
def parse_cv_node(state: AgentState) -> Dict:
    print("[CV->Job 1] Parsing CV...")
    from parsers.cv_parser import parse_cv

    try:
        if state.get("cv_file"):
            res = parse_cv(state["cv_file"])
        elif state.get("cv_raw_text"):
            res = parse_cv(state["cv_raw_text"], is_text=True)
        else:
            return {"parsed_cv": {}, "execution_logs": _log(state, "Không có cv_file / cv_raw_text")}
    except Exception as e:
        return {"parsed_cv": {}, "execution_logs": _log(state, f"cv_parser lỗi: {type(e).__name__}: {e}")}
    integ = res["integrity"]
    return {"parsed_cv": res["fields"], "cv_clean_text": res["text"], "cv_integrity": {"input_cv": integ},
            "execution_logs": _log(state, f"Parsed CV (source={res['source']}, method={res['method']}, "
                                          f"cv_guard={integ.get('level')})")}


# --------------------------------------------------------------------------
# 2. Retrieve jobs
# --------------------------------------------------------------------------
def build_job_query(parsed_cv: Dict[str, Any], cv_text: str) -> str:
    """Chức danh + kỹ năng đặt đầu (tín hiệu mạnh cho cả embedding lẫn FTS), sau đó là nội dung CV đã cắt."""
    head = ". ".join(p for p in (parsed_cv.get("title", ""), ", ".join(parsed_cv.get("skills") or [])) if p)
    body = (cv_text or "").strip()[:_MAX_CV_QUERY_CHARS]
    if len(cv_text or "") > _MAX_CV_QUERY_CHARS:
        body = body[: body.rfind(" ")] if " " in body else body
    return f"{head}. {body}".strip(". ") if head else body


def retrieve_jobs_node(state: AgentState) -> Dict:
    print("[CV->Job 2] Retrieving jobs...")
    k = int(state.get("top_k") or DEFAULT_TOP_K)
    query = build_job_query(state.get("parsed_cv") or {}, state.get("cv_clean_text", ""))
    if not query:
        return {"retrieved_jobs": [], "execution_logs": _log(state, "CV rỗng — bỏ qua truy xuất")}
    try:
        from search import weighted_hybrid_search_top_k

        jobs = weighted_hybrid_search_top_k(query, k=k)
    except Exception as e:
        return {"retrieved_jobs": [], "execution_logs": _log(state, f"search.py lỗi: {type(e).__name__}: {e}")}
    return {"retrieved_jobs": jobs,
            "execution_logs": _log(state, f"Retrieved {len(jobs)} job via weighted_hybrid_search_top_k (job_postings)")}


# --------------------------------------------------------------------------
# 3. Rank
# --------------------------------------------------------------------------
def rank_jobs_node(state: AgentState) -> Dict:
    print("[CV->Job 3] Ranking jobs...")
    jobs = sorted(state.get("retrieved_jobs") or [], key=lambda j: -j.get("hybrid_score", 0.0))
    level = ((state.get("cv_integrity") or {}).get("input_cv") or {}).get("level", "unchecked")
    msg = f"Ranked {len(jobs)} job by hybrid score"
    if level in _DEMOTE_LEVELS:
        msg += f"; CV bị cv_guard đánh giá {level} — kết quả cần người duyệt"
    return {"ranked_jobs": jobs, "execution_logs": _log(state, msg)}


# --------------------------------------------------------------------------
# 4. Explain
# --------------------------------------------------------------------------
_EXPLAIN_PROMPT = """You are a career advisor. {notice}

Candidate profile (extracted from the CV):
{cv}

For EACH job below, compare it with the candidate. Return ONLY one JSON object:
{{"jobs": [{{"job_id": "...", "matched_skills": [skills of the candidate that the job needs],
            "missing_skills": [up to 5 important skills the job requires that the candidate does not show],
            "reason": "one sentence on why this job fits or not"}}]}}

Jobs:
{jobs}

JSON:"""


def _has(term: str, text: str) -> bool:
    return bool(term) and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None


def _rule_explain(job: Dict, cv_skills: List[str]) -> Dict:
    text = f"{job.get('title', '')} {job.get('description', '')}"
    matched = [s for s in cv_skills if _has(s, text)]
    return {"matched_skills": matched, "missing_skills": [],
            "reason": f"Khớp {len(matched)}/{len(cv_skills)} kỹ năng của CV trong mô tả công việc."}


def _llm_explain(parsed_cv: Dict, jobs: List[Dict]) -> tuple[Dict[str, Dict], Dict[str, int]]:
    from parsers.jd_parser import LLM_TIMEOUT_SECONDS, LOCAL_LLM_MODEL, LOCAL_LLM_URL, _extract_json
    from security.cv_guard import UNTRUSTED_NOTICE, wrap_untrusted

    cv = wrap_untrusted(f"Title: {parsed_cv.get('title', '')}\nYears of experience: {parsed_cv.get('years_experience')}\n"
                        f"Education: {parsed_cv.get('education', '')}\nSkills: {', '.join(parsed_cv.get('skills') or [])}")
    job_txt = "\n\n".join(f"[job_id={j['job_id']}] {j['title']} at {j.get('company', '')}\n"
                          f"{(j.get('description') or '')[:_MAX_JOB_CHARS_FOR_LLM]}" for j in jobs)
    r = requests.post(LOCAL_LLM_URL, timeout=LLM_TIMEOUT_SECONDS * 2, json={
        "model": LOCAL_LLM_MODEL, "stream": False, "format": "json",
        "options": {"temperature": 0, "num_ctx": 8192},
        "prompt": _EXPLAIN_PROMPT.format(notice=UNTRUSTED_NOTICE, cv=cv, jobs=job_txt)})
    r.raise_for_status()
    body = r.json()
    items = _extract_json(body.get("response", "")).get("jobs", [])
    tokens = {"prompt_tokens": int(body.get("prompt_eval_count", 0)), "completion_tokens": int(body.get("eval_count", 0))}
    return {str(it.get("job_id")): it for it in items if isinstance(it, dict)}, tokens


def explain_jobs_node(state: AgentState) -> Dict:
    print("[CV->Job 4] Explaining recommendations...")
    cv = state.get("parsed_cv") or {}
    cv_skills = [s for s in cv.get("skills") or [] if s]
    jobs = state.get("ranked_jobs") or []
    tokens = dict(state.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0})
    try:
        by_id, t = _llm_explain(cv, jobs) if jobs else ({}, {})
        for key, val in t.items():
            tokens[key] = tokens.get(key, 0) + val
        method = "llm"
    except Exception as e:
        print(f"[CV->Job 4] LLM lỗi ({type(e).__name__}: {e}) — dùng rule-based")
        by_id, method = {}, "rule"

    level = ((state.get("cv_integrity") or {}).get("input_cv") or {}).get("level", "unchecked")
    report = []
    for j in jobs:
        text = f"{j.get('title', '')} {j.get('description', '')}"
        it = by_id.get(str(j["job_id"]))
        if it:  # kiểm bằng chứng: không nhận kỹ năng mà CV/JD không hề nhắc
            matched = [s for s in it.get("matched_skills") or [] if any(_has(s, c) or _has(c, s) for c in cv_skills)]
            missing = [s for s in it.get("missing_skills") or [] if _has(s, text) and s not in matched]
            reason = str(it.get("reason") or "")
        else:
            rb = _rule_explain(j, cv_skills)
            matched, missing, reason = rb["matched_skills"], rb["missing_skills"], rb["reason"]
        if level in _DEMOTE_LEVELS:
            reason += f" (CẢNH BÁO cv_guard: CV mức {level})"
        report.append({"id": j["job_id"], "name": j["title"], "company": j.get("company"),
                       "experience_level": j.get("experience"), "score": round(j.get("hybrid_score", 0.0), 4),
                       "matched_skills": matched, "missing_skills": missing, "reason": reason})
    return {"final_ranking_report": report, "token_usage": tokens,
            "execution_logs": _log(state, f"Explained {len(report)} job ({method})")}
