"""
job_nodes.py
-------------
Node của Agent gợi ý việc làm CV -> Job (đúng đề bài FA26AI45):

  parse_cv      → parsers/cv_parser.py: PDF/DOCX (text layer, lọc chữ ẩn qua cv_guard) hoặc ảnh/scan (PP-OCR)
                  → Qwen trích JSON {name, email, phone, title, years_experience, education, skills}
  retrieve_jobs → embeddings/search.py::weighted_hybrid_search_top_k() trên bảng job_postings (pgvector + FTS)
  rank_jobs     → giữ thứ tự hybrid; gắn cảnh báo nếu cv_guard đánh giá CV high/critical
  explain_jobs  → agent/explain.py: LLM (qwen3:4b) trích kỹ năng job (cache theo job_id), code so khớp với CV
                  (nguyên văn / bge-m3) -> khớp & thiếu nhất quán; lý do từ bằng chứng (hoặc LLM diễn đạt).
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
    """Query tìm job = TEXT CV THÔ (2000 ký tự đầu), đúng bước "CV embedding generation" của đề bài.
    Nhãn fit thật (20 CV): text thô P@5 0,83 vs ghép chức danh + kỹ năng parse lên đầu 0,75 (sw 0,9–1,0,
    agent/Eval/tune_cv2job_weights.py). Phần parse dùng cho giải thích / xếp hạng, không cho truy vấn.
    Chỉ khi không có text mới dùng chức danh + kỹ năng."""
    if (cv_text or "").strip():
        return cv_text[:_MAX_CV_QUERY_CHARS]  # giữ đúng cấu hình đã đo (cắt theo ký tự)
    return parsed_prefix_query(parsed_cv, "")


def parsed_prefix_query(parsed_cv: Dict[str, Any], cv_text: str) -> str:
    """Query CŨ (trước 2026-10-12): chức danh + kỹ năng parse đặt đầu, rồi CV cắt theo ranh giới từ.
    Giữ lại để các eval cũ (cấu hình "hybrid_agent"/"agent") tái lập được."""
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
# Cách cũ (E0, commit 85e0d38) — giữ lại để agent/Eval/eval_explain.py so sánh.
_EXPLAIN_PROMPT = """You are a career advisor. {notice}

Candidate profile (extracted from the CV):
{cv}

Skills of the candidate that this job mentions (already verified): {matched}

Job: {title} at {company}
{description}

List up to 5 short skill names (1-4 words each) that this job REQUIRES and that are NOT in the candidate profile.
Return ONLY one JSON object: {{"missing_skills": ["...", "..."]}}

JSON:"""


def _has(term: str, text: str) -> bool:
    return bool(term) and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None


def _matched_skills(job: Dict, cv_skills: List[str]) -> List[str]:
    """Bằng chứng: kỹ năng của CV có xuất hiện trong title/mô tả job (không để LLM tự nhận)."""
    text = f"{job.get('title', '')} {job.get('description', '')}"
    return [s for s in cv_skills if _has(s, text)]


def _llm_explain_one(cv_block: str, job: Dict, matched: List[str]) -> tuple[Dict, Dict[str, int]]:
    """Một lần gọi Qwen cho MỘT job: model 3B hay bỏ sót khi phải trả lời cả danh sách job một lúc."""
    from parsers.jd_parser import LLM_TIMEOUT_SECONDS, LOCAL_LLM_MODEL, LOCAL_LLM_URL, _extract_json
    from security.cv_guard import UNTRUSTED_NOTICE

    r = requests.post(LOCAL_LLM_URL, timeout=LLM_TIMEOUT_SECONDS, json={
        "model": LOCAL_LLM_MODEL, "stream": False, "format": "json", "options": {"temperature": 0, "num_ctx": 4096},
        "prompt": _EXPLAIN_PROMPT.format(notice=UNTRUSTED_NOTICE, cv=cv_block, matched=", ".join(matched) or "none",
                                         title=job["title"], company=job.get("company", ""),
                                         description=(job.get("description") or "")[:_MAX_JOB_CHARS_FOR_LLM])})
    r.raise_for_status()
    body = r.json()
    return (_extract_json(body.get("response", "")),
            {"prompt_tokens": int(body.get("prompt_eval_count", 0)), "completion_tokens": int(body.get("eval_count", 0))})


def _reason(job: Dict, cv: Dict, matched: List[str], missing: List[str], n_cv_skills: int) -> str:
    """Lý do dựng từ bằng chứng. Không để Qwen 3B viết câu lý do: thử nghiệm cho thấy nó nhầm kỹ năng
    CV không nhắc trong JD thành kỹ năng ứng viên "thiếu" (câu tự mâu thuẫn)."""
    parts = [f"Khớp {len(matched)}/{n_cv_skills} kỹ năng của CV" + (f" ({', '.join(matched)})." if matched else ".")]
    if missing:
        parts.append(f"Job còn yêu cầu: {', '.join(missing)}.")
    if job.get("experience"):
        parts.append(f"Cấp độ job: {job['experience']}; CV: {cv.get('years_experience') or '?'} năm kinh nghiệm.")
    return " ".join(parts)


def explain_jobs_node(state: AgentState) -> Dict:
    """agent/explain.py: LLM (mặc định qwen3:4b, env CV2JOB_LLM) trích kỹ năng job (cache theo job_id),
    code so khớp với CV (nguyên văn / bge-m3) -> khớp & thiếu không thể mâu thuẫn; lý do = câu mẫu từ bằng chứng
    hoặc LLM diễn đạt nếu CV2JOB_VERBALIZE=1. So sánh với cách cũ (E0, các hàm ở trên): agent/Eval/eval_explain.py."""
    print("[CV->Job 4] Explaining recommendations...")
    from agent.explain import DEFAULT_MODEL, explain_jobs

    cv = state.get("parsed_cv") or {}
    tokens = dict(state.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0})
    level = ((state.get("cv_integrity") or {}).get("input_cv") or {}).get("level", "unchecked")
    jobs = state.get("ranked_jobs") or []
    results = explain_jobs(jobs, cv, state.get("cv_clean_text", ""))

    report = []
    for j, r in zip(jobs, results):
        for key, val in r["tokens"].items():
            tokens[key] = tokens.get(key, 0) + val
        reason = r["reason"] + (f" (CẢNH BÁO cv_guard: CV mức {level})" if level in _DEMOTE_LEVELS else "")
        report.append({"id": j["job_id"], "name": j["title"], "company": j.get("company"),
                       "experience_level": j.get("experience"), "score": round(j.get("hybrid_score", 0.0), 4),
                       "job_skills": r["job_skills"], "matched_skills": r["matched_skills"],
                       "match_evidence": r["match_evidence"], "missing_skills": r["missing_skills"], "reason": reason})
    n_fb = sum(r["method"] != "llm" for r in results)
    return {"final_ranking_report": report, "token_usage": tokens,
            "execution_logs": _log(state, f"Explained {len(report)} job (model={DEFAULT_MODEL}, {n_fb} fallback)")}
