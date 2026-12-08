"""
job_nodes.py
-------------
Node của Agent gợi ý việc làm CV -> Job (đúng đề bài FA26AI45):

  parse_cv      → parsers/cv_parser.py: PDF/DOCX (text layer, lọc chữ ẩn qua cv_guard) hoặc ảnh/scan (PP-OCR)
                  → Qwen trích JSON {name, email, phone, title, years_experience, education, skills}
  retrieve_jobs → SEARCH_BACKEND=qdrant (mặc định): embeddings/qdrant_jobs.py::hybrid_search() — collection "jobs",
                  bge-m3 dense + sparse; Qdrant lỗi hoặc SEARCH_BACKEND=pgvector -> search.py::weighted_hybrid_search_top_k()
                  (pgvector + FTS). Lấy RERANK_POOL (>= 10) ứng viên
  rank_jobs     → agent/rerank.py: 1·thứ hạng hybrid + 2·độ phủ kỹ năng (cấp độ trọng số 0) -> top_k;
                  ablation nhãn fit thật: P@5 0,86 -> 0,92, nDCG@5 0,619 -> 0,679 so với giữ thứ tự hybrid. Cảnh báo nếu cv_guard đánh giá CV high/critical
  explain_jobs  → agent/explain.py: LLM (qwen2.5:3b) trích kỹ năng job (cache theo job_id), code so khớp với CV
                  (nguyên văn / bge-m3) -> khớp & thiếu nhất quán; lý do từ bằng chứng (hoặc LLM diễn đạt).
                  LLM lỗi -> giải thích rule-based.
  career_advice → agent/career.py: kỹ năng nên học (gom "thiếu" của top-K, gộp gần nghĩa) + chức danh ở cấp
                  tiếp theo gần CV nhất (job thật trong DB) kèm đã có / còn thiếu
  log_to_db     → nodes.db_logging_node (bảng agent_runs, mode = "cv_to_job")
"""

from __future__ import annotations

import re
from typing import Any, Dict, List


from agent.nodes import _log  # nodes.py cũng thiết lập sys.path cho embeddings/parsers
from agent.state import AgentState

DEFAULT_TOP_K = 5
RERANK_POOL = 10  # số ứng viên lấy từ search để rerank (đã đo: top-10 -> top-5)
# Gộp tin trùng (agent/dedupe.py): lấy rộng DEDUPE_FETCH ứng viên, gộp, giữ RERANK_POOL. Env CV2JOB_DEDUPE=0 để tắt.
DEDUPE_FETCH = 20
_MAX_CV_QUERY_CHARS = 2000
_MAX_JOB_CHARS_FOR_LLM = 1200
_DEMOTE_LEVELS = {"high", "critical"}


def _add_tokens(total: Dict[str, int] | None, *parts: Dict[str, int] | None) -> Dict[str, int]:
    """Cộng dồn token LLM (Ollama prompt_eval_count / eval_count) qua các node. Job đã có kỹ năng trong DB
    không gọi LLM -> đóng góp 0."""
    out = {"prompt_tokens": 0, "completion_tokens": 0, **(total or {})}
    for p in parts:
        for k, v in (p or {}).items():
            out[k] = out.get(k, 0) + int(v)
    return out


# --------------------------------------------------------------------------
# 1. Parse CV
# --------------------------------------------------------------------------
def parse_cv_node(state: AgentState) -> Dict:
    print("[CV->Job 1] Parsing CV...")
    from parsers.cv_parser import parse_cv
    from parsers.cv_validate import CVRejected

    try:
        if state.get("cv_file"):
            res = parse_cv(state["cv_file"], validate=True)
        elif state.get("cv_raw_text"):
            res = parse_cv(state["cv_raw_text"], is_text=True)
        else:
            return {"parsed_cv": {}, "execution_logs": _log(state, "Không có cv_file / cv_raw_text")}
    except CVRejected:
        raise  # file nộp nhầm / trống: dừng lượt chạy, web hiện thông báo theo mã lỗi
    except Exception as e:
        if state.get("cv_file"):
            raise CVRejected("unreadable") from e
        return {"parsed_cv": {}, "execution_logs": _log(state, f"cv_parser lỗi: {type(e).__name__}: {e}")}
    integ = res["integrity"]
    from parsers.cv_consistency import check_consistency
    from parsers.cv_schema import validate_cv_fields

    res["fields"], cv_issues = validate_cv_fields(res["fields"])
    inconsistent = check_consistency(res["text"], res["fields"], ocr=res["source"] == "ocr")
    integ["findings"] = (integ.get("findings") or []) + inconsistent  # chỉ gắn cờ, không đổi level / điểm
    integ["cv_issues"] = cv_issues
    return {"parsed_cv": res["fields"], "cv_clean_text": res["text"], "cv_integrity": {"input_cv": integ},
            "token_usage": _add_tokens(state.get("token_usage"), res.get("tokens")),
            "cv_meta": {"source": res["source"], "method": res["method"], "years_source": res.get("years_source"),
                        "llm_error": res.get("llm_error")},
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


def profile_query(parsed_cv: Dict[str, Any]) -> str:
    """Truy vấn dự phòng của agent: hồ sơ đã chuẩn hoá (có thể người dùng đã sửa) thay cho text CV thô."""
    parts = [parsed_cv.get("title") or "", ", ".join(parsed_cv.get("skills") or []), parsed_cv.get("education") or ""]
    return ". ".join(p for p in parts if p)


def retrieve_jobs_node(state: AgentState) -> Dict:
    """Tìm job theo retrieve_strategy ("cv_text" mặc định | "profile" do agent đổi khi khớp kém) và đánh giá kết quả:
    retrieve_status = ok | weak (cosine top-1 < controller.WEAK_SIM) | empty | error (lỗi DB) -> controller quyết định."""
    print("[CV->Job 2] Retrieving jobs...")
    import os

    from agent.controller import WEAK_SIM

    k = int(state.get("top_k") or DEFAULT_TOP_K)
    strategy = state.get("retrieve_strategy") or "cv_text"
    cv = state.get("parsed_cv") or {}
    query = profile_query(cv) if strategy == "profile" else build_job_query(cv, state.get("cv_clean_text", ""))
    attempts = int(state.get("retrieve_attempts") or 0) + 1
    if not query:
        return {"retrieved_jobs": [], "retrieve_status": "empty", "retrieve_attempts": attempts,
                "execution_logs": _log(state, "CV rỗng — bỏ qua truy xuất")}
    pool = max(RERANK_POOL, 2 * k)
    dedupe = os.getenv("CV2JOB_DEDUPE", "1") != "0"
    fetch = max(DEDUPE_FETCH, pool) if dedupe else pool
    backend = os.getenv("SEARCH_BACKEND", "qdrant")
    jobs = None
    qdrant_err = ""
    if backend == "qdrant":
        try:
            from agent.explain import cv_phrases, remember_vectors
            from qdrant_jobs import search_and_embed

            # cụm CV cho rank_jobs encode luôn trong lời gọi tìm kiếm (1 lần nạp bge-m3 thay vì 2)
            phrases = cv_phrases(cv)
            jobs, vecs = search_and_embed(query, k=fetch, filters=state.get("filters"), texts=phrases)
            if vecs is not None:
                remember_vectors(phrases, vecs)
        except Exception as e:  # Qdrant tắt / chưa nạp -> vẫn tìm được bằng pgvector
            print(f"[CV->Job 2] Qdrant lỗi ({type(e).__name__}: {e}) -> pgvector")
            qdrant_err = f"Qdrant/retrieval: {type(e).__name__}: {str(e)[:160]}"
            backend = "pgvector (Qdrant lỗi)"
    try:
        if jobs is None:
            from search import weighted_hybrid_search_top_k

            from job_sections import META_FILTER_KEYS, extract_metadata, meta_matches

            f = state.get("filters") or {}
            if any(f.get(key) for key in META_FILTER_KEYS):
                # Postgres không có cột metadata (chỉ payload Qdrant có): lấy rộng hơn, tính metadata tại chỗ rồi lọc
                jobs = [j for j in weighted_hybrid_search_top_k(query, k=5 * fetch, raise_errors=True, filters=f)
                        if meta_matches(extract_metadata(j.get("title") or "", j.get("description") or ""), f)][:fetch]
            else:
                jobs = weighted_hybrid_search_top_k(query, k=fetch, raise_errors=True, filters=f)
    except Exception as e:
        err = f"pgvector: {type(e).__name__}: {str(e)[:160]}" + (f"; {qdrant_err}" if qdrant_err else "")
        return {"retrieved_jobs": [], "retrieve_status": "error", "retrieve_attempts": attempts,
                "retrieve_error": err, "execution_logs": _log(state, f"search.py lỗi ({strategy}): {err}")}
    sims = [j["semantic_sim"] for j in jobs if j.get("semantic_sim") is not None]
    top_sim = max(sims) if sims else 0.0
    status = "empty" if not jobs else ("weak" if top_sim < WEAK_SIM else "ok")
    msg = f"Retrieved {len(jobs)} job ({strategy}, {backend}, top-1 cosine {top_sim:.3f}, {status})"
    if dedupe and jobs:
        from agent.dedupe import dedupe_jobs

        n = len(jobs)
        jobs = dedupe_jobs(jobs)[:pool]
        msg += f"; gộp tin trùng {n} -> {len(jobs)}"
    prev = state.get("retrieved_jobs") or []
    if status != "ok" and prev and state.get("retrieve_top_sim", 0) >= top_sim:
        jobs, msg = prev, msg + "; giữ kết quả lần trước (tốt hơn)"  # đổi truy vấn không cải thiện -> không thay
    return {"retrieved_jobs": jobs, "retrieve_status": status, "retrieve_attempts": attempts,
            "retrieve_top_sim": max(top_sim, float(state.get("retrieve_top_sim") or 0)), "execution_logs": _log(state, msg)}


def prefetch(state: AgentState, jobs_ready=None) -> None:
    """Chạy nền trong lúc người dùng kiểm tra hồ sơ (web/runs.py), với hồ sơ máy đọc: tìm job (Qdrant; encode query
    nằm trong lru_cache / Redis), trích kỹ năng job cho pool và cho hướng cấp tiếp theo. Kỹ năng job cache theo job_id
    nên người dùng sửa hồ sơ thì rank_jobs / career_advice vẫn dùng lại được, chỉ phần so khớp chạy lại (nhanh).
    jobs_ready (threading.Event): set khi xong phần retrieve/rank cần, trước phần hướng cấp tiếp theo."""
    import os

    from agent.career import current_level, next_level, next_paths
    from agent.explain import cv_phrases, explain_jobs, remember_vectors
    from qdrant_jobs import search_and_embed

    cv, text = state.get("parsed_cv") or {}, state.get("cv_clean_text", "")
    query = build_job_query(cv, text)
    if not query or os.getenv("SEARCH_BACKEND", "qdrant") != "qdrant":
        return
    k = int(state.get("top_k") or DEFAULT_TOP_K)
    pool = max(RERANK_POOL, 2 * k)
    dedupe = os.getenv("CV2JOB_DEDUPE", "1") != "0"
    # cùng tham số với retrieve_jobs_node -> cùng khoá cache
    phrases = cv_phrases(cv)
    jobs, vecs = search_and_embed(query, k=max(DEDUPE_FETCH, pool) if dedupe else pool, filters=state.get("filters"),
                                  texts=phrases)
    if vecs is not None:
        remember_vectors(phrases, vecs)
    if dedupe and jobs:
        from agent.dedupe import dedupe_jobs

        jobs = dedupe_jobs(jobs)
    jobs = jobs[:pool]
    explain_jobs(jobs, cv, text, verbalize=False)
    if jobs_ready:
        jobs_ready.set()  # phần của retrieve/rank xong; phần dưới chỉ career_advice cần
    nxt = next_level(current_level(cv.get("years_experience"), [], cv.get("title")))
    if nxt:
        # shortcut: loại trừ theo top-k hybrid (chưa rerank) -> có thể lệch 1–2 hướng so với lượt thật, các hướng đó gọi LLM lại
        next_paths(query, nxt, cv, text, [j["title"] for j in jobs[:k]], filters=state.get("filters"))


# --------------------------------------------------------------------------
# 3. Rank
# --------------------------------------------------------------------------
def rank_jobs_node(state: AgentState) -> Dict:
    """Rerank đa yếu tố (agent/rerank.py) trên ứng viên từ search rồi giữ top_k. Kỹ năng job trích ở đây được gắn vào
    job (khoá "_explain") để explain_jobs dùng lại, không gọi LLM lần nữa. Yếu tố nào lỗi thì bỏ yếu tố đó;
    lỗi hết thì giữ thứ tự hybrid."""
    print("[CV->Job 3] Reranking jobs...")
    import time

    import numpy as np

    from agent.explain import explain_jobs
    from agent.rerank import combine, exp_fit, seniority_penalty

    k = int(state.get("top_k") or DEFAULT_TOP_K)
    cv = state.get("parsed_cv") or {}
    cv_text = state.get("cv_clean_text", "")
    jobs = sorted(state.get("retrieved_jobs") or [], key=lambda j: -j.get("hybrid_score", 0.0))
    level = ((state.get("cv_integrity") or {}).get("input_cv") or {}).get("level", "unchecked")
    notes, feats = [], {}
    tokens = state.get("token_usage")
    timing = []
    if jobs:
        try:
            t0 = time.perf_counter()
            exp = explain_jobs(jobs, cv, cv_text, verbalize=False)
            n_llm = sum(r["tokens"]["completion_tokens"] > 0 for r in exp)
            timing.append(f"kỹ năng {time.perf_counter() - t0:.1f}s ({n_llm}/{len(jobs)} job gọi LLM)")
            for j, r in zip(jobs, exp):
                j["_explain"] = r
            # token trích kỹ năng tính cho CẢ pool (kể cả job bị loại khỏi top_k), một lần ở đây
            tokens = _add_tokens(tokens, *(r["tokens"] for r in exp))
            # độ phủ trên danh sách yêu cầu ĐẦY ĐỦ — cấu hình đã đo; ngưỡng 0,72 chọn bằng nhãn fit (explain._rank_cov)
            cov = [r["skill_cov"] for r in exp]
            feats["hybrid"] = np.arange(len(jobs), 0, -1, dtype=float)  # thứ hạng search, = eval_rerank.cv_matrix
            feats["skill"] = np.array(cov)
            feats["exp"] = np.array([exp_fit(cv.get("years_experience"), j.get("experience")) for j in jobs])
        except Exception as e:
            notes.append(f"bỏ yếu tố kỹ năng/cấp độ ({type(e).__name__}: {e})")
    if feats:
        pen = [seniority_penalty(j.get("title", ""), j.get("experience", ""), cv.get("years_experience")) for j in jobs]
        score = combine(feats) - np.array([p for p, _ in pen], dtype=float)
        order = np.argsort(-score, kind="stable")
        for i in range(len(jobs)):
            jobs[i]["rerank_score"] = float(score[i])
            jobs[i]["seniority_mismatch"], jobs[i]["seniority_penalty"] = pen[i][1], pen[i][0]
            for name, v in feats.items():
                jobs[i][f"rerank_{name}"] = float(v[i])
        jobs = [jobs[i] for i in order]
        msg = f"Reranked {len(order)} job (rerank: {', '.join(feats)}, seniority penalty) -> top-{k}"
    else:
        msg = f"Rerank lỗi hết — giữ thứ tự hybrid, top-{k}"
    if timing:
        msg += f" [{', '.join(timing)}]"
    if notes:
        msg += "; " + "; ".join(notes)
    if level in _DEMOTE_LEVELS:
        msg += f"; CV bị cv_guard đánh giá {level} — kết quả cần người duyệt"
    return {"ranked_jobs": jobs[:k], "token_usage": _add_tokens(tokens), "execution_logs": _log(state, msg)}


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
    from parsers.jd_parser import LLM_TIMEOUT_SECONDS, LOCAL_LLM_MODEL, _extract_json
    from security.cv_guard import UNTRUSTED_NOTICE

    from llm_client import generate

    body = generate({
        "model": LOCAL_LLM_MODEL, "stream": False, "format": "json", "options": {"temperature": 0, "num_ctx": 4096},
        "prompt": _EXPLAIN_PROMPT.format(notice=UNTRUSTED_NOTICE, cv=cv_block, matched=", ".join(matched) or "none",
                                         title=job["title"], company=job.get("company", ""),
                                         description=(job.get("description") or "")[:_MAX_JOB_CHARS_FOR_LLM])},
        LLM_TIMEOUT_SECONDS)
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
    """agent/explain.py: LLM (mặc định qwen2.5:3b, env CV2JOB_LLM) trích kỹ năng job (cache theo job_id),
    code so khớp với CV (nguyên văn / bge-m3) -> khớp & thiếu không thể mâu thuẫn; lý do = câu mẫu từ bằng chứng
    hoặc LLM diễn đạt nếu CV2JOB_VERBALIZE=1. So sánh với cách cũ (E0, các hàm ở trên): agent/Eval/eval_explain.py."""
    print("[CV->Job 4] Explaining recommendations...")
    from agent.explain import DEFAULT_MODEL, explain_jobs

    cv = state.get("parsed_cv") or {}
    tokens = _add_tokens(state.get("token_usage"))
    level = ((state.get("cv_integrity") or {}).get("input_cv") or {}).get("level", "unchecked")
    jobs = state.get("ranked_jobs") or []
    import os

    verbalize = os.getenv("CV2JOB_VERBALIZE", "0") == "1"
    if jobs and not verbalize and all("_explain" in j for j in jobs):
        results = [j["_explain"] for j in jobs]  # rank_jobs đã trích kỹ năng + so khớp (token đã tính ở đó)
    else:
        results = explain_jobs(jobs, cv, state.get("cv_clean_text", ""))
        tokens = _add_tokens(tokens, *(r["tokens"] for r in results))

    report = []
    for j, r in zip(jobs, results):
        reason = r["reason"] + (f" (CẢNH BÁO cv_guard: CV mức {level})" if level in _DEMOTE_LEVELS else "")
        report.append({"id": j["job_id"], "name": j["title"], "company": j.get("company"),
                       "experience_level": j.get("experience"), "score": round(j.get("hybrid_score", 0.0), 4),
                       "rerank_score": round(j.get("rerank_score", 0.0), 4), "job_skills": r["job_skills"], "matched_skills": r["matched_skills"],
                       "match_evidence": r["match_evidence"], "similar_skills": r["similar_skills"], "missing_skills": r["missing_skills"], "reason": reason,
                       "n_similar": len(j.get("duplicates") or [])})
    n_fb = sum(r["method"] != "llm" for r in results)
    return {"final_ranking_report": report, "token_usage": tokens,
            "execution_logs": _log(state, f"Explained {len(report)} job (model={DEFAULT_MODEL}, {n_fb} fallback)")}


# --------------------------------------------------------------------------
# 5. Career advice
# --------------------------------------------------------------------------
def career_advice_node(state: AgentState) -> Dict:
    """agent/career.py — gợi ý do code chọn từ dữ kiện đã kiểm (không để LLM tự nghĩ kỹ năng / chức danh)."""
    print("[CV->Job 5] Career advice...")
    import time

    from agent.career import current_level, next_level, next_paths, skill_gaps

    report = state.get("final_ranking_report") or []
    cv = state.get("parsed_cv") or {}
    tokens = _add_tokens(state.get("token_usage"))
    advice: Dict[str, Any] = {"skill_gaps": [], "current_level": None, "next_level": None, "paths": []}
    notes, t0 = [], time.perf_counter()
    try:
        advice["skill_gaps"] = skill_gaps(report)
    except Exception as e:
        notes.append(f"skill_gaps lỗi ({type(e).__name__}: {e})")
    try:
        cur = current_level(cv.get("years_experience"), report, cv.get("title"))
        nxt = next_level(cur)
        advice.update(current_level=cur, next_level=nxt)
        query = build_job_query(cv, state.get("cv_clean_text", ""))
        if nxt and query:
            res = next_paths(query, nxt, cv, state.get("cv_clean_text", ""), [r["name"] for r in report],
                             filters=state.get("filters"))
            advice["paths"] = res["paths"]
            tokens = _add_tokens(tokens, res["tokens"])
    except Exception as e:
        notes.append(f"next_paths lỗi ({type(e).__name__}: {e})")
    from agent.hr_reasoning import career_facts

    advice["facts"] = career_facts(cv, advice, report)  # cho LLM viết lời tư vấn khi web đã hiện danh sách việc
    msg = (f"Career advice: {len(advice['skill_gaps'])} kỹ năng nên học, {len(advice['paths'])} hướng "
           f"{advice['current_level']} -> {advice['next_level']} [{time.perf_counter() - t0:.1f}s]")
    if notes:
        msg += "; " + "; ".join(notes)
    return {"career_advice": advice, "token_usage": tokens, "execution_logs": _log(state, msg)}
