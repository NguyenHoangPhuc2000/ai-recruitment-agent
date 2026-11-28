"""
controller.py
--------------
Bộ điều khiển của Agent CV -> Job: các nhánh điều kiện + vòng tự sửa (LangGraph conditional edges, interrupt).
Quyết định bằng LUẬT trên dữ kiện đo được, không để LLM chọn bước (Qwen 3B tự gọi công cụ không ổn định; agent chỉ
dùng 1 LLM lõi cho các bước trích xuất). Mỗi quyết định ghi vào state["agent_decisions"] -> admin đếm được.

Điểm quyết định (đều dựa trên lỗi đã gặp khi chạy thật):
  sau parse_cv      : LLM lỗi (rơi về rule-based, Ollama 500 khi thiếu RAM) hoặc thiếu cả chức danh lẫn kỹ năng
                      -> reparse_cv (tối đa 1 lần; PDF ít chữ -> ép OCR).
  review_profile    : web bật human_review -> interrupt chờ người dùng sửa hồ sơ (LangGraph checkpointer).
  sau retrieve_jobs : lỗi DB (statement_timeout khi cache lạnh) -> thử lại 1 lần;
                      0 job hoặc cosine top-1 < WEAK_SIM -> đổi sang truy vấn hồ sơ (chức danh + kỹ năng + học vấn).
                      WEAK_SIM = 0,60: 24 CV bình thường top-1 >= 0,656, CV gần như rỗng 0,52–0,55 (đo 2026-10-13).
  verify_explanations: bỏ mục "còn thiếu" không có từ nào trong JD (chống LLM bịa), trích lại job mà LLM lỗi.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from agent.state import AgentState

WEAK_SIM = 0.60
MAX_PARSE_RETRY = 1
MAX_RETRIEVE_ATTEMPTS = 3   # lần đầu + tối đa 2 lần sửa (thử lại DB / đổi truy vấn)


def decide(state: AgentState, node: str, action: str, reason: str) -> List[Dict[str, Any]]:
    return (state.get("agent_decisions") or []) + [{"node": node, "action": action, "reason": reason,
                                                     "t": round(time.time(), 1)}]


# --------------------------------------------------------------------------
# Sau parse_cv
# --------------------------------------------------------------------------
def profile_problem(state: AgentState) -> str:
    cv = state.get("parsed_cv") or {}
    meta = state.get("cv_meta") or {}
    if meta.get("method") == "fallback":
        err = meta.get("llm_error")
        return "LLM đọc CV lỗi, đang dùng rule-based" + (f" ({err})" if err else "")
    if not cv.get("title") and not cv.get("skills"):
        return "thiếu cả chức danh lẫn kỹ năng"
    return ""


def route_after_parse(state: AgentState) -> str:
    if profile_problem(state) and int(state.get("parse_attempts") or 0) < MAX_PARSE_RETRY:
        return "reparse_cv"
    return "review_profile"


def reparse_cv_node(state: AgentState) -> Dict:
    """Đọc lại CV 1 lần. Lỗi LLM thường là tạm thời (Ollama 500 / timeout); PDF có rất ít chữ ở text layer thì
    nhiều khả năng là bản scan -> ép OCR."""
    from agent.nodes import _log
    from parsers.cv_parser import parse_cv

    reason = profile_problem(state)
    meta = state.get("cv_meta") or {}
    text = state.get("cv_clean_text") or ""
    force_ocr = bool(state.get("cv_file")) and meta.get("source") == "text_layer" and len(text.strip()) < 300
    try:
        if state.get("cv_file"):
            res = parse_cv(state["cv_file"], force_ocr=force_ocr) if force_ocr else parse_cv(state["cv_file"])
        else:
            res = parse_cv(state.get("cv_raw_text") or text, is_text=True)
    except Exception as e:
        return {"parse_attempts": int(state.get("parse_attempts") or 0) + 1,
                "agent_decisions": decide(state, "parse_cv", "reparse_failed", f"{reason}; đọc lại lỗi {type(e).__name__}"),
                "execution_logs": _log(state, f"Đọc lại CV lỗi ({type(e).__name__}: {e})")}
    better = res["method"] != "fallback" or not (state.get("parsed_cv") or {}).get("skills")
    out: Dict[str, Any] = {"parse_attempts": int(state.get("parse_attempts") or 0) + 1}
    if better:
        out.update(parsed_cv=res["fields"], cv_clean_text=res["text"],
                   cv_meta={**meta, "source": res["source"], "method": res["method"], "years_source": res.get("years_source")})
    action = "reparse_ocr" if force_ocr else "reparse"
    out["agent_decisions"] = decide(state, "parse_cv", action,
                                    f"{reason} -> đọc lại: method={res['method']}" + ("" if better else " (giữ bản cũ)"))
    out["execution_logs"] = _log(state, f"Agent đọc lại CV ({reason}): method={res['method']}, source={res['source']}")
    return out


# --------------------------------------------------------------------------
# Người dùng kiểm tra hồ sơ (human-in-the-loop) — interrupt của LangGraph
# --------------------------------------------------------------------------
EDITABLE = ("title", "years_experience", "education", "skills")


def review_profile_node(state: AgentState) -> Dict:
    """human_review=True: dừng graph (interrupt) gửi hồ sơ máy đọc cho web, nhận bản đã sửa khi resume
    (Command(resume={...}); {} = giữ nguyên). human_review=False (CLI, eval): đi tiếp."""
    if not state.get("human_review"):
        return {}
    from langgraph.types import interrupt

    from agent.nodes import _log

    cv = state.get("parsed_cv") or {}
    t0 = time.time()
    edits = interrupt({"cv": {k: cv.get(k) for k in ("name",) + EDITABLE}, "cv_meta": state.get("cv_meta") or {},
                       "decisions": state.get("agent_decisions") or []}) or {}
    original = {k: cv.get(k) for k in ("name", "email", "phone") + EDITABLE}  # đủ trường để làm nhãn SFT
    new_cv = {**cv, **{k: v for k, v in edits.items() if k in EDITABLE}}
    changed = [k for k in EDITABLE if k in edits and edits[k] != original.get(k)]
    meta = dict(state.get("cv_meta") or {})
    if "years_experience" in changed:
        meta["years_source"] = "user"
    review = {"original": original, "edited": {k: new_cv.get(k) for k in ("name", "email", "phone") + EDITABLE},
              "changed": changed,
              "seconds": round(float(edits.get("_seconds", time.time() - t0)), 1) if isinstance(edits, dict) else None}
    return {"parsed_cv": new_cv, "cv_meta": meta, "review": review,
            "feedback_consent": bool(edits.get("allow_training")) if isinstance(edits, dict) else False,
            "execution_logs": _log(state, "Người dùng kiểm tra hồ sơ: " + (f"sửa {', '.join(changed)}" if changed else "giữ nguyên"))}


def record_feedback_node(state: AgentState) -> Dict:
    """Lưu bản máy đọc / bản người dùng sửa (agent/feedback.py) — chỉ khi có bước người dùng kiểm tra. Lỗi DB không
    chặn lượt gợi ý."""
    if not state.get("review") or state.get("persist") is False:
        return {}
    from agent.feedback import record
    from agent.nodes import _log

    try:
        s = record(state)
    except Exception as e:
        return {"execution_logs": _log(state, f"Không lưu được phản hồi ({type(e).__name__}: {e})")}
    msg = (f"Lưu phản hồi #{s['id']} ({'có' if s['consent'] else 'không'} đồng ý dùng CV): parser bỏ sót "
           f"{s['parser_missed']}, bịa {s['parser_invented']} kỹ năng; {s['user_claims']} kỹ năng người dùng tự khai")
    return {"execution_logs": _log(state, msg)}


# --------------------------------------------------------------------------
# Sau retrieve_jobs
# --------------------------------------------------------------------------
def route_after_retrieve(state: AgentState) -> str:
    """ok -> rank. Lỗi DB -> thử lại (tối đa MAX_RETRIEVE_ATTEMPTS lần). 0 job / khớp kém -> đổi sang truy vấn hồ sơ
    MỘT lần (nếu có hồ sơ). Hết cách -> đi tiếp với kết quả đang có (accept_result ghi lý do)."""
    status = state.get("retrieve_status") or "ok"
    attempts = int(state.get("retrieve_attempts") or 0)
    cv = state.get("parsed_cv") or {}
    can_switch = (state.get("retrieve_strategy") or "cv_text") == "cv_text" and bool(cv.get("title") or cv.get("skills"))
    if attempts < MAX_RETRIEVE_ATTEMPTS and (status == "error" or (status in ("weak", "empty") and can_switch)):
        return "adjust_retrieval"
    return "accept_result" if status != "ok" else "rank_jobs"


def accept_result_node(state: AgentState) -> Dict:
    """Không còn cách tìm khác: đi tiếp với kết quả hiện có và ghi lại vì sao (web/admin hiển thị cảnh báo)."""
    n = len(state.get("retrieved_jobs") or [])
    return {"agent_decisions": decide(state, "retrieve_jobs", "accept_result",
                                      f"{state.get('retrieve_status')} sau {state.get('retrieve_attempts')} lần tìm, "
                                      f"top-1 cosine {float(state.get('retrieve_top_sim') or 0):.2f}; dùng {n} job đang có"
                                      + (f" [{state['retrieve_error']}]" if state.get("retrieve_error") else ""))}


def route_after_accept(state: AgentState) -> str:
    return "rank_jobs" if state.get("retrieved_jobs") else "explain_jobs"


def adjust_retrieval_node(state: AgentState) -> Dict:
    """Chọn cách tìm lại: lỗi DB -> giữ truy vấn (cache Postgres vừa được nạp, lần 2 thường kịp);
    0 job / khớp kém -> truy vấn hồ sơ đã chuẩn hoá (chức danh + kỹ năng + học vấn, có thể người dùng đã sửa)."""
    status = state.get("retrieve_status")
    strategy = state.get("retrieve_strategy") or "cv_text"
    cv = state.get("parsed_cv") or {}
    has_profile = bool(cv.get("title") or cv.get("skills"))
    if status == "error":
        new, why = strategy, "lỗi DB (vd statement_timeout khi cache lạnh) -> thử lại cùng truy vấn" + (
            f" [{state['retrieve_error']}]" if state.get("retrieve_error") else "")
    elif strategy == "cv_text" and has_profile:
        sim = state.get("retrieve_top_sim")
        new, why = "profile", (f"{'0 job' if status == 'empty' else f'khớp kém (top-1 {sim:.2f} < {WEAK_SIM})'}"
                               " -> tìm bằng hồ sơ: chức danh + kỹ năng + học vấn")
    else:  # route_after_retrieve chỉ gửi tới đây khi còn cách khác
        new, why = strategy, f"{status} -> thử lại"
    return {"retrieve_strategy": new, "agent_decisions": decide(state, "retrieve_jobs", f"retry:{new}", why)}


# --------------------------------------------------------------------------
# Sau explain_jobs: tự kiểm giải thích
# --------------------------------------------------------------------------
def verify_explanations_node(state: AgentState) -> Dict:
    """Bỏ mục "còn thiếu" không có từ nội dung nào trong tiêu đề + mô tả job (LLM bịa); job không trích được yêu
    cầu (LLM lỗi lúc rank) thì trích lại 1 lần. Ghi số mục bị bỏ vào agent_decisions."""
    from agent.Eval.eval_explain import grounded
    from agent.explain import explain_jobs
    from agent.nodes import _log

    report = [dict(r) for r in state.get("final_ranking_report") or []]
    jobs = {str(j["job_id"]): j for j in state.get("ranked_jobs") or []}
    decisions = state.get("agent_decisions") or []
    # 1) job không có yêu cầu nào -> trích lại
    empty = [jobs[str(r["id"])] for r in report if not r.get("job_skills") and str(r["id"]) in jobs]
    if empty:
        redo = {str(j["job_id"]): x for j, x in zip(empty, explain_jobs(empty, state.get("parsed_cv") or {},
                                                                           state.get("cv_clean_text", ""), verbalize=False))}
        fixed = 0
        for r in report:
            x = redo.get(str(r["id"]))
            if x and x["job_skills"]:
                r.update(job_skills=x["job_skills"], matched_skills=x["matched_skills"], match_evidence=x["match_evidence"], similar_skills=x["similar_skills"],
                         missing_skills=x["missing_skills"], reason=x["reason"])
                fixed += 1
        decisions = decisions + [{"node": "explain_jobs", "action": "re_extract",
                                  "reason": f"{len(empty)} job không trích được yêu cầu -> trích lại, sửa được {fixed}",
                                  "t": round(time.time(), 1)}]
    # 2) mục "còn thiếu" phải có căn cứ trong JD
    dropped = 0
    for r in report:
        j = jobs.get(str(r["id"]))
        if not j:
            continue
        text = f"{j.get('title', '')} {j.get('description', '')}"
        keep = [s for s in r.get("missing_skills") or [] if grounded(s, text)]
        dropped += len(r.get("missing_skills") or []) - len(keep)
        r["missing_skills"] = keep
    # Dữ kiện cho LLM viết giải thích THEO YÊU CẦU (web gọi khi người dùng mở "Xem bằng chứng"; agent/hr_reasoning.py)
    from agent.hr_reasoning import explain_facts

    cv = state.get("parsed_cv") or {}
    for r in report:
        j = jobs.get(str(r["id"])) or {"title": r.get("name"), "experience": r.get("experience_level")}
        r["hr_facts"] = explain_facts(cv, j, r.get("match_evidence") or [], r.get("missing_skills") or [], r.get("similar_skills") or [])
    if dropped:
        decisions = decisions + [{"node": "explain_jobs", "action": "drop_ungrounded",
                                  "reason": f"bỏ {dropped} mục 'còn thiếu' không có căn cứ trong JD", "t": round(time.time(), 1)}]
    return {"final_ranking_report": report, "agent_decisions": decisions,
            "execution_logs": _log(state, f"Tự kiểm giải thích: trích lại {len(empty)} job, bỏ {dropped} mục không có căn cứ")}
