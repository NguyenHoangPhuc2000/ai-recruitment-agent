"""
sessions.py
------------
Phiên tuyển dụng: một vị trí đang tuyển (tên + JD tuỳ chọn) gom các lượt chạy CV (đơn lẻ hoặc lô) nộp cho vị trí đó,
để HR xem lại lịch sử upload theo từng đợt thay vì một danh sách lượt rời rạc. Lưu logs/web_runs/session_<id>.json
(cùng thư mục với lượt và lô, nên sống qua khởi động lại server).

rank(): xếp hạng các CV đã xong của phiên theo JD của phiên (độ phủ kỹ năng JD, cùng SkillMatcher với phần giải thích;
hai CV bằng điểm thì xếp theo cosine bge-m3 giữa toàn văn CV và JD, lưu trong session_fit["sim"]).
Ba mức cho mỗi kỹ năng JD: "matched" (thấy chữ trong CV), "similar" (chỉ gần nghĩa với một cụm của CV, nửa điểm), "not_seen".
Toàn văn CV không được lưu: match_run() so kỹ năng JD với toàn văn ngay khi lượt xong và chỉ lưu kết quả so ("session_fit"
trong lượt). JD sửa / mới có sau khi lượt xong: rank() so lại với toàn văn còn trong bộ nhớ (runs.refit); server đã khởi động
lại thì không còn text, lượt đó chỉ so kỹ năng + chức danh + học vấn đã parse;
số năm kinh nghiệm chỉ hiển thị, không vào điểm; một lượt thuộc nhiều nhất một phiên; xoá phiên không xoá các lượt CV.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from web import runs

_lock = threading.Lock()
_rank_cache: Dict[str, Any] = {}  # sid -> (các lượt đã xong, kết quả rank())
_jd_vec: Dict[tuple, Any] = {}  # (sid, hash JD) -> vector bge-m3 của JD: encode một lần cho mỗi JD, không phải mỗi CV
_SIM_CHARS = 2000  # như truy vấn tìm job (2.000 ký tự đầu của CV); bge-m3 tự cắt ở 1.024 token


def sim_text(title: str, text: str) -> str:
    """Đoạn văn đem encode để so CV với JD (dùng chung với agent/Eval/eval_session_ranking.py)."""
    return f"{title}\n{text}".strip()[:_SIM_CHARS]


def _similarity(s: Dict[str, Any], cv_text: str) -> Optional[float]:
    """Cosine bge-m3 giữa toàn văn CV và JD của phiên: tiêu chí PHỤ khi hai CV bằng điểm kỹ năng (rank()). Không có text CV
    hoặc encode lỗi -> None (xếp hạng vẫn chạy, chỉ không phá được hoà)."""
    if not (cv_text or "").strip():
        return None
    try:
        import numpy as np

        from agent.explain import _ensure_paths

        _ensure_paths()
        from embedding import encode_documents

        key = (s["id"], hash((s["jd_title"], s["jd_text"])))
        with _lock:
            jd = _jd_vec.get(key)
        if jd is None:
            jd = np.asarray(encode_documents([sim_text(s["jd_title"], s["jd_text"])])[0], dtype=np.float32)
            with _lock:
                _jd_vec[key] = jd
        cv = np.asarray(encode_documents([sim_text("", cv_text)])[0], dtype=np.float32)
        return float(np.dot(jd, cv))  # encode_documents đã chuẩn hoá -> tích vô hướng = cosine
    except Exception as e:
        print(f"[sessions] không tính được độ giống CV-JD ({type(e).__name__}: {e})")
        return None


def _path(sid: str):
    return runs.RUN_DIR / f"session_{sid}.json"


def _load(sid: str) -> Optional[Dict[str, Any]]:
    p = _path(sid)
    return json.loads(p.read_text(encoding="utf-8")) if sid.isalnum() and p.exists() else None


def create(name: str, jd_title: str = "", jd_text: str = "") -> str:
    sid = uuid.uuid4().hex[:12]
    runs.RUN_DIR.mkdir(parents=True, exist_ok=True)
    _path(sid).write_text(json.dumps({"id": sid, "name": name.strip(), "jd_title": jd_title.strip(), "jd_text": jd_text.strip(),
                                      "created_at": time.time(), "runs": []}, ensure_ascii=False), encoding="utf-8")
    return sid


def update(sid: str, edits: Dict[str, str]) -> bool:
    """Sửa name / jd_title / jd_text (chỉ khoá được gửi). Đổi JD thì bỏ kỹ năng đã trích để lần xếp hạng sau trích lại."""
    with _lock:
        s = _load(sid)
        if s is None:
            return False
        new = {k: v.strip() for k, v in edits.items() if k in ("name", "jd_title", "jd_text")}
        if any(s[k] != v for k, v in new.items() if k != "name"):
            s.pop("jd", None)
        s.update(new)
        _path(sid).write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    _rank_cache.pop(sid, None)
    return True


def delete(sid: str) -> bool:
    """Xoá phiên; các lượt CV của phiên vẫn giữ (xem lại được bằng ?run=<id>)."""
    with _lock:
        if _load(sid) is None:
            return False
        _path(sid).unlink()
    _rank_cache.pop(sid, None)
    return True


def exists(sid: str) -> bool:
    return _load(sid) is not None


def add_runs(sid: str, run_ids: List[str]) -> None:
    """Gắn lượt vào phiên (ghi cả vào bản ghi lượt đang chạy để file lượt có trường 'session')."""
    with _lock:
        s = _load(sid)
        if s is None:
            return
        s["runs"] += [r for r in run_ids if r not in s["runs"]]
        _path(sid).write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    for rid in run_ids:
        if rid in runs._runs:
            runs._runs[rid]["session"] = sid


def add_batch(sid: str, batch_id: str) -> None:
    b = json.loads((runs.RUN_DIR / f"batch_{batch_id}.json").read_text(encoding="utf-8"))
    add_runs(sid, b["runs"])


def get(sid: str) -> Optional[Dict[str, Any]]:
    s = _load(sid)
    if s is None:
        return None
    rows = []
    for rid in s["runs"]:
        run = runs.get(rid) or {"id": rid, "status": "error", "error": "Không còn dữ liệu lượt này"}
        res = run.get("result") or {}
        jobs = res.get("jobs") or []
        rows.append({"id": rid, "filename": run.get("filename"), "status": run["status"], "error": run.get("error"),
                     "error_code": run.get("error_code"), "session_fit": run.get("session_fit"), "batch": run.get("batch"), "created_at": run.get("created_at"), "cv": res.get("cv") or {},
                     "top_job": (jobs[0].get("name") if jobs else None),
                     "integrity_level": (res.get("integrity") or {}).get("level"),
                     "inconsistencies": (res.get("integrity") or {}).get("inconsistencies") or []})
    return {**s, "runs": rows}


def list_all() -> List[Dict[str, Any]]:
    out = []
    for p in runs.RUN_DIR.glob("session_*.json") if runs.RUN_DIR.exists() else []:
        s = json.loads(p.read_text(encoding="utf-8"))
        out.append({"id": s["id"], "name": s["name"], "jd_title": s["jd_title"], "created_at": s["created_at"],
                    "n_runs": len(s["runs"])})
    return sorted(out, key=lambda s: -s["created_at"])


def _jd_skills(s: Dict[str, Any]) -> List[str]:
    """Kỹ năng JD của phiên; gọi LLM một lần cho mỗi phiên (cùng bộ trích kỹ năng với tin tuyển dụng của agent) rồi lưu."""
    if not (s.get("jd") or {}).get("skills"):
        from agent.explain import extract_job_skills, filter_requirements, normalize_skills
        from parsers.jd_schema import validate_jd_fields

        skills = filter_requirements(normalize_skills(extract_job_skills({"title": s["jd_title"], "description": s["jd_text"]})[0]))
        skills = validate_jd_fields({"required_skills": skills})[0]["required_skills"]  # cùng schema với JD của agent: chuỗi, bỏ trùng, <= 60
        if not skills:
            raise ValueError("Không trích được kỹ năng nào từ JD (LLM lỗi hoặc JD quá ngắn); thử lại sau.")
        with _lock:
            s["jd"] = {"skills": skills}
            cur = _load(s["id"]) or s  # không ghi đè lượt vừa được gắn vào phiên trong lúc LLM chạy
            cur["jd"] = s["jd"]
            _path(s["id"]).write_text(json.dumps(cur, ensure_ascii=False), encoding="utf-8")
    return s["jd"]["skills"]


def match_run(sid: str, cv: Dict[str, Any], text: str) -> Optional[Dict[str, Any]]:
    """Gọi khi một lượt của phiên vừa xong, lúc toàn văn CV còn trong bộ nhớ: so kỹ năng JD với toàn văn (như phần giải
    thích từng job) và trả KẾT QUẢ so để lưu vào lượt. Không lưu text CV. None nếu phiên không có JD."""
    s = _load(sid)
    if s is None or not s["jd_text"]:
        return None
    from agent.explain import SkillMatcher, cv_phrases

    skills, ph = _jd_skills(s), cv_phrases(cv)
    m = _match(SkillMatcher(), skills, ph, text or "\n".join(ph))
    fit = {"skills": skills, "matched": [list(x) for x in m["matched"]], "missing": m["missing"]}
    sim = _similarity(s, text)
    if sim is not None:
        fit["sim"] = round(sim, 4)
    return fit


def _match(matcher, skills: List[str], phrases: List[str], text: str) -> Dict[str, Any]:
    """SkillMatcher.match, nhưng mục khớp nhờ so nghĩa ("≈ ...") mà toàn văn CV cũng có chữ (text_evidence) thì ghi bằng
    chứng chữ: matcher thử so nghĩa trước, còn rank() chỉ xếp "gần giống" cho mục KHÔNG có chữ nào trong CV."""
    from agent.explain import _at, text_evidence

    m = matcher.match(skills, phrases, text)
    m["matched"] = [(s, f"CV ghi{_at(t, text)}: {t}") if str(ev).startswith("≈") and (t := text_evidence(s, text)) else (s, ev)
                    for s, ev in m["matched"]]
    return m


def rank(sid: str) -> Optional[Dict[str, Any]]:
    """CV đã xong của phiên xếp theo độ phủ kỹ năng của JD phiên. None nếu không có phiên; ValueError nếu phiên không có JD."""
    s = _load(sid)
    if s is None:
        return None
    if not s["jd_text"]:
        raise ValueError("Phiên này chưa có JD để xếp hạng.")
    from agent.explain import SkillMatcher, cv_phrases

    skills, matcher, rows = _jd_skills(s), SkillMatcher(), []
    done = [r for r in get(sid)["runs"] if r["status"] == "done"]
    key = tuple(r["id"] for r in done)
    if _rank_cache.get(sid, (None, None))[0] == key:  # so nghĩa bằng bge-m3 tốn thời gian: không tính lại khi chưa có CV mới xong
        return _rank_cache[sid][1]
    for r in done:
        fit = r["session_fit"] or {}
        if fit.get("skills") != skills:  # JD sửa / mới có sau khi lượt xong: so lại nếu toàn văn CV còn trong bộ nhớ
            fit = runs.refit(r["id"]) or {}
        full = fit.get("skills") == skills  # đã so với toàn văn CV (match_run), đúng bộ kỹ năng JD hiện tại
        if full:
            m = fit
        else:  # server đã khởi động lại (không còn text CV) hoặc so lại lỗi: chỉ còn hồ sơ đã parse
            ph = cv_phrases(r["cv"])
            m = _match(matcher, skills, ph, "\n".join(ph))
        n = len(skills)
        # "≈ X (0,75)" = chỉ khớp nhờ so nghĩa bge-m3 với cụm X của CV: mức "gần giống", không gọi là "đã có" (đo 2026-11-10:
        # tới 10/60 kỹ năng cùng nghề khớp nhầm kiểu "Payroll processing" ≈ "Invoice processing"); tính nửa điểm
        similar = [[x[0], re.sub(r"^≈ | \(\d[.,]\d+\)$", "", x[1])] for x in m["matched"] if str(x[1]).startswith("≈")]
        matched = [x[0] for x in m["matched"] if not str(x[1]).startswith("≈")]
        rows.append({"id": r["id"], "filename": r["filename"], "cv": r["cv"], "integrity_level": r["integrity_level"],
                     "score": (len(matched) + 0.5 * len(similar)) / n if n else None, "matched": matched, "similar": similar,
                     "not_seen": m["missing"], "flags": r["inconsistencies"], "basis": "cv_text" if full else "parsed",
                     "sim": m.get("sim") if full else None})
    # điểm kỹ năng quyết định thứ hạng; CV bằng điểm xếp theo độ giống toàn văn CV-JD (không có -> cuối nhóm hoà). Số hạng
    # hiển thị vẫn chỉ theo điểm (sessions.js), nên các CV hoà vẫn cùng hạng nhưng thứ tự trong nhóm có ý nghĩa.
    rows.sort(key=lambda x: (-(x["score"] or 0), -(x["sim"] if x["sim"] is not None else -1.0)))
    out = {"jd": s["jd"], "ranking": rows}
    _rank_cache[sid] = (key, out)
    return out


def chat_stream(sid: str, question: str, history: list):
    """Sự kiện {"text"} / {"final"} trả lời HR về cả phiên (CV xếp theo JD, hoặc danh sách CV nếu phiên không có JD).
    None nếu không có phiên hoặc chưa CV nào xong; ValueError nếu JD không trích được kỹ năng (từ rank)."""
    from agent.chat import answer_session_stream

    s = _load(sid)
    if s is None:
        return None
    if s["jd_text"]:
        r = rank(sid)
        jd, rows = r["jd"]["skills"], r["ranking"]
    else:
        jd = []
        rows = [{**x, "matched": [], "not_seen": [], "flags": x["inconsistencies"]} for x in get(sid)["runs"] if x["status"] == "done"]
    if not rows:
        return None

    def events():
        with runs._gen_lock:  # 1 lời gọi LLM mỗi lúc (GPU 4 GB), chung với chat từng lượt
            yield from answer_session_stream(jd, rows, question, history)

    return events()
