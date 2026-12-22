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


def jd_required_skills(title: str, text: str) -> List[str]:
    """Kỹ năng yêu cầu của một JD (cùng bộ trích kỹ năng với tin tuyển dụng của agent); dùng cả ở eval xếp hạng lô."""
    from agent.explain import extract_job_skills, filter_requirements, normalize_skills
    from parsers.jd_schema import validate_jd_fields

    skills = filter_requirements(normalize_skills(extract_job_skills({"title": title, "description": text})[0]))
    return validate_jd_fields({"required_skills": skills})[0]["required_skills"]  # cùng schema với JD của agent: chuỗi, bỏ trùng, <= 60


def _jd_skills(s: Dict[str, Any]) -> List[str]:
    """Kỹ năng JD của phiên; gọi LLM một lần cho mỗi phiên (cùng bộ trích kỹ năng với tin tuyển dụng của agent) rồi lưu."""
    if not (s.get("jd") or {}).get("skills"):
        skills = jd_required_skills(s["jd_title"], s["jd_text"])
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
    return {"skills": skills, "matched": [list(x) for x in m["matched"]], "missing": m["missing"],
            **_fit(s, text or "\n".join(ph))}


def _fit(s: Dict[str, Any], text: str) -> Dict[str, Any]:
    """LLM lõi chấm CV với JD: {"fit": nhãn 0 No / 1 Potential / 2 Good Fit, "p_fit": P(Fit) = 1 - P(No Fit)}.
    Phần nào không có (LLM lỗi, nhãn lạ, server không trả logprobs) là None."""
    from agent.fit import p_fit, predict_fit_probs

    try:
        probs, label, _ = predict_fit_probs(text, f"{s['jd_title']}\n{s['jd_text']}".strip())
    except Exception as e:
        print(f"[web] chấm fit lỗi ({type(e).__name__}: {e})")
        return {"fit": None, "p_fit": None}
    return {"fit": label if label >= 0 else None, "p_fit": p_fit(probs)}


def order_key(band: Optional[int], p: Optional[float], coverage: Optional[float]) -> tuple:
    """Thứ tự xếp CV của phiên: nhóm (agent.fit.BANDS) trước, rồi P(Fit); độ phủ kỹ năng JD chỉ phân hạng khi hoà.
    CV chưa chấm được fit đứng cuối."""
    return (band if band is not None else -1, p if p is not None else -1, coverage or 0.0)


def _match(matcher, skills: List[str], phrases: List[str], text: str) -> Dict[str, Any]:
    """SkillMatcher.match, nhưng mục khớp nhờ so nghĩa ("≈ ...") mà toàn văn CV cũng có chữ (text_evidence) thì ghi bằng
    chứng chữ: matcher thử so nghĩa trước, còn rank() chỉ xếp "gần giống" cho mục KHÔNG có chữ nào trong CV."""
    from agent.explain import _at, text_evidence

    m = matcher.match(skills, phrases, text)
    m["matched"] = [(s, f"CV ghi{_at(t, text)}: {t}") if str(ev).startswith("≈") and (t := text_evidence(s, text)) else (s, ev)
                    for s, ev in m["matched"]]
    return m


def coverage(m: Dict[str, Any], n: int) -> tuple:
    """(đã có, gần giống, điểm độ phủ) từ kết quả so kỹ năng JD. "≈ X (0,75)" = chỉ khớp nhờ so nghĩa bge-m3 với cụm X
    của CV: mức "gần giống", không gọi là "đã có" (đo 2026-11-10: tới 10/60 kỹ năng cùng nghề khớp nhầm kiểu
    "Payroll processing" ≈ "Invoice processing"); tính nửa điểm."""
    similar = [[x[0], re.sub(r"^≈ | \(\d[.,]\d+\)$", "", x[1])] for x in m["matched"] if str(x[1]).startswith("≈")]
    matched = [x[0] for x in m["matched"] if not str(x[1]).startswith("≈")]
    return matched, similar, ((len(matched) + 0.5 * len(similar)) / n if n else None)


def rank(sid: str) -> Optional[Dict[str, Any]]:
    """CV đã xong của phiên xếp theo khả năng hợp JD (order_key). None nếu không có phiên; ValueError nếu phiên không có JD."""
    s = _load(sid)
    if s is None:
        return None
    if not s["jd_text"]:
        raise ValueError("Phiên này chưa có JD để xếp hạng.")
    from agent.explain import SkillMatcher, cv_phrases
    from agent.fit import fit_band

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
        matched, similar, score = coverage(m, len(skills))
        p = m.get("p_fit") if full else None
        rows.append({"id": r["id"], "status": r["status"], "filename": r["filename"], "cv": r["cv"], "integrity_level": r["integrity_level"],
                     "score": score, "band": fit_band(m.get("fit") if full else None, p), "p_fit": p,
                     "matched": matched, "similar": similar,
                     "not_seen": m["missing"], "flags": r["inconsistencies"], "basis": "cv_text" if full else "parsed"})
    rows.sort(key=lambda x: order_key(x["band"], x["p_fit"], x["score"]), reverse=True)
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

def known_hashes(sid: str) -> set[str]:
    """Tập mã SHA-256 của các CV đã có trong phiên."""
    s =_load(sid)
    if s is None:
        return set()
    return {
        r["sha256"]
        for rid in s.get("runs", [])
        if (r := runs.get(rid)) and r.get("sha256")
    }


runs.match_session = match_run
runs.session_jd_text = lambda sid: (_load(sid) or {}).get("jd_text") or ""