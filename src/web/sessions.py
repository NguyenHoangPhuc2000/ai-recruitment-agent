"""Phiên tuyển dụng: một hoặc nhiều JD + các CV nộp cho phiên. Mọi CV được chấm với mọi JD đã duyệt yêu cầu; bảng xếp hạng
chỉ đọc kết quả đã chấm. Thiết kế: docs/BATCH_REDESIGN.md."""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from web import runs

_lock = threading.Lock()
_rescoring: set = set()  # phiên đang có luồng chấm lại


def _path(sid: str):
    return runs.RUN_DIR / f"session_{sid}.json"


def _text_path(run_id: str):
    return runs.RUN_DIR / f"cvtext_{run_id}.txt"  # toàn văn CV của phiên: không trả ra API, xoá cùng phiên


def _upgrade(s: Dict[str, Any]) -> Dict[str, Any]:
    """Phiên cũ (một JD trong jd_title / jd_text / jd.skills) đọc thành phiên có JD id "1"."""
    if "jds" not in s:
        title, text, skills = s.pop("jd_title", ""), s.pop("jd_text", ""), (s.pop("jd", None) or {}).get("skills") or []
        s["jds"] = [{"id": "1", "title": title, "text": text, "skills": skills, "confirmed": bool(skills), "rev": 0}] if text else []
        s["decisions"] = {}
    return s


def _load(sid: str) -> Optional[Dict[str, Any]]:
    p = _path(sid)
    return _upgrade(json.loads(p.read_text(encoding="utf-8"))) if sid.isalnum() and p.exists() else None


def _store(s: Dict[str, Any]) -> None:
    runs.write_json(_path(s["id"]), s)


def _find(s: Optional[Dict[str, Any]], jd_id: str) -> Optional[Dict[str, Any]]:
    return next((j for j in (s or {}).get("jds", []) if j["id"] == jd_id), None)


def _confirmed(s: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [j for j in s["jds"] if j["confirmed"]]


def create(name: str, jds: List[Dict[str, str]]) -> str:
    sid = uuid.uuid4().hex[:12]
    _store({"id": sid, "name": name.strip(), "created_at": time.time(), "runs": [], "jds": [], "decisions": {}})
    for j in jds:
        add_jd(sid, j["title"], j["text"])
    return sid


def add_jd(sid: str, title: str, text: str) -> Optional[Dict[str, Any]]:
    """Thêm JD chưa duyệt và trích sẵn yêu cầu; CV đã có được chấm với JD này khi HR duyệt (edit_jd)."""
    with _lock:
        s = _load(sid)
        if s is None:
            return None
        jd_id = str(max((int(j["id"]) for j in s["jds"]), default=0) + 1)
        # rev tăng mỗi lần đổi tiêu đề / nội dung: điểm fit chấm với rev cũ phải chấm lại
        s["jds"].append({"id": jd_id, "title": title.strip(), "text": text.strip(), "skills": [], "confirmed": False, "rev": 0})
        _store(s)
    return _extract(sid, jd_id)


def _extract(sid: str, jd_id: str) -> Optional[Dict[str, Any]]:
    """Trích yêu cầu của JD bằng LLM rồi lưu; LLM lỗi thì để trống, HR tự gõ hoặc cho trích lại."""
    jd = _find(_load(sid), jd_id)
    if jd is None:
        return None
    try:
        skills = jd_required_skills(jd["title"], jd["text"])
    except Exception as e:
        print(f"[web] trích yêu cầu JD lỗi ({type(e).__name__}: {e})")
        skills = []
    with _lock:
        s = _load(sid)
        cur = _find(s, jd_id)
        if cur and cur["text"] == jd["text"] and not cur["skills"]:  # không đè lên sửa đổi xảy ra trong lúc LLM chạy
            cur["skills"] = skills
            _store(s)
    return cur


def edit_jd(sid: str, jd_id: str, edits: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Sửa title / text / skills / confirmed của một JD. Đổi text: trích lại yêu cầu và chờ duyệt lại (bỏ qua skills / confirmed
    gửi kèm). Đổi title: chấm lại fit. Đổi skills: chỉ so lại kỹ năng. None nếu không có JD; ValueError nếu duyệt JD không có
    yêu cầu nào."""
    from parsers.jd_schema import validate_jd_fields

    with _lock:
        s = _load(sid)
        jd = _find(s, jd_id)
        if jd is None:
            return None
        new = {k: edits[k].strip() for k in ("title", "text") if k in edits}
        new_text = new.get("text", jd["text"]) != jd["text"]
        if any(jd[k] != v for k, v in new.items()):
            jd["rev"] += 1
        jd.update(new)
        if new_text:
            jd.update(skills=[], confirmed=False)
        else:
            if "skills" in edits:
                jd["skills"] = validate_jd_fields({"required_skills": edits["skills"]})[0]["required_skills"]
            jd["confirmed"] = edits.get("confirmed", jd["confirmed"])
            if jd["confirmed"] and not jd["skills"]:
                raise ValueError("Cần ít nhất một yêu cầu trước khi duyệt JD.")
        _store(s)
    if "text" in edits and not jd["skills"]:
        return _extract(sid, jd_id)
    if jd["confirmed"]:
        rescore(sid)
    return jd


def rename(sid: str, name: str) -> bool:
    with _lock:
        s = _load(sid)
        if s is None:
            return False
        s["name"] = name.strip()
        _store(s)
    return True


def decide(sid: str, run_id: str, jd_id: str, decision: Optional[str]) -> bool:
    """HR đánh dấu một CV theo từng JD: pick | maybe | reject; None = bỏ đánh dấu. False nếu không có phiên / CV / JD này."""
    with _lock:
        s = _load(sid)
        if _find(s, jd_id) is None or run_id not in s["runs"]:
            return False
        marks = s["decisions"].setdefault(run_id, {})
        if decision:
            marks[jd_id] = decision
        else:
            marks.pop(jd_id, None)
        _store(s)
    return True


def delete(sid: str) -> bool:
    """Xoá phiên, toàn văn CV của phiên và các CV còn chờ; hồ sơ các lượt đã chạy vẫn giữ (xem lại được bằng ?run=<id>)."""
    with _lock:
        s = _load(sid)
        if s is None:
            return False
        _path(sid).unlink()
        for rid in s["runs"]:
            _text_path(rid).unlink(missing_ok=True)
    for rid in s["runs"]:
        runs.cancel(rid, "Đợt tuyển đã bị xoá.")
    return True


def exists(sid: str) -> bool:
    return _load(sid) is not None


def ready(sid: str) -> bool:
    """Đã có JD được duyệt yêu cầu: nhận CV được."""
    return bool(_confirmed(_load(sid) or {"jds": []}))


def _can_retry(run: Dict[str, Any]) -> bool:
    """Lượt lỗi do hệ thống (mất file, LLM tắt...), không phải do file CV: cho nộp lại đúng file đó."""
    return run.get("status") == "error" and not run.get("error_code")


def add_runs(sid: str, run_ids: List[str]) -> None:
    """Gắn lượt vào phiên (ghi cả vào bản ghi lượt đang chạy để file lượt có trường 'session'). CV nộp lại thay cho lượt lỗi cũ."""
    with _lock:
        s = _load(sid)
        if s is None:
            return
        shas = {(runs.get(r) or {}).get("sha256") for r in run_ids} - {None}
        old = [r for r in s["runs"] if r not in run_ids]
        replaced = {r for r in old if (x := runs.get(r)) and x.get("sha256") in shas and _can_retry(x)}
        s["runs"] = [r for r in s["runs"] if r not in replaced] + [r for r in run_ids if r not in s["runs"]]
        _store(s)
    for rid in run_ids:
        if rid in runs._runs:
            runs._runs[rid]["session"] = sid


def add_batch(sid: str, batch_id: str) -> None:
    b = json.loads((runs.RUN_DIR / f"batch_{batch_id}.json").read_text(encoding="utf-8"))
    add_runs(sid, b["runs"])


def resume() -> None:
    """Khi server khởi động: CV của các phiên còn chờ (hoặc đang chạy dở) vào lại hàng đợi."""
    pending = runs.load_pending()
    for r in pending:
        if exists(r["session"]):
            add_runs(r["session"], [r["id"]])  # server tắt trước khi kịp gắn lượt vào phiên
        else:
            runs.cancel(r["id"], "Đợt tuyển đã bị xoá.")
    runs.resume([r for r in pending if r["status"] == "queued"])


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
                     "error_code": run.get("error_code"), "batch": run.get("batch"), "created_at": run.get("created_at"),
                     "seconds": run.get("seconds"), "cv": res.get("cv") or {},
                     "top_job": (jobs[0].get("name") if jobs else None),
                     "integrity_level": (res.get("integrity") or {}).get("level"),
                     "inconsistencies": (res.get("integrity") or {}).get("inconsistencies") or []})
    return {**s, "runs": rows}


def list_all() -> List[Dict[str, Any]]:
    out = []
    for p in runs.RUN_DIR.glob("session_*.json") if runs.RUN_DIR.exists() else []:
        s = _upgrade(json.loads(p.read_text(encoding="utf-8")))
        out.append({"id": s["id"], "name": s["name"], "jd_titles": [j["title"] or f"JD {j['id']}" for j in s["jds"]],
                    "created_at": s["created_at"], "n_runs": len(s["runs"])})
    return sorted(out, key=lambda s: -s["created_at"])


def jd_required_skills(title: str, text: str) -> List[str]:
    """Kỹ năng yêu cầu của một JD (cùng bộ trích kỹ năng với tin tuyển dụng của agent); dùng cả ở eval xếp hạng lô."""
    from agent.explain import extract_job_skills, filter_requirements, normalize_skills
    from parsers.jd_schema import validate_jd_fields

    skills = filter_requirements(normalize_skills(extract_job_skills({"title": title, "description": text})[0]))
    return validate_jd_fields({"required_skills": skills})[0]["required_skills"]  # cùng schema với JD của agent: chuỗi, bỏ trùng, <= 60


# --------------------------------------------------------------------------
# Chấm CV với JD. Kết quả nằm trong lượt: session_fits[jd_id] = {skills, matched, missing, basis, fit, p_fit, rev}
# --------------------------------------------------------------------------
def _fits(run: Dict[str, Any]) -> Dict[str, Any]:
    """Lượt cũ chỉ có session_fit của JD duy nhất -> JD "1"."""
    fits = run.get("session_fits") or ({"1": run["session_fit"]} if run.get("session_fit") else {})
    return {k: _drop_near(f) for k, f in fits.items()}


def _drop_near(fit: Dict[str, Any]) -> Dict[str, Any]:
    """Điểm lưu trước 2026-12-22 có mục chỉ khớp nhờ so nghĩa ("≈ cụm của CV (0.75)"): giữ nếu cụm đó đúng là tên gọi khác, còn lại
    là chưa thấy. Đổi lúc đọc vì đợt cũ không còn toàn văn CV để so lại."""
    if not any(ev.startswith("≈") for _, ev in fit.get("matched") or []):
        return fit
    from agent.explain import text_evidence

    keep, missing = [], list(fit["missing"])
    for s, ev in fit["matched"]:
        if not ev.startswith("≈"):
            keep.append([s, ev])
        elif text_evidence(s, phrase := re.sub(r"^≈ | \(\d[.,]\d+\)$", "", ev)):
            keep.append([s, f"CV ghi: {phrase}"])
        else:
            missing.append(s)
    return {**fit, "matched": keep, "missing": missing}


def _fresh(fit: Dict[str, Any], jd: Dict[str, Any]) -> tuple:
    """(kết quả so kỹ năng, điểm fit) đã lưu còn đúng với JD hiện tại không. Lượt cũ không ghi rev: cùng bộ kỹ năng thì coi là
    chấm với JD ban đầu."""
    skills_ok = fit.get("skills") == jd["skills"]
    return skills_ok, fit.get("rev", 0 if skills_ok else None) == jd["rev"]


def score_run(run: Dict[str, Any], text: str) -> None:
    """Gọi khi một lượt của phiên vừa đọc xong hồ sơ: lưu toàn văn CV (để chấm lại khi thêm / sửa JD) rồi chấm với các JD."""
    with _lock:
        if _load(run["session"]) is None:  # phiên bị xoá trong lúc CV đang chạy: không để lại toàn văn
            return
        if text:
            _text_path(run["id"]).write_text(text, encoding="utf-8")
    _score(run["session"], run, text)


def _score(sid: str, run: Dict[str, Any], text: str) -> None:
    """Chấm CV với các JD đã duyệt, chỉ phần còn thiếu hoặc đã cũ. Lỗi LLM ném ra ngoài, phần đã xong vẫn nằm trong run."""
    from agent.explain import cv_phrases

    cv = run["result"]["cv"]
    for jd in _confirmed(_load(sid) or {"jds": []}):
        fit = _fits(run).get(jd["id"]) or {}
        skills_ok, fit_ok = _fresh(fit, jd)
        if not fit_ok:
            fit = {**fit, "fit": None, "p_fit": None, "rev": None}
        if not skills_ok:
            m = _match(jd["skills"], text or "\n".join(cv_phrases(cv)))
            fit = {**fit, "skills": jd["skills"], **m,
                   "basis": "cv_text" if text else "parsed", "rev": fit.get("rev", 0)}
            run["session_fits"] = {**_fits(run), jd["id"]: fit}  # có dải kỹ năng ngay cả khi LLM lỗi ở bước sau
        if not fit_ok:
            # phiên cũ không còn toàn văn CV: không chấm fit được
            fit = {**fit, **(_predict_fit(jd, text) if text else {}), "rev": jd["rev"]}
            run["session_fits"] = {**_fits(run), jd["id"]: fit}


def _predict_fit(jd: Dict[str, Any], text: str) -> Dict[str, Any]:
    """LLM lõi chấm CV với JD: {"fit": nhãn 0 No / 1 Potential / 2 Good Fit, "p_fit": P(Fit) = 1 - P(No Fit)}.
    Phần nào không có (nhãn lạ, server không trả logprobs) là None."""
    from agent.fit import p_fit, predict_fit_probs

    probs, label, _ = predict_fit_probs(text, f"{jd['title']}\n{jd['text']}".strip())
    return {"fit": label if label >= 0 else None, "p_fit": p_fit(probs)}


def _stale(sid: str) -> List[str]:
    """Các CV đã xong còn thiếu điểm với ít nhất một JD đã duyệt."""
    s = _load(sid) or {"runs": [], "jds": []}
    return [rid for rid in s["runs"] if (r := runs.get(rid)) and r["status"] == "done"
            and not all(all(_fresh(_fits(r).get(j["id"]) or {}, j)) for j in _confirmed(s))]


def rescore(sid: str) -> None:
    """Chấm nền các CV đã xong với JD mới duyệt / vừa sửa; mỗi phiên một luồng, từng CV một, chung _busy với hàng đợi."""
    with _lock:
        if sid in _rescoring:
            return  # luồng đang chạy tự đọc lại danh sách trước khi dừng
        _rescoring.add(sid)
    threading.Thread(target=_rescore_all, args=(sid,), daemon=True).start()


def _rescore_all(sid: str) -> None:
    try:
        while todo := _stale(sid):
            for rid in todo:
                with runs._busy:
                    if runs.stopping.is_set():
                        return
                    run, p = runs._load_for_update(rid), _text_path(rid)
                    try:
                        _score(sid, run, p.read_text(encoding="utf-8") if p.exists() else "")
                    finally:
                        runs._save(run)
    except Exception as e:  # LLM lỗi: dừng, lần xem bảng sau (rank) chấm tiếp
        print(f"[web] chấm lại phiên lỗi ({type(e).__name__}: {e})")
    finally:
        with _lock:
            _rescoring.discard(sid)


def order_key(band: Optional[int], p: Optional[float], coverage: Optional[float]) -> tuple:
    """Thứ tự xếp CV của phiên: nhóm (agent.fit.BANDS) trước, rồi P(Fit); độ phủ kỹ năng JD chỉ phân hạng khi hoà.
    CV chưa chấm được fit đứng cuối."""
    return (band if band is not None else -1, p if p is not None else -1, coverage or 0.0)


def _match(skills: List[str], text: str) -> Dict[str, Any]:
    """So yêu cầu JD với chữ trong CV: nguyên văn, hoặc cùng từ gốc / viết tắt / tên gọi khác (explain.text_evidence).
    Không so nghĩa bằng bge-m3: chỉ nhận đúng thêm 4/96 cặp mà nhầm tới 10/60 (docs/EVALUATION.md) và là phần chậm nhất."""
    from agent.explain import _at, _has, text_evidence

    matched, missing = [], []
    for s in skills:
        if _has(s, text):
            matched.append([s, f"nguyên văn trong CV{_at(s, text)}"])
        elif ev := text_evidence(s, text):
            matched.append([s, f"CV ghi{_at(ev, text)}: {ev}"])
        else:
            missing.append(s)
    return {"matched": matched, "missing": missing}


def _placed(fit: Dict[str, Any], jd: Dict[str, Any]) -> Optional[tuple]:
    """(nhóm, P(Fit), đã có, độ phủ) của một CV với một JD; None nếu chưa so kỹ năng với JD hiện tại."""
    from agent.fit import fit_band

    skills_ok, fit_ok = _fresh(fit, jd)
    if not skills_ok:
        return None
    p = fit.get("p_fit") if fit_ok else None
    return (fit_band(fit.get("fit") if fit_ok else None, p), p, [x[0] for x in fit["matched"]],
            len(fit["matched"]) / len(jd["skills"]) if jd["skills"] else None)


def rank(sid: str, jd_id: str = "") -> Optional[Dict[str, Any]]:
    """CV đã chấm xếp theo khả năng hợp một JD của phiên (order_key), mặc định JD đầu tiên. "pending" = số CV đã đọc nhưng còn
    chờ chấm (tự chấm nền). None nếu không có phiên / JD; ValueError nếu JD chưa được duyệt yêu cầu."""
    s = _load(sid)
    if s is None:
        return None
    if not s["jds"]:
        raise ValueError("Đợt tuyển này chưa có JD để xếp hạng.")
    jd = _find(s, jd_id or s["jds"][0]["id"])
    if jd is None:
        return None
    if not jd["confirmed"]:
        raise ValueError("Hãy duyệt yêu cầu của JD này trước khi xếp hạng.")
    rows, pending = [], 0
    for rid in s["runs"]:
        r = runs.get(rid)
        if not r or r["status"] != "done":
            continue
        fits = _fits(r)
        fit = fits.get(jd["id"]) or {}
        pending += not all(_fresh(fit, jd))
        placed = _placed(fit, jd)
        if placed is None:
            continue
        band, p, matched, score = placed
        res = r["result"]
        integ = res.get("integrity") or {}
        # JD khác của phiên có (nhóm, độ phủ) cao hơn; không so P(Fit) lẻ, nếu không thì gần như CV nào cũng bị gắn nhãn
        others = [((o[0], o[3] or 0.0), j) for j in _confirmed(s) if j is not jd and (o := _placed(fits.get(j["id"]) or {}, j)) and o[0] is not None]
        best = max(others, key=lambda x: x[0], default=None)
        better = best[1] if best and band is not None and best[0] > (band, score or 0.0) else None
        rows.append({"id": rid, "status": "done", "filename": r["filename"], "cv": res["cv"], "integrity_level": integ.get("level"),
                     "score": score, "band": band, "p_fit": p, "matched": matched, "not_seen": fit["missing"],
                     "evidence": fit["matched"], "flags": integ.get("inconsistencies") or [],
                     "basis": fit.get("basis", "cv_text"), "decision": (s["decisions"].get(rid) or {}).get(jd["id"]),
                     "better_jd": (better["title"] or f"JD {better['id']}") if better else None})
    rows.sort(key=lambda x: order_key(x["band"], x["p_fit"], x["score"]), reverse=True)
    if pending:
        rescore(sid)
    return {"jd": {k: jd[k] for k in ("id", "title", "skills")}, "ranking": rows, "pending": pending}


def chat_stream(sid: str, question: str, history: list, jd_id: str = ""):
    """Sự kiện {"text"} / {"final"} trả lời HR về bảng xếp hạng của một JD (hoặc danh sách CV nếu là phiên cũ không có JD).
    None nếu không có phiên / JD hoặc chưa CV nào xong; ValueError nếu JD chưa được duyệt (từ rank)."""
    from agent.chat import answer_session_stream

    s = _load(sid)
    if s is None:
        return None
    if s["jds"]:
        r = rank(sid, jd_id)
        jd, rows = (r["jd"]["skills"], r["ranking"]) if r else ([], [])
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
    """Tập mã SHA-256 của các CV đã có trong phiên (trừ lượt lỗi do hệ thống: được nộp lại)."""
    s = _load(sid)
    if s is None:
        return set()
    return {
        r["sha256"]
        for rid in s.get("runs", [])
        if (r := runs.get(rid)) and r.get("sha256") and not _can_retry(r)
    }


runs.score_session = score_run
