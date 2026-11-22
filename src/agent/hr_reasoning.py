"""
hr_reasoning.py
----------------
Nhiệm vụ "suy luận HR" của LLM lõi (đề FA26AI45: fine-tune LLM cho HR reasoning), dùng CHUNG cho dựng dữ liệu SFT
(finetune/build_hr_sft_data.py) và lúc agent chạy -> prompt khi train và khi suy luận giống hệt nhau.

  explain : dữ kiện 1 cặp CV–job (đã kiểm bằng code: kỹ năng khớp + bằng chứng, còn thiếu, cấp độ) -> 2–3 câu tiếng Việt.
  career  : kỹ năng nên học (bao nhiêu việc cần) + hướng nghề cấp tiếp theo (đã có / cần bổ sung) -> 3–4 câu tư vấn.

Nguyên tắc như explain.py: CODE quyết định nội dung (kỹ năng nào khớp / thiếu / nên học), LLM chỉ DIỄN ĐẠT.
grounding_violations() bắt câu nhắc kỹ năng ngoài dữ kiện (so với từ vựng kỹ năng) -> dùng để lọc dữ liệu train,
chấm độ trung thực, và để agent bỏ câu của LLM khi vi phạm (dùng câu mẫu thay).
"""

from __future__ import annotations

import json
import re
from typing import Dict, Iterable, List, Optional, Sequence

EXPLAIN_PROMPT = """Bạn là chuyên viên tư vấn tuyển dụng. Viết 2–3 câu tiếng Việt (tối đa 70 từ) giải thích công việc dưới đây phù hợp với ứng viên ở điểm nào và yêu cầu nào chưa thấy trong CV (không khẳng định ứng viên không có). CHỈ dùng các dữ kiện cho sẵn; không thêm kỹ năng, bằng cấp, con số hay công ty nào khác. Giữ nguyên tên kỹ năng như trong dữ kiện.

DỮ KIỆN
{facts}

Trả về JSON: {{"summary": "..."}}"""

CAREER_PROMPT = """Bạn là chuyên viên tư vấn nghề nghiệp. Viết 3–4 câu tiếng Việt (tối đa 100 từ) tư vấn ứng viên nên phát triển gì tiếp theo: kỹ năng nào chưa thấy trong CV nên bổ sung hoặc làm rõ trước (ưu tiên kỹ năng nhiều việc cần; không khẳng định ứng viên không có) và có thể hướng tới vị trí nào, cần bổ sung gì cho vị trí đó. CHỈ dùng các dữ kiện cho sẵn; không thêm kỹ năng, chứng chỉ, khoá học hay vị trí nào khác. Giữ nguyên tên kỹ năng và chức danh như trong dữ kiện.

DỮ KIỆN
{facts}

Trả về JSON: {{"advice": "..."}}"""


def _lines(items: Iterable[str]) -> str:
    items = [str(x) for x in items if str(x).strip()]
    return ", ".join(items) if items else "(không có)"


# "≈ Accounting (0.83)": điểm cosine là chi tiết kỹ thuật, LLM chép nguyên vào câu cho ứng viên (LLM-as-judge 2026-10-15)
_SCORE_TAIL = re.compile(r"\s*\(\d[.,]\d+\)\s*$")


def explain_facts(cv: Dict, job: Dict, matched: Sequence, missing: Sequence[str], similar: Sequence = ()) -> Dict:
    """matched: [(kỹ năng job, bằng chứng)] như explain.explain_job()['match_evidence']; similar: [(kỹ năng job, cụm của CV)]
    như 'similar_skills' (chỉ gần nghĩa): tách khỏi "đã đáp ứng", nêu riêng."""
    near = {s for s, _ in similar}
    return {"cv_title": cv.get("title") or "", "cv_years": cv.get("years_experience"),
            "cv_skills": list(cv.get("skills") or [])[:15],
            "job_title": job.get("title") or job.get("name") or "", "job_level": job.get("experience") or job.get("experience_level") or "",
            "matched": [[s, _SCORE_TAIL.sub("", str(e))] for s, e in matched if s not in near],
            "similar": [list(x) for x in similar], "missing": list(missing)}


def render_explain(f: Dict) -> str:
    matched = "; ".join(f"{s} ({e})" for s, e in f["matched"]) or "(không có)"
    facts = (f"- Ứng viên: {f['cv_title'] or 'không rõ chức danh'}, {f['cv_years'] if f['cv_years'] is not None else '?'} năm kinh nghiệm\n"
             f"- Kỹ năng trong CV: {_lines(f['cv_skills'])}\n"
             f"- Công việc: {f['job_title']} (cấp độ: {f['job_level'] or 'không rõ'})\n"
             f"- Yêu cầu ứng viên ĐÃ ĐÁP ỨNG: {matched}\n"
             f"- Yêu cầu CHƯA THẤY trong CV (có thể CV có nhưng viết bằng từ khác): {_lines(f['missing'])}")
    return EXPLAIN_PROMPT.format(facts=facts)


def career_facts(cv: Dict, advice: Dict, jobs: Sequence[Dict]) -> Dict:
    """advice = career_advice của agent (skill_gaps, current_level, next_level, paths); jobs = top-K (lấy tên việc)."""
    gaps = [{"skill": g["skill"], "n_jobs": g["n_jobs"], "of": len(jobs),
             "jobs": [str((jobs[i].get("title") or jobs[i].get("name") or "")) for i in g.get("jobs", []) if i < len(jobs)][:3]}
            for g in advice.get("skill_gaps") or []]
    paths = [{"title": p["title"], "has": [s for s in p.get("matched_skills") or [] if s not in {x[0] for x in p.get("similar_skills") or []}][:6], "needs": list(p.get("missing_skills") or [])[:6]}
             for p in advice.get("paths") or []]
    return {"cv_title": cv.get("title") or "", "cv_years": cv.get("years_experience"),
            "cv_skills": list(cv.get("skills") or [])[:15], "current_level": advice.get("current_level") or "",
            "next_level": advice.get("next_level") or "", "gaps": gaps, "paths": paths}


def render_career(f: Dict) -> str:
    gaps = "\n".join(f"  * {g['skill']}: {g['n_jobs']}/{g['of']} việc phù hợp cần (vd {_lines(g['jobs'])})" for g in f["gaps"]) or "  (không có)"
    paths = "\n".join(f"  * {p['title']} — đã có: {_lines(p['has'])}; cần bổ sung: {_lines(p['needs'])}" for p in f["paths"]) or "  (không có)"
    facts = (f"- Ứng viên: {f['cv_title'] or 'không rõ chức danh'}, {f['cv_years'] if f['cv_years'] is not None else '?'} năm kinh nghiệm, "
             f"cấp hiện tại {f['current_level'] or 'không rõ'}\n"
             f"- Kỹ năng trong CV: {_lines(f['cv_skills'])}\n"
             f"- Kỹ năng CHƯA THẤY trong CV mà nhiều việc phù hợp yêu cầu (CV có thể có nhưng viết bằng từ khác):\n{gaps}\n"
             f"- Vị trí cấp tiếp theo ({f['next_level'] or 'không rõ'}) gần hồ sơ nhất:\n{paths}")
    return CAREER_PROMPT.format(facts=facts)


# --------------------------------------------------------------------------
# Kiểm trung thực
# --------------------------------------------------------------------------
def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).casefold())


def allowed_terms(f: Dict) -> List[str]:
    """Mọi kỹ năng / chức danh có trong dữ kiện."""
    out = list(f.get("cv_skills") or []) + [f.get("cv_title") or "", f.get("job_title") or ""]
    out += [f.get(k) or "" for k in ("job_level", "current_level", "next_level")]  # cấp độ có trong dữ kiện
    out += [s for s, _ in f.get("matched") or []] + [e for _, e in f.get("matched") or []] + list(f.get("missing") or [])
    for g in f.get("gaps") or []:
        out += [g["skill"]] + list(g.get("jobs") or [])
    for p in f.get("paths") or []:
        out += [p["title"]] + list(p.get("has") or []) + list(p.get("needs") or [])
    return [x for x in out if x]


def grounding_violations(text: str, f: Dict, vocab: Iterable[str]) -> List[str]:
    """Kỹ năng trong `vocab` xuất hiện trong text nhưng không có (kể cả là một phần) trong dữ kiện."""
    allowed = " | ".join(_key(x) for x in allowed_terms(f))
    low = text.casefold()
    bad = []
    for term in vocab:
        k = _key(term)
        if len(k) < 4 or k in allowed:
            continue
        if re.search(rf"(?<!\w){re.escape(term.casefold())}(?!\w)", low):
            bad.append(term)
    return bad


def parse_output(raw: str, key: str) -> Optional[str]:
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        val = json.loads(m.group()).get(key) if m else None
    except (json.JSONDecodeError, AttributeError):
        return None
    val = str(val or "").strip()
    return val or None


# --------------------------------------------------------------------------
# Lúc agent chạy: sinh theo yêu cầu (web gọi khi người dùng mở "Xem bằng chứng" / khi danh sách việc đã hiện)
# --------------------------------------------------------------------------
import os  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

# Model viết tư vấn nghề: CV2JOB_HR_LLM (giải thích luôn là câu mẫu từ code). Trống = chỉ dùng câu mẫu.
HR_MODEL = os.getenv("CV2JOB_HR_LLM", "")  # chỉ bật khi đặt rõ: model fine-tune viết "nên học / chưa có X" (khẳng định CV không có)
MAX_WORDS = {"explain": 90, "career": 130}
_VI = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)
VOCAB_FILE = Path(__file__).resolve().parent / "resources" / "hr_vocab.json"


@lru_cache(maxsize=1)
def base_vocab() -> tuple:
    """Từ vựng kỹ năng để bắt câu nhắc kỹ năng ngoài dữ kiện (kỹ năng job do thầy trích + kỹ năng CV tổng hợp)."""
    try:
        return tuple(json.loads(VOCAB_FILE.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        return ()


def template_explain(f: Dict) -> str:
    matched = [s for s, _ in f["matched"]]
    # không ghi "k/n": n sau khi lọc mục không phải kỹ năng khác số mục người đọc thấy trích từ JD (LLM-as-judge v2)
    # câu ngắn: chỉ kể vài mục đầu, phần còn lại ghi "và N mục khác" để số đếm khớp danh sách (bảng phía trên có đủ)
    more = lambda xs, n: f" và {len(xs) - n} mục khác" if len(xs) > n else ""  # noqa: E731
    parts = [f"Bạn đáp ứng {len(matched)} yêu cầu của vị trí {f['job_title']}"
             + (f", gồm {_lines(matched[:4])}{more(matched, 4)}." if matched else ".")]
    if f.get("similar"):
        parts.append("Gần giống, cần xem lại: " + "; ".join(f'{a} (CV ghi "{b}")' for a, b in f["similar"][:3])
                     + more(f["similar"], 3) + ".")
    if f["missing"]:
        parts.append(f"Chưa thấy trong CV: {_lines(f['missing'][:4])}{more(f['missing'], 4)}.")
    if f.get("cv_years") is not None and f.get("job_level"):
        parts.append(f"Kinh nghiệm theo CV: {f['cv_years']} năm; cấp độ vị trí: {f['job_level']}.")
    return " ".join(parts)


def template_career(f: Dict) -> str:
    parts = []
    if f["gaps"]:
        top = f["gaps"][:2]
        parts.append("Nên bổ sung hoặc làm rõ trong CV " + " và ".join(f"{g['skill']} ({g['n_jobs']}/{g['of']} việc phù hợp cần)" for g in top) + ".")
    if f["paths"]:
        p = f["paths"][0]
        parts.append(f"Bước tiếp theo có thể là vị trí {p['title']}"
                     + (f"; chưa thấy trong CV: {_lines(p['needs'][:3])}." if p["needs"] else "."))
    return " ".join(parts) or "Chưa đủ dữ kiện để tư vấn hướng phát triển."


_YEARS_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*\+?\s*năm")
_SCORE_RE = re.compile(r"(?<![\d.,])0[.,]\d{2}(?!\d)")
_LEVELS = ("Director", "Executive", "giám đốc")  # cấp cao LLM hay tự "hướng tới"; chỉ được nêu khi là cấp trong dữ kiện
_LACK_RE = re.compile(r"(?:thiếu|chưa có|chưa thấy|chưa đáp ứng|cần bổ sung)([^.!?]*)", re.I)


def matched_called_missing(text: str, f: Dict) -> List[str]:
    """Kỹ năng đã đáp ứng nhưng câu lại xếp vào phần còn thiếu ("thiếu Bachelor degree" khi CV có bằng)."""
    bad = []
    for clause in _LACK_RE.findall(text):
        clause = clause.casefold()
        for s in sorted(f.get("missing") or [], key=len, reverse=True):  # "Advanced Accounting" thiếu, "Accounting" đã có
            clause = clause.replace(s.casefold(), " ")
        bad += [s for s, _ in f.get("matched") or []
                if re.search(rf"(?<!\w){re.escape(s.casefold())}(?!\w)", clause)]
    return bad


def check(text: Optional[str], f: Dict, task: str, extra_vocab: Iterable[str] = ()) -> str:
    """"" nếu đạt; không thì lý do (dùng câu mẫu thay)."""
    if not text:
        return "LLM không trả lời đúng định dạng"
    if len(text.split()) > MAX_WORDS[task]:
        return "quá dài"
    if not _VI.search(text):
        return "không phải tiếng Việt"
    years = {float(n.replace(",", ".")) for n in _YEARS_RE.findall(text)}
    if years and (f.get("cv_years") is None or years != {float(f["cv_years"])}):
        return "số năm không khớp CV"  # số năm chỉ lấy từ parsers/experience.py, LLM không tự viết
    if _SCORE_RE.search(text):
        return "lộ điểm số kỹ thuật"
    wrong = matched_called_missing(text, f)
    if wrong:
        return f"ghi đã đáp ứng thành còn thiếu: {', '.join(wrong[:3])}"
    rest = text.casefold()
    for t in sorted(allowed_terms(f), key=len, reverse=True):  # "Account Executive" là chức danh trong dữ kiện
        if len(t) > 9:
            rest = rest.replace(t.casefold(), " ")
    levels = [lv for lv in _LEVELS if lv.casefold() in rest
              and lv not in (f.get("current_level"), f.get("next_level"), f.get("job_level"))
              and not (lv == "giám đốc" and "Director" in (f.get("current_level"), f.get("next_level"), f.get("job_level")))]
    if task == "career" and levels:
        return f"cấp độ ngoài dữ kiện: {levels[0]}"
    bad = grounding_violations(text, f, set(base_vocab()) | set(extra_vocab))
    return f"nhắc kỹ năng ngoài dữ kiện: {', '.join(bad[:3])}" if bad else ""


def generate(task: str, f: Dict, extra_vocab: Iterable[str] = (), model: Optional[str] = None) -> Dict:
    """{text, source: llm|template, note, seconds}. task = explain | career."""
    import time

    model = model if model is not None else HR_MODEL
    fallback = template_explain(f) if task == "explain" else template_career(f)
    if task == "explain":  # "có" / "chưa thấy" do code tính; gọi LLM chỉ để viết lại thì chậm và dễ khẳng định "không có"
        return {"text": fallback, "source": "template", "note": "giải thích từ code, không gọi LLM", "seconds": 0.0}
    if not model:
        return {"text": fallback, "source": "template", "note": "chưa bật LLM viết (CV2JOB_HR_LLM)", "seconds": 0.0}
    from agent.explain import llm_json

    t0 = time.perf_counter()
    try:
        out, _, _ = llm_json(render_explain(f) if task == "explain" else render_career(f), model)
        text = str(out.get("summary" if task == "explain" else "advice") or "").strip() or None
    except Exception as e:
        return {"text": fallback, "source": "template", "note": f"LLM lỗi ({type(e).__name__})",
                "seconds": round(time.perf_counter() - t0, 1)}
    return _finish(text, f, task, extra_vocab, model, fallback, t0)


def _finish(text: Optional[str], f: Dict, task: str, extra_vocab: Iterable[str], model: str, fallback: str,
            t0: float) -> Dict:
    import time

    text = " ".join(dict.fromkeys(re.split(r"(?<=[.!?])\s+", text))) if text else text  # bỏ câu lặp nguyên văn
    why = check(text, f, task, extra_vocab)
    if why:
        return {"text": fallback, "source": "template", "note": why, "seconds": round(time.perf_counter() - t0, 1)}
    return {"text": text, "source": "llm", "note": model, "seconds": round(time.perf_counter() - t0, 1)}


def _partial_text(raw: str, key: str) -> str:
    """Giá trị của `key` trong JSON đang sinh dở (chưa đóng ngoặc) -> phần chữ đã có."""
    m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
    if not m:
        return ""
    s = m.group(1)
    if s.endswith("\\") and not s.endswith("\\\\"):
        s = s[:-1]  # dấu \ cuối chưa đủ cặp
    try:
        return json.loads(f'"{s}"')
    except ValueError:  # \uXXXX chưa đủ ký tự
        return ""


def generate_stream(task: str, f: Dict, extra_vocab: Iterable[str] = (), model: Optional[str] = None):
    """Như generate() nhưng yield {"text": phần đã viết} khi LLM đang sinh, rồi {"final": kết quả của generate()}.
    Câu vi phạm check() vẫn bị thay bằng câu mẫu ở sự kiện cuối, nên chữ hiện dở có thể đổi."""
    import time

    model = model if model is not None else HR_MODEL
    fallback = template_explain(f) if task == "explain" else template_career(f)
    if task == "explain":
        yield {"final": {"text": fallback, "source": "template", "note": "giải thích từ code, không gọi LLM", "seconds": 0.0}}
        return
    if not model:
        yield {"final": {"text": fallback, "source": "template", "note": "chưa bật LLM viết (CV2JOB_HR_LLM)", "seconds": 0.0}}
        return
    from agent.explain import _TIMEOUT
    from llm_client import generate_stream as stream
    from parsers.jd_parser import _extract_json

    payload = {"model": model, "prompt": render_explain(f) if task == "explain" else render_career(f), "format": "json",
               "options": {"temperature": 0, "num_ctx": 4096}}
    if model.startswith("qwen3"):
        payload["think"] = False
    key, raw, shown, t0 = "summary" if task == "explain" else "advice", "", "", time.perf_counter()
    try:
        for piece in stream(payload, _TIMEOUT):
            raw += piece
            if (cur := _partial_text(raw, key)) != shown:
                shown = cur
                yield {"text": shown}
        text = str(_extract_json(raw).get(key) or "").strip() or None
    except Exception as e:
        yield {"final": {"text": fallback, "source": "template", "note": f"LLM lỗi ({type(e).__name__})",
                         "seconds": round(time.perf_counter() - t0, 1)}}
        return
    yield {"final": _finish(text, f, task, extra_vocab, model, fallback, t0)}
