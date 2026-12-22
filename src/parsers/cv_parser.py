from __future__ import annotations
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from parsers.cv_ocr.baselines import CV_FIELDS, RapidOCREngine, load_image, split_skills, to_fields
from parsers.cv_validate import MESSAGES, CVRejected, check_signature, check_text
from parsers.jd_parser import LLM_TIMEOUT_SECONDS, LOCAL_LLM_MODEL, _KNOWN_SKILLS, _extract_json

# Model đọc CV = LLM lõi duy nhất CV2JOB_LLM (vd "cv2job-core", src/finetune/Modelfile.cv2job-core); mặc định như
# JD parser (qwen2.5:3b). CV_PARSER_MODEL ghi đè riêng bước này (so sánh / admin đổi model).
CV_PARSER_MODEL = os.getenv("CV_PARSER_MODEL") or os.getenv("CV2JOB_LLM") or LOCAL_LLM_MODEL
from security.cv_guard import UNTRUSTED_NOTICE, in_region, inspect_cv, inspect_text, wrap_untrusted

MIN_TEXT_LAYER_CHARS = 200     # ít hơn -> coi là PDF scan, chuyển sang OCR
MAX_CV_CHARS_FOR_LLM = 6000    # qwen2.5:3b, giữ prompt gọn
GARBLED_RATIO = 0.05           # > 5% ký tự rác -> bỏ text layer, OCR
MIN_PAGE_CHARS = 50            # trang ít chữ hơn -> OCR cả trang nếu trang có hình
MIN_IMAGE_AREA = 0.08          # ảnh nhỏ hơn 8% trang (logo, icon, ảnh chân dung) không OCR
MAX_CHARS_ON_IMAGE = 20        # nhiều chữ đè lên hơn -> ảnh nền, text layer đã đủ

_PROMPT = """You extract information from a resume. {notice}

Return ONLY one JSON object with exactly these keys:
{{
  "name": full name of the candidate (string),
  "email": email address (string, "" if absent),
  "phone": phone number as written (string, "" if absent),
  "title": the candidate's current or target job title (string),
  "years_experience": total years of professional experience (integer, null if unknown),
  "education": highest degree as written, e.g. "Bachelor of Science in Nursing" (string, "" if absent),
  "skills": list of skills listed in the resume (list of strings)
}}

{cv}

JSON:"""

_ocr: Optional[RapidOCREngine] = None


def _ocr_engine() -> RapidOCREngine:
    global _ocr
    if _ocr is None:
        _ocr = RapidOCREngine()
    return _ocr


# --------------------------------------------------------------------------
# 1. Lấy text
# --------------------------------------------------------------------------
def ocr_pages(path: Path, max_pages: int = 3, dpi: int = 150) -> str:
    """OCR ảnh, hoặc tối đa `max_pages` trang đầu của PDF scan."""
    if path.suffix.lower() != ".pdf":
        return _ocr_engine().text(load_image(path))
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        pages = [pdf[i].render(scale=dpi / 72).to_pil().convert("RGB") for i in range(min(len(pdf), max_pages))]
    finally:
        pdf.close()
    return "\f\n".join(_ocr_engine().text(p) for p in pages)  # \f: ranh giới trang (explain.cv_page)


def _garbled(text: str) -> bool:
    """Text layer rác: font không có bảng mã Unicode, pdfplumber trả "(cid:12)" hoặc ký tự vùng riêng."""
    import unicodedata

    t = re.sub(r"\s", "", text)
    bad = sum(len(m) for m in re.findall(r"\(cid:\d+\)", t))
    bad += sum(c == "�" or unicodedata.category(c) in ("Co", "Cn") for c in t)
    return bool(t) and bad / len(t) > GARBLED_RATIO


def _regions_without_text(path: Path, max_pages: int = 3) -> List[Tuple[int, Tuple[float, float, float, float]]]:
    """[(trang, bbox)] phần nội dung nằm ngoài text layer: ảnh lớn không có chữ đè lên (ảnh nền có chữ đè thì bỏ qua),
    và cả trang gần như không có chữ mà vẫn có hình (trang scan / chữ chuyển thành path trong PDF lai).
    shortcut: ảnh bị cắt thành nhiều mảnh nhỏ (< MIN_IMAGE_AREA mỗi mảnh) không được tính; gặp thật thì gộp mảnh liền kề."""
    import pdfplumber

    out = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages[:max_pages]):
            if len(page.chars) < MIN_PAGE_CHARS:
                if page.images or page.curves:
                    out.append((i, page.bbox))
                continue
            px0, ptop, px1, pbottom = page.bbox
            for im in page.images:
                box = (max(im["x0"], px0), max(im["top"], ptop), min(im["x1"], px1), min(im["bottom"], pbottom))
                if (box[2] - box[0]) * (box[3] - box[1]) < MIN_IMAGE_AREA * (px1 - px0) * (pbottom - ptop):
                    continue
                on_top = sum(in_region(c["x0"], c["top"], c["x1"], c["bottom"], box) for c in page.chars)
                if on_top < MAX_CHARS_ON_IMAGE:
                    out.append((i, box))
    return out


def _ocr_missing(path: Path, text: str, dpi: int = 150) -> str:
    """OCR phần ngoài text layer, chỉ giữ dòng text layer chưa có. Không có vùng nào thì không tốn thời gian OCR."""
    regions = _regions_without_text(path)
    if not regions:
        return ""
    import pypdfium2 as pdfium

    scale, folded, lines = dpi / 72, _fold(text), []
    pdf = pdfium.PdfDocument(str(path))
    try:
        for i, box in regions:
            crop = pdf[i].render(scale=scale).to_pil().convert("RGB").crop(tuple(int(v * scale) for v in box))
            lines +=[l for l in _ocr_engine().text(crop).splitlines() if len(_fold(l)) >= 3 and not _in_text(l, folded)]
    finally:
        pdf.close()
    return "\n".join(lines)


def get_cv_text(path: str | Path, jd_text: str = "", force_ocr: bool = False) -> Dict[str, Any]:
    """{'text', 'source', 'integrity'}; integrity là GuardReport của cv_guard (dict).
    force_ocr=True (PDF): bỏ qua text layer, OCR luôn — agent dùng khi text layer quá ít chữ (agent/graph/controller.py)."""
    path = Path(path)
    if path.suffix.lower() == ".txt":  # văn bản người dùng dán trực tiếp
        text = path.read_text(encoding="utf-8", errors="replace")
        return {"text": text, "source": "text", "integrity": inspect_text(text, jd_text, source=str(path)).to_dict()}
    is_pdf = path.suffix.lower() == ".pdf"
    if path.suffix.lower() in (".pdf", ".docx", ".dotx") and not (force_ocr and is_pdf):
        rep = inspect_cv(str(path), jd_text)
        if not is_pdf:
            return {"text": rep.clean_text, "source": "text_layer", "integrity": rep.to_dict()}
        if len(rep.clean_text.strip()) >= MIN_TEXT_LAYER_CHARS and not _garbled(rep.clean_text):
            extra = _ocr_missing(path, rep.clean_text)
            if extra:
                rep = inspect_cv(str(path), jd_text, extra_text=extra)
            return {"text": rep.clean_text, "source": "text_layer", "integrity": rep.to_dict()}
    text = ocr_pages(path)
    return {"text": text, "source": "ocr", "integrity": inspect_text(text, jd_text, source=str(path)).to_dict()}


# --------------------------------------------------------------------------
# 2. Trích JSON
# --------------------------------------------------------------------------
# Tiêu đề mục CV: không phải tên người, không phải chức danh (fallback từng lấy nhầm "Summary" làm chức danh).
_SECTION_HEADINGS = {
    "summary", "professional summary", "career overview", "objective", "career objective", "profile", "highlights",
    "core qualifications", "qualifications", "skills", "technical skills", "key skills", "experience",
    "work experience", "professional experience", "work history", "employment history", "education",
    "education and training", "training", "certifications", "certification", "accomplishments", "affiliations",
    "interests", "additional information", "languages", "awards", "references",
    "tóm tắt", "mục tiêu nghề nghiệp", "kỹ năng", "kinh nghiệm", "kinh nghiệm làm việc", "học vấn",
    "trình độ học vấn", "đào tạo", "chứng chỉ", "ngoại ngữ", "sở thích", "hoạt động",
}
# LLM lõi hay chép cả tiêu đề mục vào danh sách kỹ năng; "training" có thể là kỹ năng thật nên giữ.
_NOT_SKILLS = (_SECTION_HEADINGS - {"training"}) | {"skill set", "technical expertise", "computer skills",
                                                    "areas of interest", "strengths"}
# Câu tự giới thiệu ("Good team worker", "Quick learner", "Ability to work under pressure") không phải kỹ năng.
_SELF_PRAISE = re.compile(
    r"\W*(?:(?:ability|able|willing(?:ness)?|eager|always|ready) to\b.*|(?:always|quickly)\b.*|works? (?:well|under|with|in|independently)\b.*"
    r"|(?:(?:a|good|great|excellent) )*(?:team[ -]?(?:worker|player)|hard[ -]?work(?:er|ing)\b.*|(?:quick|fast)[ -]learn(?:er|ing))"
    r"|patient|responsible|punctual|honest|sincere|dedicated|confident|optimistic|flexible(?: and\b.*)?"
    r"|self[ -](?:motivated|confiden(?:t|ce)|starter))\W*", re.I)
_SKILL_HEADINGS = {"skills", "technical skills", "key skills", "kỹ năng"}
_TITLE_WORD = re.compile(
    r"\b(?:manager|engineer|developer|analyst|associate|assistant|specialist|officer|director|coordinator|"
    r"representative|administrator|consultant|executive|supervisor|technician|teacher|instructor|nurse|chef|cook|"
    r"designer|banker|writer|clerk|advisor|adviser|accountant|auditor|lead|intern|architect|scientist|recruiter|"
    r"agent|driver|operator|mechanic|attorney|lawyer|therapist|trainer|planner|buyer|sales|marketing|"
    r"kỹ sư|nhân viên|chuyên viên|giám đốc|trưởng phòng|quản lý|kế toán|giáo viên|lập trình viên|thực tập)\b", re.I)
_CONTACT_LINE = re.compile(r"@|https?://|www\.|(?:\d[\s().-]?){7,}")


def _is_heading(line: str) -> bool:
    return re.sub(r"[\s:]+$", "", line).strip().lower() in _SECTION_HEADINGS


def _looks_like_name(line: str) -> bool:
    """2-4 từ chỉ gồm chữ (kể cả dấu tiếng Việt), không có từ chỉ nghề: \"Nguyễn Văn An\", không phải \"Client Service Associate\"."""
    words = line.split()
    return (2 <= len(words) <= 4 and not _TITLE_WORD.search(line) and not _is_heading(line)
            and all(re.fullmatch(r"[^\W\d_]+(?:[.'’-][^\W\d_]*)*\.?", w) for w in words))


def _head_lines(lines: List[str]) -> List[str]:
    """Các dòng đầu CV trước tiêu đề mục đầu tiên, bỏ dòng liên hệ (email / sđt / link)."""
    head = []
    for l in lines[:8]:
        if _is_heading(l):
            break
        if not _CONTACT_LINE.search(l):
            head.append(l)
    return head


def _skills_from_sections(lines: List[str]) -> List[str]:
    """Kỹ năng liệt kê trong mục Skills / Kỹ năng (tới tiêu đề kế tiếp), bỏ câu dài; không trùng, tối đa 30."""
    out, in_skills = [], False
    for l in lines:
        key = re.sub(r"[\s:]+$", "", l).strip().lower()
        if key in _SECTION_HEADINGS:
            in_skills = key in _SKILL_HEADINGS
            continue
        if in_skills:
            out += [p for p in split_skills(l) if len(p) <= 40 and len(p.split()) <= 5]
    seen, uniq = set(), []
    for p in out:
        if p.lower() not in seen:
            seen.add(p.lower())
            uniq.append(p)
    return uniq[:30]


_URL = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+(?:\.[\w-]+)+/\S+", re.I)
_PHONE = re.compile(r"(?<!\w)\+?\(?\d[\d \t\xa0().-]{7,}\d(?!\w)")
_DATE_START = re.compile(r"\d{1,2}[.-](?:\d{1,2}[.-])?(?:19|20)\d{2}(?!\d)")  # "07.2002 - 08.2005"


def _contacts(text: str) -> Dict[str, str]:
    """Email / số điện thoại bằng regex (LLM lõi bản làm lại không trích hai trường này)."""
    email = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text)
    # bỏ link trước: mã hồ sơ Indeed / LinkedIn toàn chữ số trông như số điện thoại; số phải nằm trọn trên một dòng
    phones = (m.group() for m in _PHONE.finditer(_URL.sub(" ", text)))
    phone = next((p for p in phones if 9 <= len(re.sub(r"\D", "", p)) <= 15 and not _DATE_START.match(p)), "")
    return {"email": email.group() if email else "", "phone": phone}


def _fallback_fields(text: str) -> Dict[str, Any]:
    """Đọc CV bằng luật khi LLM lỗi. Không đoán: không chắc thì để trống (người dùng sửa ở bước kiểm tra hồ sơ).
    Sửa 2026-11-25: trước đây tên = dòng 1, chức danh = dòng 2 (CV không ghi tên -> chức danh = \"Summary\"),
    học vấn = dòng đầu có chữ \"associate\" (trùng chức danh), kỹ năng chỉ lấy danh sách kỹ năng IT cố định."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    low = text.lower()
    head = _head_lines(lines)
    name = next((l for l in head if _looks_like_name(l)), "")
    rest = [l for l in head if l != name]
    title = next((l for l in rest if _TITLE_WORD.search(l)), rest[0] if rest else "")
    skills = _skills_from_sections(lines)
    have = {s.lower() for s in skills}
    skills += [s for s in _KNOWN_SKILLS if s.lower() not in have
               and re.search(rf"(?<!\w){re.escape(s.lower())}(?!\w)", low)]
    return to_fields({"name": name, **_contacts(text), "title": title,
                      "years_experience": (re.search(r"(\d+)\+?\s*years?", low) or [""])[0],
                      "education": _degree_line(text), "skills": ", ".join(skills)})


def _normalize_llm(data: Dict[str, Any]) -> Dict[str, Any]:
    ans = {k: data.get(k) for k in CV_FIELDS}
    skills = ans.get("skills") or []
    ans["skills"] = ", ".join(map(str, skills)) if isinstance(skills, list) else str(skills)
    ans["years_experience"] = "" if ans.get("years_experience") is None else str(ans["years_experience"])
    out = to_fields({k: "" if v is None else str(v) for k, v in ans.items()})
    out["skills"] = [s for s in (map(str, skills) if isinstance(skills, list) else split_skills(str(skills)))
                     if s.strip() and s.strip(" :").lower() not in _NOT_SKILLS and not _SELF_PRAISE.fullmatch(s)]
    return out


_DEGREE = re.compile(r"\b(?:bachelor|master(?:'s)? (?:of|in|degree)|ph\.?\s?d|doctor(?:ate| of)|associate(?:'s)? (?:degree|of|in)"
                     r"|diploma|b\.?sc|m\.?sc|mba|cử nhân|thạc sĩ|tiến sĩ|kỹ sư|cao đẳng)", re.I)


def _fold(s: str) -> str:
    """Chỉ giữ chữ-số, chữ thường, bỏ dấu (OCR hay mất khoảng trắng: "CustomerService")."""
    import unicodedata

    s = unicodedata.normalize("NFD", str(s).replace("đ", "d").replace("Đ", "D"))
    return re.sub(r"[^0-9a-z]", "", "".join(c for c in s if unicodedata.category(c) != "Mn").lower())


def _in_text(value: str, folded_text: str, min_score: int = 90) -> bool:
    """value có trong text CV không (khớp nguyên văn sau khi gập, hoặc gần đúng >= min_score cho lỗi OCR)."""
    v = _fold(value)
    if not v:
        return True
    if v in folded_text:
        return True
    from rapidfuzz import fuzz

    return len(v) >= 6 and fuzz.partial_ratio(v, folded_text) >= min_score


def _degree_line(text: str) -> str:
    """Dòng ghi bằng cấp trong CV (bỏ năm / tên trường phía sau) — thay cho học vấn LLM bịa."""
    for line in (l.strip() for l in text.splitlines()):
        m = _DEGREE.search(line)
        if m and len(line) <= 160:
            return re.split(r"\s*,\s+|\s+[-–|]\s+|\s+\(?(?:19|20)\d{2}", line[m.start():])[0].strip(" .,;:")
    return ""


def _name_in_text(name: str, text: str) -> str:
    """Cụm trong text CV trùng với tên LLM trả khi bỏ dấu và hoa / thường, lấy nguyên như CV ghi ("" nếu không có).
    Đo 2026-11-10 (bench_cv_groups, 96 CV): LLM trả "Nguyen Van An" cho CV ghi "Nguyễn Văn An" ở 59/96 CV."""
    want = [_fold(w) for w in name.split()]
    if not want or not all(want):
        return ""
    toks = list(re.finditer(r"[^\W\d_]+", text))
    for i in range(len(toks) - len(want) + 1):
        span = toks[i:i + len(want)]
        if [_fold(t.group()) for t in span] == want and "\n" not in text[span[0].start():span[-1].end()]:
            return text[span[0].start():span[-1].end()]
    return ""


def ground_fields(fields: Dict[str, Any], text: str) -> Dict[str, Dict[str, str]]:
    """Agent tự kiểm kết quả đọc CV: chức danh / học vấn / kỹ năng phải có căn cứ trong text CV.
    Đo trên 60 CV ảnh (2026-10-14): model 4 nhiệm vụ trả "Bachelor of Science in Nursing" — đúng ví dụ trong prompt —
    cho 8 CV layout 2 cột ghi MBA / Associate Degree. Sửa tại chỗ `fields`; trả {trường: {llm, action, value}}."""
    ft, fixes = _fold(text), {}
    name = str(fields.get("name") or "")
    if (seen := _name_in_text(name, text)) and seen != name:
        fixes["name"] = {"llm": name, "action": "replaced", "value": seen}
        fields["name"] = seen
    edu = str(fields.get("education") or "")
    if edu and not _in_text(edu, ft):
        new = _degree_line(text)
        fixes["education"] = {"llm": edu, "action": "replaced" if new else "cleared", "value": new}
        fields["education"] = new
    title = str(fields.get("title") or "")
    if title and not _in_text(title, ft):
        fixes["title"] = {"llm": title, "action": "cleared", "value": ""}
        fields["title"] = ""
    skills = list(fields.get("skills") or [])
    # Kỹ năng: mỗi TỪ có trong text là đủ — OCR layout 2 cột đọc xen cột nên "Customer ... Service" bị tách
    # (kiểm cả cụm liền nhau bỏ nhầm 15 kỹ năng đúng trên 60 CV ảnh)
    keep = [s for s in skills if all(_in_text(w, ft, 88) for w in re.findall(r"\w+", str(s)) if len(w) > 1)]
    if len(keep) < len(skills):
        fixes["skills"] = {"llm": ", ".join(s for s in skills if s not in keep), "action": "dropped", "value": ""}
        fields["skills"] = keep
    return fixes


def _llm_or_fallback(text: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        from llm_client import generate

        from agent.span_tasks import cv_prompt  # prompt LLM lõi bản làm lại (DataTurks): name / title / education / skills

        body = generate({"model": CV_PARSER_MODEL, "stream": False, "format": "json", "options": {"temperature": 0},
                         "prompt": cv_prompt(text)}, LLM_TIMEOUT_SECONDS)
        fields = _normalize_llm({**_extract_json(body.get("response", "")), **_contacts(text)})  # số năm: extract_fields tính bằng code
        return {"fields": fields, "method": "llm", "llm_s": time.perf_counter() - t0,
                "tokens": {"prompt_tokens": int(body.get("prompt_eval_count", 0)),
                           "completion_tokens": int(body.get("eval_count", 0))}}
    except Exception as e:
        print(f"[cv_parser][FALLBACK] LLM lỗi ({type(e).__name__}: {e}) — dùng rule-based")
        return {"fields": _fallback_fields(text), "method": "fallback", "llm_s": time.perf_counter() - t0,
                "llm_error": f"{type(e).__name__}: {str(e)[:200]}",
                "tokens": {"prompt_tokens": 0, "completion_tokens": 0}}


def extract_fields(text: str) -> Dict[str, Any]:
    """{'fields', 'method': 'llm'|'fallback', 'llm_s', 'tokens', 'years_source'}.
    Số năm kinh nghiệm tính lại bằng code (parsers/experience.py): câu nêu thẳng > cộng khoảng thời gian làm việc
    > giá trị LLM. LLM hay tự cộng mọi mốc thời gian (CV ghi "2 years" -> 25).
    Chức danh / học vấn / kỹ năng không có căn cứ trong text bị sửa hoặc bỏ (ground_fields -> 'grounding')."""
    from parsers.experience import latest_year_as_of, years_of_experience

    res = _llm_or_fallback(text)
    res["grounding"] = ground_fields(res["fields"], text) if os.getenv("CV_GROUNDING", "1") == "1" else {}
    years, src = years_of_experience(text, res["fields"].get("years_experience"), as_of=latest_year_as_of(text))
    res["fields"]["years_experience"] = years
    res["years_source"] = src
    return res


def parse_cv(path_or_text: str | Path, jd_text: str = "", is_text: bool = False, force_ocr: bool = False,
             validate: bool = False) -> Dict[str, Any]:
    """validate=True (file người dùng nộp): text rỗng / không giống CV -> raise CVRejected TRƯỚC khi gọi LLM."""
    """Entry point cho Agent. is_text=True: đầu vào đã là text CV (vd Resume.csv). force_ocr: xem get_cv_text."""
    if is_text:
        got = {"text": str(path_or_text), "source": "text",
               "integrity": inspect_text(str(path_or_text), jd_text).to_dict()}
    else:
        got = get_cv_text(path_or_text, jd_text, force_ocr=force_ocr)
    if validate:
        check_text(got["text"])
    ext = extract_fields(got["text"])
    return {**got, **ext}


def check_cv_file(path: str | Path) -> Dict[str, Any]:
    """{'ok', 'code', 'message', 'chars', 'source'}; không bao giờ raise."""
    path = Path(path)
    try:
        check_signature(path.suffix.lower(), path.read_bytes())
        got = get_cv_text(path)
    except CVRejected as e:
        return {"ok": False, "code": e.code, "message": e.message, "chars": 0, "source": None}
    except Exception:
        return {"ok": False, "code": "unreadable", "message": MESSAGES["unreadable"], "chars": 0, "source": None}
    try:
        check_text(got["text"])
    except CVRejected as e:
        return {"ok": False, "code": e.code, "message": e.message, "chars": len(got["text"]), "source": got["source"]}
    return {"ok": True, "code": None, "message": "", "chars": len(got["text"]), "source": got["source"]}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Parse 1 CV (PDF/DOCX/ảnh)")
    ap.add_argument("cv")
    a = ap.parse_args()
    out = parse_cv(a.cv)
    out["text"] = out["text"][:300] + "..."
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
