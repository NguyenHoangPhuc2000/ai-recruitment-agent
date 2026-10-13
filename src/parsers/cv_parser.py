"""
cv_parser.py
-------------
Parse CV upload (PDF / DOCX / ảnh) thành JSON có cấu trúc — B3 trong so sánh ở vault
02-Modules/CV-OCR-baselines.md:

  1. Lấy text:  PDF/DOCX có text layer -> security/cv_guard.inspect_cv() (chỉ giữ chữ NHÌN THẤY, lọc chữ ẩn,
                 gắn cờ prompt injection / nhồi keyword).
                PDF scan / ảnh            -> PP-OCR (RapidOCR, rec tiếng Anh) — phần OCR tốt nhất của baseline B1.
  2. Trích JSON: Local LLM (Ollama qwen2.5) với CV bọc trong <cv_data> + cảnh báo "dữ liệu không tin cậy".
                 LLM lỗi -> fallback rule-based (regex email/sđt, danh sách kỹ năng phổ biến).

Output (CV_FIELDS, giống baselines.py): name, email, phone, title, years_experience, education, skills.

Dùng:
    from parsers.cv_parser import parse_cv
    res = parse_cv("cv.pdf")   # {"fields": {...}, "text": ..., "source": "text_layer|ocr|text", "integrity": {...}}
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from PIL import Image

from parsers.cv_ocr.baselines import CV_FIELDS, RapidOCREngine, load_image, split_skills, to_fields
from parsers.jd_parser import LLM_TIMEOUT_SECONDS, LOCAL_LLM_MODEL, LOCAL_LLM_URL, _KNOWN_SKILLS, _extract_json

# Model đọc CV: mặc định như JD parser (qwen2.5:3b); bản fine-tune QLoRA đăng ký trong Ollama là "cv-parser"
# (src/finetune/Modelfile.cv-parser). Đổi bằng biến môi trường CV_PARSER_MODEL.
CV_PARSER_MODEL = os.getenv("CV_PARSER_MODEL", LOCAL_LLM_MODEL)
from security.cv_guard import UNTRUSTED_NOTICE, inspect_cv, inspect_text, wrap_untrusted

MIN_TEXT_LAYER_CHARS = 200     # ít hơn -> coi là PDF scan, chuyển sang OCR
MAX_CV_CHARS_FOR_LLM = 6000    # qwen2.5:3b, giữ prompt gọn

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
    return "\n\n".join(_ocr_engine().text(p) for p in pages)


def get_cv_text(path: str | Path, jd_text: str = "", force_ocr: bool = False) -> Dict[str, Any]:
    """{'text', 'source', 'integrity'}; integrity là GuardReport của cv_guard (dict).
    force_ocr=True (PDF): bỏ qua text layer, OCR luôn — agent dùng khi text layer quá ít chữ (agent/controller.py)."""
    path = Path(path)
    if path.suffix.lower() in (".pdf", ".docx", ".dotx") and not (force_ocr and path.suffix.lower() == ".pdf"):
        rep = inspect_cv(str(path), jd_text)
        if len(rep.clean_text.strip()) >= MIN_TEXT_LAYER_CHARS or path.suffix.lower() != ".pdf":
            return {"text": rep.clean_text, "source": "text_layer", "integrity": rep.to_dict()}
    text = ocr_pages(path)
    return {"text": text, "source": "ocr", "integrity": inspect_text(text, jd_text, source=str(path)).to_dict()}


# --------------------------------------------------------------------------
# 2. Trích JSON
# --------------------------------------------------------------------------
def _fallback_fields(text: str) -> Dict[str, Any]:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    low = text.lower()
    skills = [s for s in _KNOWN_SKILLS if re.search(rf"(?<!\w){re.escape(s.lower())}(?!\w)", low)]
    return to_fields({"name": lines[0] if lines else "", "email": text, "phone": text,
                      "title": lines[1] if len(lines) > 1 else "",
                      "years_experience": (re.search(r"(\d+)\+?\s*years?", low) or [""])[0],
                      "education": next((l for l in lines if re.search(r"bachelor|master|ph\.?d|associate|degree", l, re.I)), ""),
                      "skills": ", ".join(skills)})


def _normalize_llm(data: Dict[str, Any]) -> Dict[str, Any]:
    ans = {k: data.get(k) for k in CV_FIELDS}
    skills = ans.get("skills") or []
    ans["skills"] = ", ".join(map(str, skills)) if isinstance(skills, list) else str(skills)
    ans["years_experience"] = "" if ans.get("years_experience") is None else str(ans["years_experience"])
    out = to_fields({k: "" if v is None else str(v) for k, v in ans.items()})
    out["skills"] = [s for s in (map(str, skills) if isinstance(skills, list) else split_skills(str(skills))) if s.strip()]
    return out


def _llm_or_fallback(text: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        r = requests.post(LOCAL_LLM_URL, timeout=LLM_TIMEOUT_SECONDS, json={
            "model": CV_PARSER_MODEL, "stream": False, "format": "json", "options": {"temperature": 0},
            "prompt": _PROMPT.format(notice=UNTRUSTED_NOTICE, cv=wrap_untrusted(text[:MAX_CV_CHARS_FOR_LLM]))})
        r.raise_for_status()
        body = r.json()
        fields = _normalize_llm(_extract_json(body.get("response", "")))
        return {"fields": fields, "method": "llm", "llm_s": time.perf_counter() - t0,
                "tokens": {"prompt_tokens": int(body.get("prompt_eval_count", 0)),
                           "completion_tokens": int(body.get("eval_count", 0))}}
    except Exception as e:
        print(f"[cv_parser][FALLBACK] LLM lỗi ({type(e).__name__}: {e}) — dùng rule-based")
        return {"fields": _fallback_fields(text), "method": "fallback", "llm_s": time.perf_counter() - t0,
                "tokens": {"prompt_tokens": 0, "completion_tokens": 0}}


def extract_fields(text: str) -> Dict[str, Any]:
    """{'fields', 'method': 'llm'|'fallback', 'llm_s', 'tokens', 'years_source'}.
    Số năm kinh nghiệm tính lại bằng code (parsers/experience.py): câu nêu thẳng > cộng khoảng thời gian làm việc
    > giá trị LLM. LLM hay tự cộng mọi mốc thời gian (CV ghi "2 years" -> 25)."""
    from parsers.experience import years_of_experience

    res = _llm_or_fallback(text)
    years, src = years_of_experience(text, res["fields"].get("years_experience"))
    res["fields"]["years_experience"] = years
    res["years_source"] = src
    return res


def parse_cv(path_or_text: str | Path, jd_text: str = "", is_text: bool = False, force_ocr: bool = False) -> Dict[str, Any]:
    """Entry point cho Agent. is_text=True: đầu vào đã là text CV (vd Resume.csv). force_ocr: xem get_cv_text."""
    if is_text:
        got = {"text": str(path_or_text), "source": "text",
               "integrity": inspect_text(str(path_or_text), jd_text).to_dict()}
    else:
        got = get_cv_text(path_or_text, jd_text, force_ocr=force_ocr)
    ext = extract_fields(got["text"])
    return {**got, **ext}


# --------------------------------------------------------------------------
# B3 cho eval_cv_extraction.py (cùng interface với baselines.py)
# --------------------------------------------------------------------------
class OcrLLMExtractor:
    name = "B3_ocr_qwen_llm"

    def __init__(self):
        self.ocr = _ocr_engine()
        self.last_timing: Dict[str, float] = {}

    def extract(self, image: Image.Image) -> Dict:
        t0 = time.perf_counter()
        text = self.ocr.text(image)
        t1 = time.perf_counter()
        res = extract_fields(text)
        self.last_timing = {"ocr_s": t1 - t0, "model_s": time.perf_counter() - t1, "fallback": res["method"] != "llm"}
        return res["fields"]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Parse 1 CV (PDF/DOCX/ảnh)")
    ap.add_argument("cv")
    a = ap.parse_args()
    out = parse_cv(a.cv)
    out["text"] = out["text"][:300] + "..."
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
