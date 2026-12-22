"""Hai nhiệm vụ trích xuất của LLM lõi (bản làm lại, học trên benchmark công khai có nhãn người):
  - kỹ năng trong tin tuyển dụng  : SkillSpan (jjzha/skillspan), mỗi lần một đoạn tin
  - đọc CV (tên, chức danh, học vấn, kỹ năng): DataTurks resume NER
Đầu ra là cụm NGUYÊN VĂN trong văn bản. Dùng chung cho dữ liệu SFT (finetune/build_data_v2.py) và lúc chạy,
nên prompt chỉ ở đây (nhiệm vụ fit ở agent/fit.py)."""
from __future__ import annotations

from typing import Dict, List

SKILL_CHUNK_CHARS = 1500   # tin tuyển dụng dài (trung vị ~4.100 ký tự) -> trích theo đoạn rồi gộp
MAX_CV_CHARS = 8000        # như agent/fit.py

SKILLS_PROMPT = """List every skill and knowledge item mentioned in this part of a job posting.
Copy each item exactly as written in the text (a word or short phrase), in order of appearance, without duplicates.
If there is none, return an empty list. Return ONLY JSON: {{"skills": ["...", "..."]}}

Text:
{text}

JSON:"""

CV_PROMPT = """Read the CV and extract, copying text exactly as written in the CV:
- "name": the candidate's full name
- "title": the candidate's current or most recent job title
- "education": the highest or most recent degree
- "skills": the skills listed in the CV
Use null (or [] for skills) when the CV does not state it. Return ONLY JSON:
{{"name": "...", "title": "...", "education": "...", "skills": ["...", "..."]}}

{notice}
{cv}

JSON:"""


def skills_prompt(text: str) -> str:
    return SKILLS_PROMPT.format(text=text)


def cv_prompt(cv_text: str) -> str:
    from security.cv_guard import UNTRUSTED_NOTICE, wrap_untrusted  # CV là dữ liệu không tin cậy, như parsers/cv_parser

    return CV_PROMPT.format(notice=UNTRUSTED_NOTICE, cv=wrap_untrusted((cv_text or "")[:MAX_CV_CHARS]))


def chunk_groups(lines: List[str], limit: int = SKILL_CHUNK_CHARS) -> List[List[int]]:
    """Chỉ số các dòng / câu liên tiếp gộp thành đoạn <= limit ký tự (nối bằng "\\n"; một câu dài hơn limit đứng riêng)."""
    out, cur, size = [], [], 0
    for i, ln in enumerate(lines):
        if cur and size + 1 + len(ln) > limit:
            out.append(cur)
            cur, size = [], 0
        size += (1 if cur else 0) + len(ln)
        cur.append(i)
    return out + ([cur] if cur else [])


def dedupe(items: List[str]) -> List[str]:
    seen, out = set(), []
    for s in items:
        s = " ".join(str(s).split()).strip(" .,;:-•")
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def merge_skills(outs: List[Dict]) -> List[str]:
    """JSON của từng đoạn -> danh sách kỹ năng của cả tin, bỏ trùng."""
    return dedupe([s for o in outs for s in ((o or {}).get("skills") or []) if isinstance(s, str)])
