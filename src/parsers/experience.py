"""
experience.py
--------------
Số năm kinh nghiệm của CV tính bằng CODE thay vì để LLM tự cộng (demo 2026-10-12: CV "Line Cook" ghi rõ
"2 years of experience" nhưng qwen2.5:3b trả 25 vì cộng lẫn mọi mốc thời gian -> rerank phạt nhầm job Entry level).

Thứ tự ưu tiên:
  1. "statement": câu nêu thẳng — "with 3 years of experience", "over 10 years of professional experience"
     (lấy câu xuất hiện SỚM nhất: thường ở phần Summary).
  2. "date_ranges": cộng các khoảng làm việc "05/2009 to Current", "Jan 2010 - Jun 2011", "2015 - 2018"
     sau khi GỘP các khoảng chồng nhau; bỏ khoảng nằm trong mục Education / Training / Certifications.
     "Current/Present/Now" = `as_of` (mặc định hôm nay).
  3. "llm": không có 1 và 2 thì giữ giá trị LLM trả.
"""

from __future__ import annotations

import re
from datetime import date
from typing import List, Optional, Tuple

_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_DATE = r"(?:\d{1,2}/\d{4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?,?\s+\d{4}|\d{4})"
_END = _DATE + r"|current|present|now|today|date|hiện tại|hiện nay|nay"  # CV tiếng Việt: "03/2022 – nay"
RANGE_RE = re.compile(rf"\b({_DATE})\s*(?:to|-|–|—|until)\s*({_END})\b", re.IGNORECASE)
# Chịu nhiễu OCR: "2years", "0f" thay "of", dính chữ ("ofexperience").
# Giữa số năm và "experience" chỉ cho phép tính từ chỉ loại kinh nghiệm (không bắt "8 years painting learning
# experiences" trong mục Interests).
STATEMENT_RE = re.compile(r"(?<!\d)(\d{1,2})\s*\+?\s*(?:years?|yrs?)\s*(?:[o0]f\s*)?"
                          r"(?:(?:professional|work|working|relevant|related|industry|hands-on|combined|total|"
                          r"progressive|proven|practical|extensive|solid|direct)\s*){0,2}experience",
                          re.IGNORECASE)
# CV tiếng Việt: "4 năm kinh nghiệm", "hơn 5 năm kinh nghiệm làm việc"
STATEMENT_VI_RE = re.compile(r"(?<!\d)(\d{1,2})\s*\+?\s*năm\s+kinh\s+nghiệm", re.IGNORECASE)
# Tiêu đề mục CV (Title-case, theo sau là >= 2 dấu cách / xuống dòng / ":" như trong Resume.csv và text PDF/OCR).
# Khoảng thời gian nằm trong mục học vấn / đào tạo (tới tiêu đề kế tiếp) không tính là kinh nghiệm làm việc.
# Không dùng từ khoá quanh khoảng thời gian: "School"/"University" hay là nơi làm việc, còn "B.S." của dòng học vấn
# kế bên dễ bị gán nhầm cho khoảng làm việc phía trên.
_HEADING_RE = re.compile(r"(?<![A-Za-z])(Education and Training|Education|Training|Certifications?|Experience|"
                         r"Professional Experience|Work Experience|Work History|Employment History|Skills|Summary|"
                         r"Professional Summary|Highlights|Accomplishments|Qualifications|Affiliations|Interests|"
                         r"Additional Information|Languages|Awards|Profile|"
                         r"Trình độ học vấn|Học vấn|Đào tạo|Chứng chỉ|Kinh nghiệm làm việc|Kinh nghiệm|Kỹ năng|Tóm tắt|"
                         r"Mục tiêu nghề nghiệp|Hoạt động|Ngoại ngữ)(?=\s{2,}|\s*\n|\s*:)")
_EDU_HEADINGS = {"Education and Training", "Education", "Training", "Certification", "Certifications",
                 "Trình độ học vấn", "Học vấn", "Đào tạo", "Chứng chỉ"}
MAX_YEARS = 50


def _to_months(token: str, as_of: date) -> Optional[int]:
    """'05/2009' | 'Jan 2010' | '2015' | 'Current' -> số tháng kể từ năm 0 (năm*12 + tháng-1)."""
    t = token.strip().lower().rstrip(".,")
    if t in ("current", "present", "now", "today", "date", "hiện tại", "hiện nay", "nay"):
        return as_of.year * 12 + as_of.month - 1
    if "/" in t:
        m, y = t.split("/")
        return int(y) * 12 + max(1, min(12, int(m))) - 1
    parts = t.replace(",", " ").split()
    if len(parts) == 2 and parts[0][:3] in _MONTHS:
        return int(parts[1]) * 12 + _MONTHS[parts[0][:3]] - 1
    if t.isdigit() and len(t) == 4:
        return int(t) * 12  # chỉ có năm: tính từ tháng 1
    return None


def work_intervals(text: str, as_of: Optional[date] = None) -> List[Tuple[int, int]]:
    """Các khoảng làm việc [start, end) theo tháng, đã bỏ khoảng học tập và khoảng vô lý."""
    as_of = as_of or date.today()
    now = as_of.year * 12 + as_of.month - 1
    out = []
    heads = [(h.start(), h.group(1)) for h in _HEADING_RE.finditer(text or "")]
    for m in RANGE_RE.finditer(text or ""):
        section = next((name for pos, name in reversed(heads) if pos < m.start()), None)
        if section in _EDU_HEADINGS:
            continue
        s, e = _to_months(m.group(1), as_of), _to_months(m.group(2), as_of)
        if s is None or e is None or not (1950 * 12 <= s <= now) or e < s:
            continue
        if re.fullmatch(r"\d{4}", m.group(2).strip()):
            e += 11  # "2015 - 2018" = hết năm 2018
        out.append((s, min(e, now) + 1))
    return out


def merged_years(intervals: List[Tuple[int, int]]) -> float:
    total, cur = 0, None
    for s, e in sorted(intervals):
        if cur is None or s > cur[1]:
            if cur:
                total += cur[1] - cur[0]
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    if cur:
        total += cur[1] - cur[0]
    return total / 12


def latest_year_as_of(text: str) -> Optional[date]:
    """Mốc "Current" cho CV cũ (eval trên Resume.csv viết ~2015-2021): tháng 12 của năm muộn nhất ghi trong CV.
    Production để as_of = hôm nay (CV nộp bây giờ)."""
    yrs = [int(y) for y in re.findall(r"(?<!\d)(19[5-9]\d|20[0-4]\d)(?!\d)", text or "")]
    return date(min(max(yrs), date.today().year), 12, 1) if yrs else None


def years_of_experience(text: str, llm_value=None, as_of: Optional[date] = None) -> Tuple[Optional[int], str]:
    """(số năm, nguồn: 'statement' | 'date_ranges' | 'llm' | 'none')."""
    m = STATEMENT_RE.search(text or "") or STATEMENT_VI_RE.search(text or "")
    if m and 0 < int(m.group(1)) <= MAX_YEARS:
        return int(m.group(1)), "statement"
    iv = work_intervals(text, as_of)
    if iv:
        y = merged_years(iv)
        if 0 < y <= MAX_YEARS:
            return int(round(y)), "date_ranges"
    try:
        return (int(llm_value), "llm") if llm_value is not None else (None, "none")
    except (TypeError, ValueError):
        return None, "none"
