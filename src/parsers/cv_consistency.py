"""
cv_consistency.py
------------------
Phát hiện MÂU THUẪN trong CV (khác cv_guard: cv_guard chống thao túng chữ ẩn / nhồi từ khoá / prompt injection).
Dựa trên regex ngày của experience.py, chỉ xét khoảng thời gian nằm ngoài mục Education / Training.

Quy tắc (mỗi finding: {"type": "inconsistency", "rule", "severity", "detail"}):
  future_date          khoảng làm việc bắt đầu sau hôm nay                                  high
  reversed_range       ngày kết thúc trước ngày bắt đầu                                     medium
  overlap              hai công việc chồng nhau > 12 tháng (có thể làm song song thật)      low
  years_mismatch       số năm khai ("5 years of experience") lệch >= 3 năm và > 1,5 lần
                       so với tổng khoảng thời gian làm việc đã gộp                          medium
  skill_years_exceeds  "8 years Python" nhưng tổng sự nghiệp (cộng thời gian) ngắn hơn >= 2 năm medium

Chữ OCR: xem tham số `ocr` của check_consistency. Không kết luận gian lận, chỉ gắn cờ để người duyệt xem. Shortcut: chỉ bắt định dạng ngày của experience.py,
không đọc CV mô tả mốc thời gian bằng chữ ("three years ago").
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional

from parsers.experience import (RANGE_RE, STATEMENT_RE, STATEMENT_VI_RE, _EDU_HEADINGS, _HEADING_RE, _to_months,
                                merged_years)

OVERLAP_MONTHS = 12

# Tiêu đề mục để luật overlap biết khoảng thời gian có phải CÔNG VIỆC không (riêng cho luật này; experience._HEADING_RE dùng
# cho tính số năm, không đổi). Đọc tay 84 cờ trên 300 CV Resume.csv (2026-11-10): 32/79 cờ overlap có một bên là hội viên /
# tình nguyện / giải thưởng / phiên bản phần mềm ("Microsoft Office 1993-2007"), không phải việc làm.
_SEC_WORDS = (r"(?:(?:Professional|Work|Employment|Volunteer|Affiliate|Campus|Community|Related|Relevant|Other) )*"
              r"(?:Experience|History|Affiliations|Associations|[Mm]emberships|Activities|Involvement|Accomplishments|"
              r"Interests|Additional Information|Skills|Awards|Honors|Languages|Certifications?|Volunteer(?:ing)?)")
# Title Case hoặc VIẾT HOA (không re.I: chữ "experience" / "skills" thường trong câu văn không phải tiêu đề mục).
# Chỉ dạng số nhiều "Associations" / "Affiliations": "... Association" hay là tên nơi làm việc; "Information Technology" là chức danh.
_SEC_RE = re.compile(rf"(?<![A-Za-z])({_SEC_WORDS}|{_SEC_WORDS.upper().replace('[MM]', 'M')})(?![a-z])")
_NON_WORK = re.compile(r"volunteer|affiliat|associat|membership|activit|involvement|accomplishment|interest|additional|"
                       r"skill|award|honor|language|certif", re.I)


def _flag(rule: str, severity: str, detail: str) -> Dict[str, Any]:
    return {"type": "inconsistency", "rule": rule, "severity": severity, "detail": detail}


def _ranges(text: str, as_of: date):
    """[(start, end, snippet, is_job)] của khoảng thời gian ngoài mục học vấn, KHÔNG lọc khoảng vô lý. is_job=False: khoảng
    nằm dưới mục không phải việc làm (hội viên, tình nguyện, kỹ năng...) hoặc là câu kể "from 2003-2006" trong mô tả."""
    heads = [(h.start(), h.group(1)) for h in _HEADING_RE.finditer(text)]
    secs = [(h.start(), bool(_NON_WORK.search(h.group(1)))) for h in _SEC_RE.finditer(text)]
    out = []
    for m in RANGE_RE.finditer(text):
        if next((n for p, n in reversed(heads) if p < m.start()), None) in _EDU_HEADINGS:
            continue
        s, e = _to_months(m.group(1), as_of), _to_months(m.group(2), as_of)
        # năm quá xa ('2319-1902' là số điện thoại / mã, Resume.csv id 19717385) không phải ngày làm việc
        # "Merit-2016-0031" (mã hồ sơ) từng bị gắn cờ reversed_range: năm kết thúc quá xa cũng bỏ
        if s is None or e is None or min(s, e) < 1950 * 12 or s > (as_of.year + 10) * 12 or e > (as_of.year + 10) * 12:
            continue
        if re.fullmatch(r"\d{4}", m.group(2).strip()):
            e += 11
        non_work = next((nw for p, nw in reversed(secs) if p < m.start()), False)
        out.append((s, e + 1, m.group(0), not non_work and not re.search(r"\bfrom\s*$", text[max(0, m.start() - 8):m.start()], re.I)))
    return out


def check_consistency(text: str, fields: Optional[Dict[str, Any]] = None,
                      as_of: Optional[date] = None, ocr: bool = False) -> List[Dict[str, Any]]:
    """ocr=True (chữ đọc bằng OCR, hay sai chữ số): bỏ các luật cộng nhiều mốc (overlap, years_mismatch,
    skill_years_exceeds) vì một chữ số sai đã đủ gây cờ nhầm; future_date / reversed_range giữ lại nhưng hạ mức low."""
    text, fields = text or "", fields or {}
    as_of = as_of or date.today()
    now = as_of.year * 12 + as_of.month - 1
    found: List[Dict[str, Any]] = []
    valid = []
    for s, e, snip, is_job in _ranges(text, as_of):
        if s > now:
            found.append(_flag("future_date", "high", f"'{snip}' bắt đầu sau hôm nay"))
        elif e <= s:
            found.append(_flag("reversed_range", "medium", f"'{snip}' kết thúc trước khi bắt đầu"))
        else:
            valid.append((s, min(e, now + 1), snip, is_job))

    if ocr:
        return [{**f, "severity": "low", "detail": f["detail"] + " (chữ đọc bằng OCR, có thể sai)"} for f in found]

    valid.sort()
    # Cùng một khoảng ghi hai lần (tóm tắt + mục kinh nghiệm) chỉ tính một; khoảng bao trọn >= 2 khoảng khác ("1995-Present"
    # tóm tắt cả sự nghiệp) không phải một công việc. Resume.csv 300 CV: 103 bị gắn cờ overlap, phần lớn vì hai dạng này.
    jobs = list({(s, e): (s, e, a) for s, e, a, is_job in valid if is_job}.values())
    jobs = [j for j in jobs if sum(o[0] >= j[0] and o[1] <= j[1] and o[:2] != j[:2] for o in jobs) < 2]
    for i, (s1, e1, a) in enumerate(jobs):
        for s2, e2, b in jobs[i + 1:]:
            if s2 >= e1:
                break
            if min(e1, e2) - s2 > OVERLAP_MONTHS:
                found.append(_flag("overlap", "low", f"'{a}' chồng '{b}' {min(e1, e2) - s2} tháng"))

    years = merged_years([(s, e) for s, e, *_ in valid]) if valid else None
    m = STATEMENT_RE.search(text) or STATEMENT_VI_RE.search(text)
    if m and years is not None:
        claimed = int(m.group(1))
        if claimed - years >= 3 and claimed > 1.5 * years:
            found.append(_flag("years_mismatch", "medium",
                               f"khai {claimed} năm, các mốc thời gian chỉ cộng được {years:.1f} năm"))
    if years is not None:
        for skill in fields.get("skills") or []:
            sm = re.search(rf"(?<!\d)(\d{{1,2}})\s*\+?\s*(?:years?|năm)\s+(?:of\s+)?(?:experience\s+|kinh\s+nghiệm\s+)?(?:in\s+|with\s+|về\s+|với\s+)?"
                           rf"{re.escape(skill)}(?!\w)", text, re.I)
            if sm and int(sm.group(1)) - years >= 2:
                found.append(_flag("skill_years_exceeds", "medium",
                                   f"{sm.group(1)} năm {skill} nhưng tổng thời gian làm việc ~{years:.1f} năm"))
    return found
