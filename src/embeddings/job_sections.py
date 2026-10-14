"""
job_sections.py
----------------
MỘT lượt đọc JD -> (đoạn để nhúng, metadata) cho pipeline nạp job vào Qdrant (qdrant_jobs.py).

JD LinkedIn đã bị ép thành 1 dòng (10.450 job mẫu: 130 còn xuống dòng) nên không tách theo dòng được; tiêu đề mục vẫn
nằm trong câu ("... Responsibilities: ...", "Qualifications ..."). Tách theo từ điển tiêu đề (đếm trên 10k job mẫu:
responsibilities 607, qualifications 381, requirements 249, benefits 180, compensation 121, ...) gom về 5 nhóm:
  summary       : tóm tắt vị trí, giới thiệu công ty
  duties        : nhiệm vụ
  requirements  : yêu cầu (bằng cấp, kinh nghiệm, kỹ năng)
  benefits      : quyền lợi, lương, lịch làm
  legal         : EEO / disclaimer / ghi chú pháp lý -> KHÔNG nhúng (văn mẫu, giống nhau giữa mọi job)
Mục dài cắt cửa sổ ~MAX_WORDS từ (chồng lấn OVERLAP). Mỗi đoạn mang tiền tố "<title> — <nhóm>:" để đoạn rời vẫn biết
thuộc job nào.

Metadata trích bằng LUẬT trên cùng các mục (lương ưu tiên mục benefits, số năm / bằng cấp ưu tiên mục requirements):
employment_type, work_mode, salary_min/max/currency/period, years_required, education. Không gọi LLM (95k job).
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

MAX_WORDS = 180      # ~250 token bge-m3 cho tiếng Anh
OVERLAP = 40
MIN_SECTION_WORDS = 12  # mục ngắn hơn gộp vào mục trước (tiêu đề nhận nhầm, vd "Location: Remote")

# tiêu đề -> nhóm. Thứ tự: cụm dài trước cụm ngắn (regex thử lần lượt).
_HEADINGS: List[Tuple[str, str]] = [
    # legal / boilerplate
    (r"equal (?:employment )?opportunity(?: employer)?(?: statement)?", "legal"),
    (r"eeo(?: statement)?", "legal"), (r"disclaimer", "legal"), (r"(?:please )?note", "legal"),
    (r"reasonable accommodations?", "legal"), (r"privacy (?:notice|policy)", "legal"),
    (r"e-?verify", "legal"), (r"pay transparency", "legal"),
    # benefits / pay
    (r"what we offer", "benefits"), (r"what you(?:'|’)ll get", "benefits"), (r"why (?:join|work)[\w ]{0,20}",
                                                                             "benefits"),
    (r"(?:compensation|salary|pay)(?: range| and benefits| & benefits| details)?", "benefits"),
    (r"(?:our |employee )?benefits(?: include| package)?", "benefits"), (r"perks(?: and benefits)?", "benefits"),
    (r"schedule", "benefits"), (r"shift", "benefits"), (r"job type", "benefits"),
    (r"quyền lợi(?: được hưởng)?", "benefits"), (r"phúc lợi", "benefits"), (r"mức lương", "benefits"),
    # requirements
    (r"(?:minimum|basic|required|preferred|desired|additional|key)? ?qualifications(?: and skills)?", "requirements"),
    (r"(?:job |position |minimum |technical )?requirements", "requirements"),
    (r"(?:required |preferred |key |technical )?skills(?: and (?:abilities|experience|qualifications))?",
     "requirements"),
    (r"what you(?:'|’)ll (?:need|bring)", "requirements"), (r"who you are", "requirements"),
    (r"(?:education|experience)(?: and (?:experience|training|education))?", "requirements"),
    (r"knowledge,? skills,? (?:and|&) abilities", "requirements"), (r"(?:you have|you bring)", "requirements"),
    (r"yêu cầu(?: công việc| ứng viên)?", "requirements"), (r"kỹ năng(?: & chuyên môn)?", "requirements"),
    # duties
    (r"(?:key |job |primary |main |principal |major |your )?responsibilities(?: include)?", "duties"),
    (r"(?:essential )?(?:duties|functions)(?: and responsibilities)?", "duties"),
    (r"essential (?:job )?functions", "duties"), (r"what you(?:'|’)ll do", "duties"), (r"the role", "duties"),
    (r"day[- ]to[- ]day", "duties"), (r"mô tả công việc", "duties"), (r"trách nhiệm", "duties"),
    # summary
    (r"(?:job |position |role )?(?:summary|overview|description|purpose)", "summary"),
    (r"about (?:us|the (?:company|role|position|team|job))", "summary"), (r"who we are", "summary"),
    (r"our (?:mission|company|story)", "summary"), (r"company (?:overview|description)", "summary"),
    (r"giới thiệu(?: công ty)?", "summary"),
]
# Tiêu đề phải đứng đầu bài / sau dấu câu. Tiêu đề "mạnh" (từ ít gặp giữa câu) không cần ":" phía sau, chỉ cần câu kế
# tiếp viết hoa; từ chung chung (note, schedule, experience, skills, pay, summary, ...) BẮT BUỘC có ":".
_STRONG = re.compile(r"responsibilit|qualification|requirement|benefits|compensation|duties|essential|what you|"
                     r"what we offer|about (?:us|the)|who (?:we|you) are|perks|quyền lợi|yêu cầu|mô tả công việc|"
                     r"trách nhiệm|phúc lợi", re.IGNORECASE)
_ALT = "|".join(f"(?:{p})" for p, _ in _HEADINGS)
_BOUND = r"(?:^|(?<=[.!?:;)\]•])\s*|\s)"
_HEAD_RE = re.compile(rf"{_BOUND}({_ALT})\s*(:|(?=\s+(?-i:[A-Z])|\s*[•\-]))", re.IGNORECASE)
_GROUP = [(re.compile(rf"^(?:{p})$", re.IGNORECASE), g) for p, g in _HEADINGS]
def _group_of(heading: str) -> str:
    h = " ".join(heading.split())
    return next((g for rx, g in _GROUP if rx.match(h)), "summary")


def split_sections(text: str) -> List[Tuple[str, str]]:
    """[(nhóm, text)] theo thứ tự xuất hiện; phần trước tiêu đề đầu tiên = summary. Mục cùng nhóm liền nhau gộp lại."""
    text = " ".join((text or "").split())
    marks = [(m.start(1), m.end(), _group_of(m.group(1))) for m in _HEAD_RE.finditer(text)
             if m.group(1)[:1].isupper() and (m.group(2) == ":" or _STRONG.search(m.group(1)))]
    out: List[Tuple[str, str]] = []
    prev_end, prev_group = 0, "summary"
    for start, end, group in marks + [(len(text), len(text), None)]:
        body = text[prev_end:start].strip(" :-•")
        if body:
            if out and (out[-1][0] == prev_group or len(body.split()) < MIN_SECTION_WORDS):
                out[-1] = (out[-1][0], f"{out[-1][1]} {body}")
            else:
                out.append((prev_group, body))
        prev_end, prev_group = end, group
    return out


def _windows(words: List[str]) -> List[str]:
    if len(words) <= MAX_WORDS:
        return [" ".join(words)]
    step = MAX_WORDS - OVERLAP
    return [" ".join(words[i:i + MAX_WORDS]) for i in range(0, max(1, len(words) - OVERLAP), step)]


def chunk_job(title: str, description: str, mode: str = "section") -> List[Dict]:
    """[{section, text}] để nhúng. mode: section (theo mục, bỏ legal) | window (cửa sổ trên cả bài) | whole."""
    title = " ".join((title or "").split())
    if mode == "whole":
        return [{"section": "whole", "text": f"{title}. {description}"}]
    if mode == "window":
        return [{"section": "window", "text": f"{title}: {w}"} for w in _windows(" ".join(description.split()).split())]
    out = []
    for group, body in split_sections(description):
        if group == "legal":
            continue
        for w in _windows(body.split()):
            out.append({"section": group, "text": f"{title} — {group}: {w}"})
    return out or [{"section": "summary", "text": f"{title}. {description[:2000]}"}]


# --------------------------------------------------------------------------
# Metadata (luật)
# --------------------------------------------------------------------------
_EMP = [("internship", r"\bintern(?:ship)?\b|thực tập"), ("part-time", r"\bpart[- ]time\b|bán thời gian"),
        ("contract", r"\bcontract(?:or| to hire| position| role)?\b|\b1099\b|hợp đồng"),
        ("temporary", r"\btemporary\b|\btemp\b|\bseasonal\b|thời vụ"), ("per-diem", r"\bper[- ]diem\b|\bprn\b"),
        ("full-time", r"\bfull[- ]time\b|toàn thời gian")]
_MODE = [("remote", r"\bremote\b|\bwork from home\b|\bwfh\b|từ xa"), ("hybrid", r"\bhybrid\b"),
         ("onsite", r"\bon[- ]?site\b|\bin[- ]office\b|\bin[- ]person\b")]
_EDU = [("phd", r"\bph\.?d\b|\bdoctora(?:te|l)\b|tiến sĩ"), ("master", r"\bmaster'?s?\b|\bmba\b|\bm\.s\.|thạc sĩ"),
        ("bachelor", r"\bbachelor'?s?\b|\bb\.?s\.? degree|\bb\.?a\.? degree|\bundergraduate degree|\b4[- ]year degree|"
                     r"đại học|cử nhân"),
        ("associate", r"\bassociate'?s? degree|cao đẳng"),
        ("high school", r"\bhigh school\b|\bged\b|trung học")]
_MONEY = r"\$\s?\d[\d,]*(?:\.\d+)?\s?[kK]?"
_SAL_RE = re.compile(rf"({_MONEY})(?:\s*(?:-|–|to)\s*({_MONEY}))?\s*(?:/|per|an|a)?\s*"
                     r"(hour|hr|year|yr|annum|annually|month|week|day)?", re.IGNORECASE)
_VND_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:-|–|đến)\s*(\d+(?:[.,]\d+)?)\s*(triệu|tr|million)", re.IGNORECASE)
_USD_RANGE_RE = re.compile(r"(?:upto|up to|tới)?\s*(\d[\d,]*)\s*(?:-|–)\s*(\d[\d,]*)\s*(?:usd|\$)", re.IGNORECASE)
_YEARS_RE = re.compile(r"(\d{1,2})\s*\+?\s*(?:-|–|to)?\s*(?:\d{1,2}\s*)?\+?\s*(?:years?|yrs?|năm)\b(?![\s'’]*(?:of\s+age|old|age))", re.IGNORECASE)  # bỏ yêu cầu tuổi "18 years of age"


def _num(s: str) -> float:
    s = s.replace("$", "").replace(",", "").strip()
    k = s[-1:].lower() == "k"
    return float(s.rstrip("kK")) * (1000 if k else 1)


def _period(p: Optional[str], lo: float) -> str:
    p = (p or "").lower()
    if p in ("hour", "hr"):
        return "hour"
    if p in ("month",):
        return "month"
    if p in ("week",):
        return "week"
    if p in ("day",):
        return "day"
    if p in ("year", "yr", "annum", "annually"):
        return "year"
    return "hour" if lo < 300 else "year"  # không ghi kỳ trả: số nhỏ = theo giờ


def extract_salary(text: str) -> Optional[Dict]:
    """{min, max, currency, period} — khoảng đầu tiên hợp lệ (USD $... hoặc VND triệu)."""
    for m in _SAL_RE.finditer(text):
        lo = _num(m.group(1))
        hi = _num(m.group(2)) if m.group(2) else lo
        if lo < 7 or hi < lo or hi > 2_000_000:  # "$5 gift card", số lạ
            continue
        return {"min": lo, "max": hi, "currency": "USD", "period": _period(m.group(3), lo)}
    m = _VND_RE.search(text)
    if m:
        lo, hi = (float(x.replace(",", ".")) * 1e6 for x in m.groups()[:2])
        return {"min": lo, "max": hi, "currency": "VND", "period": "month"}
    m = _USD_RANGE_RE.search(text)
    if m:
        lo, hi = _num(m.group(1)), _num(m.group(2))
        if 100 <= lo <= hi:
            return {"min": lo, "max": hi, "currency": "USD", "period": "month" if hi < 30000 else "year"}
    return None


_COL_NUM = re.compile(r"(\d[\d,.]*)\s*(tr|triệu|m)?\b", re.IGNORECASE)


def parse_salary_column(s: Optional[str]) -> Optional[Dict]:
    """Cột salary của itviec/vietnamworks ("10tr-15tr ₫/tháng", "800 - 2,000 USD", "Up to 20m VND", "Từ 10tr"):
    đáng tin hơn trích từ mô tả (chỉ ~1/4 mô tả có lương). Không có số ("Thương lượng") -> None."""
    nums = _COL_NUM.findall(s or "")
    if not nums:
        return None
    low = s.lower()
    vnd = any(u for _, u in nums) or "₫" in s or "vnd" in low
    vals = []
    for n, u in nums[:2]:
        n = n.rstrip(".,")
        v = float(n.replace(".", "").replace(",", "") if re.fullmatch(r"\d{1,3}([.,]\d{3})+", n) else n.replace(",", "."))
        if vnd and v < 1000:
            v *= 1e6  # "30-40 ₫/tháng", "25tr" = triệu
        elif vnd and not u and v < 1e6:
            return None  # "1,000-1,500 ₫/tháng": không rõ đơn vị (số VND đầy đủ "3.000.000" thì giữ)
        vals.append(v)
    lo, hi = (vals[0], vals[-1])
    if len(vals) == 1:
        lo, hi = (None, lo) if re.search(r"up to|tới|đến", low) else (lo, None) if re.search(r"từ|from", low) else (lo, lo)
    return {"min": lo, "max": hi, "currency": "VND" if vnd else "USD", "period": "month"}


def _first(rules, text) -> Optional[str]:
    return next((name for name, rx in rules if re.search(rx, text, re.IGNORECASE)), None)


def extract_metadata(title: str, description: str, sections: Optional[List[Tuple[str, str]]] = None) -> Dict:
    """Metadata bằng luật; sections = kết quả split_sections (tái dùng, không tách lại)."""
    sections = sections if sections is not None else split_sections(description)
    by = {}
    for g, t in sections:
        by[g] = f"{by.get(g, '')} {t}"
    full = f"{title} {description}"
    req = by.get("requirements", "") or full
    pay_text = by.get("benefits", "") + " " + full  # mục quyền lợi trước
    years = [int(y) for y in _YEARS_RE.findall(req) if 0 < int(y) <= 30]
    meta = {
        "employment_type": _first(_EMP, f"{title} {by.get('benefits', '')} {by.get('summary', '')}") or _first(_EMP, full),
        "work_mode": _first(_MODE, f"{title} {by.get('summary', '')} {by.get('benefits', '')}") or _first(_MODE, full),
        "years_required": min(years) if years else None,
        "education": _first(_EDU, req),
        "salary": extract_salary(pay_text),
        "sections": sorted({g for g, _ in sections}),
    }
    return meta
