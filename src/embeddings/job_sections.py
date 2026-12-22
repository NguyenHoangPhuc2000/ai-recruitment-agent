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
# Phiên bản luật metadata, ghi vào payload Qdrant ("meta_version"). ĐỔI luật bên dưới -> tăng giá trị này, rồi chạy
# `python -m embeddings.retrieval.qdrant_jobs refresh-meta` (hoặc nút trên /admin) để job đã nạp nhận metadata mới (không nhúng lại).
META_VERSION = "2026-10-15.2"

# Sửa 2026-10-15 theo lỗi đo trên 100 JD gán tay (eval_job_metadata), kiểm lại trên 30 JD holdout gán trước khi sửa:
# từ khoá trơn bắt nhầm câu khác nghĩa ("contract negotiation", "remote locations", "hybrid of a writer", "Scrum Master")
# -> trong tiêu đề vẫn bắt lỏng, trong thân bài chỉ bắt cụm có nghĩa loại việc / chế độ làm việc.
_EMP_TITLE = [("internship", r"\bintern(?:ship)?\b|thực tập|\bthuc tap\b"), ("part-time", r"\bpart[- ]time\b|bán thời gian"),
              ("contract", r"\bcontract(?:or)?\b|\bcth\b|\b1099\b|\bw2\b"),
              ("temporary", r"\btemporary\b|\btemp\b|\bseasonal\b|thời vụ"), ("per-diem", r"\bper[- ]diem\b|\bprn\b"),
              ("full-time", r"\bfull[- ]?time\b|toàn thời gian")]
_EMP_BODY = [
    ("internship", r"\binternship (?:position|program|role|opportunit)|\bpaid internship|\b(?:this|the) internship\b|"
                   r"thực tập sinh|vị trí thực tập"),
    ("part-time", r"\bpart[- ]time (?:position|role|job|opportunit|hours|schedule|employment)|\bthis is a part[- ]time|"
                  r"\b(?:job|employment|work|position) type\s*:?\s*part[- ]time|bán thời gian"),
    ("contract", r"\b(?:job|employment|hire|work|position) type\s*:?\s*contract|\(contract\)|"
                 r"\bcontract(?:[- ]to[- ]hire| position| role| job| assignment| basis| opportunity| engagement)\b|"
                 r"\b(?:long|short)[- ]term contract\b|\b\d+(?:\s*-\s*\d+)?[- ]?(?:month|week)s? (?:contract|cth)\b|"
                 r"\bcth\b|\bw2 contract|\bc2c\b|\b1099\b|\bterms?\s*[-:]\s*contract\b|hợp đồng (?:thời vụ|ngắn hạn|cộng tác)"),
    ("temporary", r"\btemporary\b(?!\s+(?:disability|housing|accommodation|layoff|worker))|\btemp[- ]to[- ]hire\b|"
                  r"\bseasonal (?:position|role|job|employment|associate)|thời vụ"),
    ("per-diem", r"\bper[- ]diem\b(?!\s+(?:allowance|rate|reimburs|pay))|\bprn\b"),
    ("full-time", r"\b(?:job|employment|work|position) type\s*:?\s*full[- ]?time|"
                  r"\bfull[- ]?time (?:position|role|job|opportunit|employment|permanent|,\s*permanent)|"
                  r"\bthis (?:is an? )?full[- ]?time|\bfull[- ]?time\s*/\s*permanent|toàn thời gian")]
_MODE = [  # hybrid trước remote: "2 WFH days/week" là hybrid
    ("hybrid", r"\bhybrid (?:position|role|work\w*|model|schedule|arrangement|environment|setup|policy|opportunit)|"
               r"\bhybrid\s*[(\-–:|/]|\(hybrid\)|/\s*hybrid\b|"
               r"\b(?:work(?:place)? (?:type|model|arrangement)|location type)\s*:?\s*hybrid|onsite hybrid|"
               r"\d\s*(?:x|days?)\s*(?:a|per|/)?\s*week\s*(?:in|at)\s*(?:the\s*)?office|"
               r"(?:wfh|work from home|làm việc (?:tại|từ) nhà)[^.\n]{0,25}\d+\s*(?:days?|ngày)|"
               r"\d+\s*(?:days?|ngày)[^.\n]{0,15}(?:wfh|work from home)|wfh and (?:in )?(?:the )?office"),
    # "remote work options", "T7 WFH" trong phúc lợi không phải chế độ làm việc -> không bắt "remote work" / "wfh" trơn
    ("remote", r"\b(?:fully|100%|completely|full)[- ]?remote\b|"
               r"\bremote (?:position|role|job|opportunit|first|-first|based|employee)|"
               r"\bwork(?:ing)? (?:remotely|from home|from anywhere)\b|\bopen to remote\b|\bfor remote\b|"
               r"(?:location|work(?:place)? (?:type|model)|location type|work(?:ing)? mode)\s*[-:]?\s*remote\b|\(remote\)|"
               r"\bremote\s*[/|)]|[/|(]\s*remote\b|\bor remote\b|\bis remote\b|làm việc từ xa"),
    ("onsite", r"\b(?:100%|fully|completely)\s*on[- ]?site\b|\bon[- ]?site (?:position|role|job|work\w*)|"
               r"\bfull[- ]time on[- ]?site\b|#onsite\b|(?:work(?:ing)? mode|location)\s*[-:]\s*(?:on[- ]?site|in[- ]person)|"
               r"\bwork(?:ing)? on[- ]?site\b|\bthis (?:is an? |position is |role is )?(?:on[- ]?site|in[- ]office|in[- ]person)\b|"
               r"\b(?:work(?:place)? (?:type|model)|location type|work location)\s*:?\s*(?:on[- ]?site|in[- ]person|in office)|"
               r"\(on[- ]?site\)|\bon[- ]?site\s*[-–]\s*\w|\bin[- ]office (?:position|role)|làm việc tại văn phòng")]
# Bằng cấp: bậc thấp -> cao. Lấy bậc THẤP NHẤT được yêu cầu (bằng tối thiểu), bỏ bằng gắn "preferred / plus / ưu tiên"
# — trước đây ưu tiên bậc cao nên "MBA preferred" thắng "Bachelor's required".
_EDU = [("high school", r"\bhigh school\b|\bhs diploma\b|\bged\b|trung học"),
        ("associate", r"\bassociate'?s?’?s? degree|cao đẳng"),
        ("bachelor", r"\bbachelor'?’?s?\b|\bbaccalaureate\b|\bb\.?s\.? degree|\bb\.?a\.? degree|\bba\s*/\s*bs\b|"
                     r"\bbs\s*/\s*ba\b|\bbsc\b|\bb\.s\.|\bundergraduate degree|\b4[- ]year (?:college |university )?degree|"
                     r"đại học|cử nhân|\bđh\b"),
        ("master", r"\bmaster'?’?s?\s+(?:degree|of|in)\b|\bmba\b|\bmsc\b|\bm\.s\.(?= |$)|\bms degree|thạc sĩ"),
        ("phd", r"\bph\.?d\b|\bdoctora(?:te|l)\b|tiến sĩ")]
_EDU_RANK = {name: i for i, (name, _) in enumerate(_EDU)}
# "preferred" chỉ tính khi gắn với chính bằng đó: 30 ký tự trước (vd "Preferred: MBA", "ưu tiên ... đại học") hoặc tới dấu
# câu kế tiếp ("Master's degree preferred"). Cả câu thì sai: "Ideal Skills:BA/BS ..." là tiêu đề mục, bằng vẫn bắt buộc.
# "or equivalent experience" vẫn tính là có yêu cầu bằng (quy ước nhãn 100 JD).
_PREF_BEFORE = re.compile(r"prefer|nice to have|a plus|\bbonus\b|ưu tiên|lợi thế|điểm cộng|desired", re.IGNORECASE)
_PREF_AFTER = re.compile(r"prefer|a plus|\bplus\b|nice to have|desirable|highly regarded|advantage|beneficial|ưu tiên|"
                         r"lợi thế|điểm cộng", re.IGNORECASE)
_SENT = re.compile(r"(?<=[.;•\n])|(?<=[a-z0-9)])(?=[A-Z][a-z])")  # LinkedIn dính câu: "...experienceBachelor's degree"
_MONEY = r"\$\s?\d[\d,]*(?:\.\d+)?\s?[kK]?"
_SAL_RE = re.compile(rf"({_MONEY})(?:\s*(?:-|–|to)\s*({_MONEY}))?\s*(?:/|per|an|a)?\s*"
                     r"(hour|hr|year|yr|annum|annually|month|week|day)?", re.IGNORECASE)
_VND_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:-|–|đến)\s*(\d+(?:[.,]\d+)?)\s*(triệu|tr|million)", re.IGNORECASE)
_USD_RANGE_RE = re.compile(r"(?:upto|up to|tới)?\s*(\d[\d,]*)\s*(?:-|–)\s*(\d[\d,]*)\s*(?:usd|\$)", re.IGNORECASE)
_USD_UPTO_RE = re.compile(r"(?:upto|up to|tới|đến)\s*(\d[\d,]*)\s*(?:usd|\$)", re.IGNORECASE)  # "Lương Up To 800$"
# Số năm: bỏ tuổi ("18 years of age"), loại bằng ("2-year degree"), số thập phân ("1.5 năm" trước đây ra 5)
_YEARS_RE = re.compile(r"(?<![\d,])(?<!\d\.)(\d{1,2}(?:[.,]5)?)\s*\+?\s*(?:-|–|to)?\s*(?:\d{1,2}\s*)?\+?\s*(?:years?|yrs?|năm)\b"
                       r"(?![\s'’]*(?:of\s+age|old|age))"
                       r"(?![\s-]*(?:[a-z]+\s+){0,2}(?:degree|program|diploma|college))",  # "4 year engineering degree"
                       re.IGNORECASE)
_MONTHS_RE = re.compile(r"(?:kinh nghiệm|experience)[^.\n]{0,20}?(?<!\d)(\d{1,2})\s*(?:tháng|months?)\b|"
                        r"(?<!\d)(\d{1,2})\s*(?:tháng|months?)\s*(?:of\s+)?(?:kinh nghiệm|experience)", re.IGNORECASE)
_SUB_REQ = re.compile(r"(?:including|of which|with at least|trong đó|in which)\s*(?:(?:at least|ít nhất|tối thiểu)\s*)?$",
                      re.IGNORECASE)
_OR_RE = re.compile(r"\bor\b|hoặc", re.IGNORECASE)
_WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_WORD_YEARS_RE = re.compile(rf"\b({'|'.join(_WORD_NUM)})\s*(?:\(\d+\)\s*)?\+?\s*(?:years?)\b(?![\s'’]*(?:of\s+age|old))",
                            re.IGNORECASE)
# "one of the following: ... 5 years ... 8 years ... 12 years" = danh sách phương án dù không có chữ "or"
_ONE_OF_RE = re.compile(r"one of the following|any of the following|either of the following|một trong (?:các|những)",
                        re.IGNORECASE)
# tuổi / lịch sử công ty ("for more than 30 years", "company with over 25 years", "10 years in a row") và tần suất
# ("1 lần / 1 năm") không phải yêu cầu kinh nghiệm
_YEARS_CTX_BEFORE = re.compile(r"(?:\bfor (?:over |more than |nearly |almost )?|\bcompany\b[^.]{0,20}|\bfounded\b[^.]{0,20}|"
                               r"\b(?:has|have) been\b[^.]{0,30}|/\s*|\blần\s*/?\s*|\bper\s+|\bmỗi\s+|\bevery\s+)$",
                               re.IGNORECASE)
_YEARS_CTX_AFTER = re.compile(r"^[^.;]{0,25}\bin a row\b", re.IGNORECASE)
# "1-2 years ... preferred" là không bắt buộc; nhưng "3-5 years, preferably at a law firm", "2 năm, ưu tiên ..." thì vẫn
# bắt buộc -> chỉ xét cụm ngay sau số năm (tới dấu phẩy / ngoặc) và phần trước số trong CÙNG câu
_YEARS_PREF = re.compile(r"\b(?:preferred|a plus|nice to have)\b|lợi thế|điểm cộng", re.IGNORECASE)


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
        if m.group(2) and m.group(2).strip()[-1:] in "kK" and m.group(1).strip()[-1:] not in "kK" and lo * 1000 <= hi:
            lo *= 1000  # "$100-$110k": k chỉ ghi ở đầu sau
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
    m = _USD_UPTO_RE.search(text)
    if m and 100 <= _num(m.group(1)) < 30000:
        return {"min": None, "max": _num(m.group(1)), "currency": "USD", "period": "month"}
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
    if not vnd and "usd" not in low and "$" not in s and max(vals) >= 1e5:
        vnd = True  # "3.000.000 per month": lương tháng USD không tới 100k -> VND
    lo, hi = (vals[0], vals[-1])
    if len(vals) == 1:
        lo, hi = (None, lo) if re.search(r"up to|tới|đến", low) else (lo, None) if re.search(r"từ|from", low) else (lo, lo)
    return {"min": lo, "max": hi, "currency": "VND" if vnd else "USD", "period": "month"}


def _first(rules, text) -> Optional[str]:
    return next((name for name, rx in rules if re.search(rx, text, re.IGNORECASE)), None)


def _education(req: str) -> Optional[str]:
    """Bằng tối thiểu bắt buộc: bậc thấp nhất trong các bằng không gắn "preferred / plus / ưu tiên"."""
    found = []
    for sent in _SENT.split(req):
        for name, rx in _EDU:
            for m in re.finditer(rx, sent, re.IGNORECASE):
                after = re.split(r"[,.;:(]", sent[m.end():m.end() + 80], maxsplit=1)[0]
                if not (_PREF_BEFORE.search(sent[max(0, m.start() - 30):m.start()]) or _PREF_AFTER.search(after)):
                    found.append(name)
    return min(found, key=_EDU_RANK.get) if found else None


def _years(req: str) -> Optional[float]:
    """Số năm tối thiểu: bỏ yêu cầu phụ ("5+ years, including 3+ years supervision" -> 5); các số nối bằng "or / hoặc"
    là phương án thay thế -> lấy nhỏ nhất trong nhóm; các nhóm cùng phải đạt -> lấy lớn nhất."""
    hits = [(m.start(), m.end(), float(m.group(1).replace(",", "."))) for m in _YEARS_RE.finditer(req)]
    hits += [(m.start(), m.end(), float(_WORD_NUM[m.group(1).lower()])) for m in _WORD_YEARS_RE.finditer(req)]
    hits += [(m.start(), m.end(), int(m.group(1) or m.group(2)) / 12) for m in _MONTHS_RE.finditer(req)]

    def keep(p: int, e: int, y: float) -> bool:
        before, after = req[max(0, p - 40):p], req[e:e + 80]
        clause = re.split(r"[.;,(\n]", after, maxsplit=1)[0]
        same_sent = re.split(r"[.;\n]", before)[-1][-25:]
        return (0 < y <= 30 and not _SUB_REQ.search(before) and not _YEARS_CTX_BEFORE.search(before)
                and not _YEARS_CTX_AFTER.search(after) and not _YEARS_PREF.search(clause)
                and not _YEARS_PREF.search(same_sent))

    hits = sorted((p, y) for p, e, y in hits if keep(p, e, y))
    one_of = _ONE_OF_RE.search(req)
    if one_of:  # mọi số sau "one of the following" là phương án thay thế của nhau
        alt = [y for p, y in hits if p > one_of.start()]
        hits = [(p, y) for p, y in hits if p <= one_of.start()] + ([(one_of.start(), min(alt))] if alt else [])
    groups: List[List[float]] = []
    for i, (p, y) in enumerate(hits):
        between = req[hits[i - 1][0]:p] if i else ""
        if groups and len(between) < 300 and _OR_RE.search(between):
            groups[-1].append(y)
        else:
            groups.append([y])
    return max(min(g) for g in groups) if groups else None


def extract_metadata(title: str, description: str, sections: Optional[List[Tuple[str, str]]] = None) -> Dict:
    """Metadata bằng luật; sections = kết quả split_sections (tái dùng, không tách lại)."""
    sections = sections if sections is not None else split_sections(description)
    by = {}
    for g, t in sections:
        by[g] = f"{by.get(g, '')} {t}"
    full = f"{title} {description}"
    req = by.get("requirements", "") or full
    pay_text = by.get("benefits", "") + " " + full  # mục quyền lợi trước
    meta = {
        "employment_type": (_first(_EMP_TITLE, title) or _first(_EMP_BODY, f"{by.get('benefits', '')} {by.get('summary', '')}")
                            or _first(_EMP_BODY, full)),
        "work_mode": _first(_MODE, f"{title} {by.get('summary', '')} {by.get('benefits', '')}") or _first(_MODE, full),
        "years_required": _years(req) or (_years(full) if req != full else None),
        "education": _education(req) or (_education(full) if req != full else None),
        "salary": extract_salary(pay_text),
        "sections": sorted({g for g, _ in sections}),
    }
    return meta


# --------------------------------------------------------------------------
# Bộ lọc gợi ý theo metadata (web: loại việc, chế độ làm việc, bằng cấp, có ghi lương). Qdrant lọc trên payload
# (qdrant_jobs.qdrant_filter); pgvector (dự phòng khi Qdrant lỗi) không có các cột này -> meta_matches lọc sau.
# --------------------------------------------------------------------------
EMPLOYMENT_TYPES = tuple(name for name, _ in _EMP_TITLE)
WORK_MODES = tuple(name for name, _ in _MODE)
EDU_LEVELS = tuple(name for name, _ in _EDU)  # thấp -> cao
META_FILTER_KEYS = ("employment_type", "work_mode", "education", "has_salary")


def edu_allowed(max_education: str) -> Tuple[str, ...]:
    """Bằng job được phép yêu cầu khi ứng viên có `max_education` (job không ghi bằng luôn được giữ)."""
    return EDU_LEVELS[:EDU_LEVELS.index(max_education) + 1]


def meta_matches(meta: Dict, filters: Optional[Dict]) -> bool:
    """meta: payload Qdrant (salary_currency) hoặc extract_metadata (salary). Tin không ghi loại việc / chế độ làm việc
    KHÔNG qua bộ lọc đó (lọc = chỉ tin ghi rõ); không ghi bằng cấp thì qua bộ lọc bằng cấp."""
    f = filters or {}
    if f.get("employment_type") and meta.get("employment_type") != f["employment_type"]:
        return False
    if f.get("work_mode") and meta.get("work_mode") != f["work_mode"]:
        return False
    if f.get("education") and meta.get("education") and meta["education"] not in edu_allowed(f["education"]):
        return False
    if f.get("has_salary") and not (meta.get("salary_currency") or meta.get("salary")):
        return False
    return True
