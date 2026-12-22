"""Đọc kỹ năng trong CV bằng luật, bổ trợ LLM: CV hay rải kỹ năng ở nhiều chỗ (mục Skills, "Additional information", dòng
"Databases: MySQL, Oracle" giữa phần kinh nghiệm) mà LLM thường chỉ chép một chỗ, có khi kèm tiêu đề mục và câu tự khen.
Luật viết trên DataTurks train."""
from __future__ import annotations

import html
import re
from typing import List

_MAX_WORDS = 5
# "Technical Skills", "KEY SKILLS:", "Skill set", "Core Competencies", "Kỹ năng chuyên môn" (cả dòng, hoặc phần trước dấu hai chấm)
_SKILL_HEAD = re.compile(
    r"(?:(?:technical|key|computer|other|core|it|professional|personal|soft|additional|project|specific|functional|software|main|primary|sap|fico|\W)+\s*)?"
    r"(?:skills?(?:\s*sets?)?(?:\s*(?:and|&)\s*\w+)?|competenc(?:y|ies)|proficienc(?:y|ies)|expertise|kỹ năng(?: \w+){0,2})", re.I)
# Tên nhóm đứng trước danh sách: "Databases: ...", "Operating Systems Windows, Linux"
_GROUP = (r"(?:(?:programming|scripting|web|markup|query|operating|application|app|version|source|build|testing|test|bug|defect|reporting|"
          r"monitoring|project|cloud|ci|cd|ci/cd|etl|bi|network|networking|database|big|data|front[- ]?end|back[- ]?end|development|design|"
          r"configuration|management|control|tracking|mobile|enterprise|java|log|office|other|software|hardware)[\s/&]+){0,3}"
          r"(?:languages?|databases?|data ?bases?|rdbms|tools?|technolog(?:y|ies)|frameworks?|platforms?|systems?|o\.?s\.?|servers?|"
          r"middlewares?|ides?|librar(?:y|ies)|packages?|protocols?|scripts?|scripting|concepts?|utilities|containerization|cloud|"
          r"methodolog(?:y|ies)|environments?|software|hardware|networking|management|control|ngôn ngữ(?: lập trình)?|công cụ|cơ sở dữ liệu)")
_GROUP_LINE = re.compile(rf"\W*{_GROUP}(?:\s+(?:used|known|worked on))?\s*[:–]\s*(?=\S)", re.I)
_GROUP_BARE = re.compile(rf"\W*{_GROUP}\s+(?=[A-Z])", re.I)
_PREFIX = re.compile(r"[^:()]{2,45}?\s*:\s*(?=\S)")
_YEARS = re.compile(r"\(\s*(?:less than )?\d*\+?\s*(?:years?|months?|năm|tháng)[^)]*\)|\(\s*less than\b.*$", re.I)
_EDGE = " \t.,;:*•·–—-➢❖✓►▪●\x95\uf0b7\"'"
_CONTACT = re.compile(r"@|https?:|www\.|\.com\b", re.I)
_END = re.compile(r"(?:links?|work experience|employment.*|projects? .{3,25}|certifications?(?:/licenses)?|publications?|personal (?:details|traits|profile)|declaration|(?:roles?.{0,5})?responsibilit(?:y|ies))\W*", re.I)
_DEGREE = re.compile(r"\b(?:bachelor|master of|diploma|university|college|school|cử nhân|thạc sĩ|đại học|cao đẳng)", re.I)
_SENTENCE = re.compile(r"\b(?:to|the|is|are|was|were|have|has|with|who|which|my|that|from|by|as|năm kinh nghiệm)\b", re.I)
_NOISE = re.compile(r"(?:additional|personal|contact) information|others?|etc|(?:\w+ )?(?:strengths?|strenghts?|traits|achievements?|qualifications?)|(?:\w+ )?responsibilit(?:y|ies)|areas? of interests?|hobbies|"
                    r"roles?|duration|clients?|projects?|description|team size|none|and|or|ms|software|management|operations?|platforms?|tools?|languages?|concepts?|"
                    r"công cụ(?: (?:&|và) phần mềm)?|operating systems?|domain know\w+|\w+ details|\d*\s*(?:years?|months?)|(?:present|till|since)\b.*|\W*", re.I)


def _too_long(s: str, extra: int = 0) -> bool:
    """Quá dài để là một kỹ năng (không tính phần trong ngoặc). Tiếng Việt viết rời từng âm tiết nên giới hạn gấp đôi."""
    n = len(re.sub(r"\(.*?\)", "", s).split())
    return n > (_MAX_WORDS + extra) * (2 if re.search(r"[à-ýăđĩũơưạ-ỹ]", s.lower()) else 1)


def clean_skill(s: str) -> str:
    """Một mục kỹ năng: bỏ dấu đầu dòng, "(4 years)", tên nhóm "Database: ", ngoặc lẻ; "" nếu là tiêu đề mục hoặc câu dài."""
    s = _YEARS.sub(" ", str(s))
    s = re.sub(r"^(?:and|or|và)\s+", "", _PREFIX.sub("", " ".join(s.split()).strip(_EDGE), count=1), flags=re.I)
    if s.count("(") > s.count(")"):
        s = s.rsplit("(", 1)[0] if s.rstrip().endswith("(") else s + ")"
    elif s.count(")") > s.count("("):
        s = s.replace(")", " ")
    s = " ".join(s.split()).strip(_EDGE)
    if (_NOISE.fullmatch(s) or _SKILL_HEAD.fullmatch(s) or not re.search(r"[^\W\d_]", s) or len(s) > 60
            or _too_long(s)):
        return ""
    return s


def _split(line: str) -> List[str]:
    """Tách theo , ; | • nhưng không tách trong ngoặc: "React (Hooks, Context), Vue"."""
    out, cur, depth = [], "", 0
    for c in line:
        depth = depth + 1 if c in "([" else max(0, depth - 1) if c in ")]" else depth
        if c in ";|•·" or (c == "," and not depth):
            out.append(cur)
            cur = ""
        else:
            cur += c
    return out + [cur]


def _items(line: str) -> List[str]:
    line = _GROUP_BARE.sub("", line, count=1) if "," in line and ":" not in line else line
    parts = [" ".join(p.split()) for p in _split(_YEARS.sub(" ", line))]
    if any(_too_long(_PREFIX.sub("", p, count=1), 2) for p in parts):   # có vế dài = văn xuôi, các vế ngắn chỉ là mảnh câu
        return []
    return [s for p in parts if (s := clean_skill(p)) and not _SENTENCE.search(s) and not _CONTACT.search(s)
            and not _DEGREE.search(s)]


def section_skills(text: str, headings: set) -> List[str]:
    """Kỹ năng ở mọi khối liệt kê: dưới tiêu đề kỹ năng (tới tiêu đề mục khác hoặc 3 dòng văn xuôi) và dòng "<tên nhóm>: a, b, c"."""
    lines = []
    for ln in (x.strip() for x in html.unescape(text).splitlines()):
        if lines and lines[-1].endswith("-") and lines[-1].count("(") > lines[-1].count(")"):
            lines[-1] += ln   # từ ghép trong ngoặc bị ngắt dòng: "(Data-" + "driven)"
        elif lines and ln and (lines[-1].endswith((",", "&", "/")) or 0 < lines[-1].count("(") - lines[-1].count(")") < 2 and len(lines[-1]) > 60):
            lines[-1] += " " + ln   # danh sách bị ngắt dòng
        elif ln:
            lines.append(ln)
    out, inside, prose = [], False, 0
    for ln in lines:
        key = ln.strip(_EDGE).lower()
        head, _, rest = ln.partition(":")
        if _SKILL_HEAD.fullmatch(head.strip(_EDGE)):
            inside, prose = True, 0
            out += _items(rest)
        elif key in headings or _END.fullmatch(ln) or (inside and "," not in ln and re.fullmatch(r"[A-Z][A-Z &/]{5,}:?", ln)):
            inside = False
        elif m := _GROUP_LINE.match(ln):
            out += _items(ln[m.end():])
        elif inside:
            got = _items(ln)
            prose = 0 if got else prose + 1
            inside = prose < 3
            out += got
    return out


def _key(s: str) -> str:
    return re.sub(r"[^\w+#]", "", s.lower())


def _group_titles(text: str) -> set:
    """Dòng "Digital & Performance:" ngay trên một danh sách là tên nhóm. Một từ ("Java:") thì có thể là kỹ năng thật nên giữ."""
    lines = [x.strip() for x in html.unescape(text).splitlines() if x.strip()]
    return {_key(a) for a, b in zip(lines, lines[1:]) if a.endswith(":") and " " in a and "," in b and len(_items(b)) > 1}


def merge_skills(llm: List[str], text: str, headings: set) -> List[str]:
    """Kỹ năng LLM đọc (đã làm sạch) trước, rồi phần luật tìm thêm; bỏ trùng không phân biệt hoa thường."""
    seen, out = _group_titles(text), []
    joined: List[str] = []
    for x in llm:   # LLM chép "(Data-" và "driven)" thành hai mục
        if joined and joined[-1].endswith("-") and joined[-1].count("(") > joined[-1].count(")"):
            joined[-1] += x
        else:
            joined.append(x)
    for s in [clean_skill(x) for x in joined] + section_skills(text, headings):
        k = _key(s)
        if k and k not in seen:
            seen.add(k)
            out.append(s)
    return out
