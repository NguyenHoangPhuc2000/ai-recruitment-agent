"""
career.py
----------
Gợi ý phát triển nghề nghiệp cho Agent CV -> Job (đề FA26AI45: "career development suggestions").
Cùng nguyên tắc với explain.py: CODE chọn gợi ý từ dữ kiện đã kiểm, không để LLM tự nghĩ ra kỹ năng / chức danh.

  1. skill_gaps  : gom kỹ năng còn thiếu của top-K job (đã lọc mục không phải kỹ năng), gộp mục gần nghĩa
                   (bge-m3, cùng ngưỡng MATCH_THRESHOLD với so khớp), xếp theo số job cần rồi theo thứ hạng job.
  2. next_paths  : chức danh ở CẤP TIẾP THEO (thang cấp độ LinkedIn trong job_postings.experience) gần CV nhất
                   theo vector (Qdrant); mỗi hướng lấy 1 tin đại diện, trích yêu cầu (cache/LLM như explain.py) và so với CV
                   -> "đã có X/Y, còn thiếu ...". Mọi chức danh là tin tuyển dụng thật trong DB.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

from agent.explain import MATCH_THRESHOLD, SkillMatcher, _ensure_paths, explain_jobs

LADDER = ["Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive"]
MAX_GAPS = 6
MIN_GAPS = 3
MAX_PATHS = 3
PATH_POOL = 40  # số tin gần CV nhất ở cấp tiếp theo để gom chức danh
PATH_CANDIDATES = 5  # chức danh khác nhau đem trích yêu cầu; giữ MAX_PATHS hướng có >= MIN_REQS yêu cầu
MIN_REQS = 3


def skill_gaps(report: List[Dict], matcher: Optional[SkillMatcher] = None,
               threshold: float = MATCH_THRESHOLD) -> List[Dict]:
    """report = final_ranking_report (đúng thứ hạng). Trả [{skill, aliases, n_jobs, jobs}] — skill là cách viết
    gặp nhiều nhất trong nhóm, jobs là chỉ số (0-based) các job cần nó."""
    occ = [(s, i) for i, r in enumerate(report) for s in dict.fromkeys(r.get("missing_skills") or [])]
    if not occ:
        return []
    freq = Counter(s for s, _ in occ)
    names = sorted(freq, key=lambda s: (-freq[s], s.lower()))
    emb = dict(zip(names, (matcher or SkillMatcher()).encode(names)))
    groups: List[Dict] = []
    for s in names:  # gộp tham lam: mục phổ biến làm đại diện
        g = next((g for g in groups if float(emb[s] @ emb[g["skill"]]) >= threshold
                  or s.lower() == g["skill"].lower()), None)
        if g is None:
            groups.append({"skill": s, "aliases": [], "jobs": set()})
        else:
            g["aliases"].append(s)
    for s, i in occ:
        next(g for g in groups if s == g["skill"] or s in g["aliases"])["jobs"].add(i)
    groups.sort(key=lambda g: (-len(g["jobs"]), -sum(1 / (i + 1) for i in g["jobs"]), g["skill"].lower()))
    # Mục chỉ 1 job cần hay là yêu cầu riêng của công ty ("Compliance with Aimbridge Hospitality standards")
    # -> chỉ dùng để bù khi có ít hơn MIN_GAPS mục được >= 2 job cần.
    shared = [g for g in groups if len(g["jobs"]) >= 2]
    keep = shared[:MAX_GAPS] if len(shared) >= MIN_GAPS else groups[:MIN_GAPS]
    return [{"skill": g["skill"], "aliases": g["aliases"], "n_jobs": len(g["jobs"]), "jobs": sorted(g["jobs"])}
            for g in keep]


# Chức danh CV -> cấp (từ khoá đầu tiên khớp). LLM-as-judge 2026-10-15: tư vấn cho budtender / giáo viên dạy thay
# "hướng tới Director" vì cấp chỉ theo số năm. Số năm vẫn là trần: "Manager" 1 năm KN không lên Mid-Senior.
_TITLE_LEVEL = [(r"\b(?:intern|internship|trainee|thực tập)", "Internship"),
                (r"\b(?:chief|ceo|cfo|coo|cto|president|vp|vice president|founder|owner)\b", "Executive"),
                (r"\b(?:director|head)\b|giám đốc", "Director"),
                (r"\b(?:manager|senior|sr\.?|lead|principal|supervisor|architect)\b|quản lý|trưởng", "Mid-Senior level"),
                (r"\b(?:specialist|analyst|engineer|accountant|coordinator|consultant|teacher|nurse|developer|"
                 r"designer|officer|advocate|expert|chef|inspector)\b|chuyên viên", "Associate"),
                (r"\b(?:assistant|associate|clerk|cashier|server|crew|attendant|budtender|helper|substitute|junior|"
                 r"jr\.?|representative|aide|worker|technician)\b|nhân viên", "Entry level")]


def title_level(title: Optional[str]) -> Optional[str]:
    t = str(title or "")
    return next((lv for p, lv in _TITLE_LEVEL if re.search(p, t, re.IGNORECASE)), None)


def current_level(years, report: List[Dict], title: Optional[str] = None) -> Optional[str]:
    """Cấp độ hiện tại = min(cấp theo số năm KN, cấp theo chức danh CV); Director / Executive chỉ khi chức danh ghi và
    >= 10 năm. Có một trong hai thì dùng cái đó; không có cả hai thì cấp gặp nhiều nhất trong top-K."""
    by_years = None
    try:
        y = float(years)
        # chỉ số năm thì tối đa Mid-Senior: Director / Executive cần chức danh (số năm từ khoảng ngày hay bị thổi phồng)
        by_years = next((lv for bound, lv in ((2, "Entry level"), (5, "Associate")) if y < bound), "Mid-Senior level")
    except (TypeError, ValueError):
        pass
    by_title = title_level(title)
    if by_years and by_title:
        return by_title if LADDER.index(by_title) > LADDER.index("Mid-Senior level") and y >= 10 else             min(by_years, by_title, key=LADDER.index)
    if by_years or by_title:
        return by_years or by_title
    levels = [r.get("experience_level") for r in report if r.get("experience_level") in LADDER]
    return Counter(levels).most_common(1)[0][0] if levels else None


def next_level(level: Optional[str]) -> Optional[str]:
    if level not in LADDER:
        return None
    return LADDER[min(LADDER.index(level) + 1, len(LADDER) - 1)]


def _base_title(title: str) -> str:
    """'Assistant Store Manager - Mosaic' -> 'assistant store manager' (bỏ địa điểm / chi nhánh sau ' - ', '(', ',')."""
    t = re.split(r"\s+[-–|]\s+|\(|,", title or "")[0]
    return re.sub(r"\s+", " ", t).strip().lower()


def jobs_at_level(query: str, level: str, k: int = PATH_POOL, filters: Optional[Dict] = None) -> List[Dict]:
    """Tin ở cấp `level` gần CV nhất, trong phạm vi bộ lọc của người dùng (market / lang / metadata). Cùng Qdrant collection
    "jobs" + hybrid dense/sparse như retrieve_jobs (payload "experience" đã index). Cùng query với retrieve_jobs
    (trừ khi đã đổi sang profile) -> vector lấy từ cache encode_query."""
    _ensure_paths()
    from qdrant_jobs import hybrid_search

    # giữ phạm vi + metadata người dùng chọn (remote, loại việc...); bỏ level (thay bằng cấp tiếp theo) và ngày đăng
    f = {k2: v for k2, v in (filters or {}).items()
         if k2 in ("market", "lang", "employment_type", "work_mode", "education", "has_salary")}
    return hybrid_search(query, k=k, filters={**f, "level": level})


def next_paths(query: str, level: str, cv: Dict, cv_text: str, exclude_titles: List[str],
               filters: Optional[Dict] = None) -> Dict:
    """Tối đa MAX_PATHS chức danh khác nhau ở `level`, gần CV nhất (ưu tiên tin có >= MIN_REQS yêu cầu).
    Trả {"paths": [...], "tokens": {...}}."""
    seen, picked, counts = {_base_title(t) for t in exclude_titles}, [], Counter()
    pool = jobs_at_level(query, level, filters=filters)
    for j in pool:
        counts[_base_title(j["title"])] += 1
    for j in pool:
        b = _base_title(j["title"])
        if b and b not in seen:
            seen.add(b)
            picked.append(j)
        if len(picked) == PATH_CANDIDATES:
            break
    if not picked:
        return {"paths": [], "tokens": {}}
    exp = explain_jobs(picked, cv, cv_text, verbalize=False)
    tokens = Counter()
    for r in exp:
        tokens.update(r["tokens"])
    paths = [{"title": j["title"], "level": level, "job_id": j["job_id"], "company": j.get("company"),
              "n_similar": counts[_base_title(j["title"])], "matched_skills": r["matched_skills"],
              "similar_skills": r["similar_skills"], "missing_skills": r["missing_skills"]} for j, r in zip(picked, exp)]
    # Tin chỉ trích được 1-2 yêu cầu ("Đã có 0/1") ít thông tin -> xếp sau, giữ thứ tự gần CV trong mỗi nhóm
    paths.sort(key=lambda p: len(p["matched_skills"]) + len(p["missing_skills"]) < MIN_REQS)
    return {"paths": paths[:MAX_PATHS], "tokens": dict(tokens)}
