"""
suggest.py
-----------
Gợi ý khi người dùng sửa hồ sơ ở bước kiểm tra (vòng phản hồi): đúng chính tả và đúng CÁCH GỌI của nhà tuyển dụng
-> tăng khớp nguyên văn với yêu cầu job (agent/explain.SkillMatcher ưu tiên khớp nguyên văn), và nhãn phản hồi sạch hơn.

Từ điển (nạp 1 lần, làm mới sau khi crawl):
  kỹ năng : yêu cầu đã trích của job (job_skills) + kỹ năng trang tuyển dụng gắn (source_skills, ITviec / VietnamWorks,
            có tiếng Việt) + từ vựng kỹ năng của thầy (agent/resources/hr_vocab.json, đã lọc mục không phải kỹ năng).
            Điểm = số tin yêu cầu kỹ năng đó.
  chức danh: tiêu đề gốc (bỏ phần chi nhánh sau " - ") xuất hiện >= 3 tin + mọi tiêu đề tin VN mới crawl.
So khớp không phân biệt hoa-thường / dấu tiếng Việt ("ke toan" -> "Kế toán"), ưu tiên đầu cụm > đầu từ > chứa;
gõ sai ("Pyhton") -> rapidfuzz khi khớp chuỗi không đủ.
"""

from __future__ import annotations

import json
import math
import re
import threading
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Tuple

_lock = threading.Lock()
_vocab: Dict[str, List[Tuple[str, str, int]]] = {}   # kind -> [(hiển thị, dạng gập, số tin)]


def fold(s: str) -> str:
    """Chữ thường, bỏ dấu tiếng Việt (đ -> d), gom khoảng trắng."""
    s = unicodedata.normalize("NFD", str(s).replace("đ", "d").replace("Đ", "D"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").casefold()
    return " ".join(re.sub(r"[^\w+#./ -]", " ", s).split())


def base_title(title: str) -> str:
    """Tiêu đề gốc: bỏ chi nhánh / địa điểm ("Assistant Manager - Mosaic", "Data Analyst-IL", "Nurse (Nights)")."""
    t = re.split(r"\s+[-–|]\s+|\(|,|/\s", str(title or ""))[0]
    return re.sub(r"\s*-\s*[A-Z][A-Za-z]$", "", t).strip()   # đuôi bang Mỹ: "-IL", "-Tx"


def _pick_display(variants: Counter) -> str:
    """Cách viết gặp nhiều nhất (ưu tiên có viết hoa chữ đầu khi hoà)."""
    return max(variants.items(), key=lambda kv: (kv[1], kv[0][:1].isupper()))[0]


def _build() -> Dict[str, List[Tuple[str, str, int]]]:
    import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
    from agent.explain import filter_requirements
    from agent.hr_reasoning import base_vocab
    from db import get_db_connection

    skills: Dict[str, Counter] = {}
    titles: Dict[str, Counter] = {}

    def add(store, name, n=1):
        name = " ".join(str(name).split()).strip(" .;,-")
        if 2 <= len(name) <= 60:
            store.setdefault(fold(name), Counter())[name] += n

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT x, count(*) FROM job_postings, jsonb_array_elements_text(job_skills) x "
                        "WHERE job_skills IS NOT NULL GROUP BY 1;")
            for name, n in cur.fetchall():
                add(skills, name, n)
            cur.execute("SELECT to_regclass('job_postings') IS NOT NULL AND EXISTS (SELECT 1 FROM information_schema.columns "
                        "WHERE table_name = 'job_postings' AND column_name = 'source_skills');")
            if cur.fetchone()[0]:
                cur.execute("SELECT x, count(*) FROM job_postings, jsonb_array_elements_text(source_skills) x "
                            "WHERE source_skills IS NOT NULL GROUP BY 1;")
                for name, n in cur.fetchall():
                    add(skills, name, n)
                cur.execute("SELECT title, count(*) FROM job_postings WHERE source IS NOT NULL GROUP BY 1;")
                for name, n in cur.fetchall():
                    add(titles, base_title(name), n + 2)   # tin VN mới crawl: luôn có mặt dù ít tin
            cur.execute("SELECT title, count(*) FROM job_postings WHERE source IS NULL GROUP BY 1;")
            for name, n in cur.fetchall():
                add(titles, base_title(name), n)
    finally:
        conn.close()
    for name in filter_requirements(list(base_vocab())):  # bỏ "5 years experience", "work ethic"...
        if not re.match(r"^\d", name):
            add(skills, name, 1)
    titles = {k: v for k, v in titles.items() if sum(v.values()) >= 3}
    out = {}
    for kind, store in (("skill", skills), ("title", titles)):
        out[kind] = sorted(((_pick_display(v), k, sum(v.values())) for k, v in store.items()), key=lambda t: -t[2])
    return out


def vocab(kind: str) -> List[Tuple[str, str, int]]:
    with _lock:
        if not _vocab:
            _vocab.update(_build())
        return _vocab.get(kind, [])


def reset() -> None:
    """Làm mới từ điển (sau khi crawl / trích thêm kỹ năng)."""
    with _lock:
        _vocab.clear()


def suggest(kind: str, q: str, limit: int = 8, exclude: Optional[List[str]] = None) -> List[Dict]:
    """[{text, count, match}] — match: prefix | word | contains | fuzzy."""
    fq = fold(q)
    if len(fq) < 1:
        return []
    skip = {fold(x) for x in exclude or []}
    items = vocab(kind)
    ranked: List[Tuple[float, str, int, str]] = []
    for disp, f, n in items:
        if f in skip:
            continue
        if f.startswith(fq):
            tier, kindm = 3, "prefix"
        elif f" {fq}" in f" {f}":
            tier, kindm = 2, "word"
        elif len(fq) >= 3 and fq in f:
            tier, kindm = 1, "contains"
        else:
            continue
        ranked.append((tier + math.log1p(n) / 10 - len(f) / 1000, disp, n, kindm))
    ranked.sort(key=lambda t: -t[0])
    out = [{"text": d, "count": n, "match": m} for _, d, n, m in ranked[:limit]]
    if len(out) < limit and len(fq) >= 3:  # gõ sai: rapidfuzz trên dạng gập
        from rapidfuzz import fuzz, process

        seen = {fold(o["text"]) for o in out} | skip
        choices = {f: (d, n) for d, f, n in items if f not in seen}
        for f, score, _ in process.extract(fq, list(choices), scorer=fuzz.WRatio, limit=limit * 3, score_cutoff=82):
            d, n = choices[f]
            out.append({"text": d, "count": n, "match": "fuzzy", "score": round(score)})
            if len(out) >= limit:
                break
    return out


def canonical(kind: str, text: str) -> Optional[str]:
    """Cách viết chuẩn nếu text trùng (bỏ dấu / hoa-thường) một mục trong từ điển."""
    f = fold(text)
    return next((d for d, ff, _ in vocab(kind) if ff == f), None)


def check(kind: str, text: str) -> Dict:
    """{text, known, canonical?, suggestion?}: có trong từ điển không; không có thì gợi ý gần nhất (gõ sai)."""
    can = canonical(kind, text)
    if can:
        return {"text": text, "known": True, "canonical": can}
    top = [s for s in suggest(kind, text, 3) if s["match"] in ("fuzzy", "prefix")]
    return {"text": text, "known": False, "suggestion": top[0]["text"] if top else None}


def related_skills(title: str, limit: int = 12, exclude: Optional[List[str]] = None) -> List[Dict]:
    """Kỹ năng hay được yêu cầu cho chức danh này (đếm trên các tin có tiêu đề chứa chức danh) -> gợi ý thêm vào hồ sơ."""
    import agent.nodes  # noqa: F401
    from db import get_db_connection

    title = " ".join(str(title or "").split())[:80]
    if len(title) < 3:
        return []
    skip = {fold(x) for x in exclude or []}
    ft = f" {fold(title)} "
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT coalesce(job_skills, '[]'::jsonb) || coalesce(source_skills, '[]'::jsonb) FROM job_postings "
                        "WHERE title ILIKE %s AND (job_skills IS NOT NULL OR source_skills IS NOT NULL) LIMIT 400;",
                        (f"%{title}%",))
            rows = [r[0] for r in cur.fetchall()]
    finally:
        conn.close()
    cnt: Dict[str, Counter] = {}
    for arr in rows:
        for s in {str(x) for x in arr or []}:
            # bỏ thẻ trùng chính chức danh ("Kế Toán Tổng Hợp", "Kế toán" khi tìm "Kế toán tổng hợp")
            if fold(s) not in skip and f" {fold(s)} " not in ft and 2 <= len(s) <= 60:
                cnt.setdefault(fold(s), Counter())[s] += 1
    top = sorted(cnt.values(), key=lambda c: -sum(c.values()))[:limit]
    return [{"text": _pick_display(c), "count": sum(c.values()), "of": len(rows)} for c in top if sum(c.values()) >= 2]
