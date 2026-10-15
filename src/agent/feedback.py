"""
feedback.py
------------
Vòng phản hồi từ người dùng: so hồ sơ máy đọc (cv_parser) với bản người dùng sửa ở review_profile -> nhãn đo độ
chính xác của bộ đọc CV trên CV THẬT, và (khi người dùng đồng ý) mẫu SFT cho lần fine-tune sau
(finetune/export_feedback_sft.py). In số đo: python -m agent.feedback

Chống nhãn bẩn: người dùng có thể thêm kỹ năng mình không có để được gợi ý tốt hơn. Vì vậy mỗi thay đổi kỹ năng được
đối chiếu với TEXT CV:
  added_in_text      thêm, có trong CV         -> máy bỏ sót (lỗi recall của parser)       — dùng làm nhãn
  added_not_in_text  thêm, không có trong CV   -> lời khai của người dùng (không phải lỗi parser) — KHÔNG làm nhãn
  removed_not_in_text xoá, không có trong CV   -> máy bịa (lỗi precision)                   — dùng làm nhãn
  removed_in_text    xoá, có trong CV          -> người dùng không muốn nêu (không chắc là lỗi) — không làm nhãn
Riêng tư: chỉ lưu text CV khi người dùng tích "cho phép dùng CV để cải thiện mô hình"; không thì chỉ lưu thống kê.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

FIELDS = ("title", "years_experience", "education", "skills")

_CREATE = """
CREATE TABLE IF NOT EXISTS cv_feedback (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ DEFAULT now(),
    parser_model TEXT,
    cv_source TEXT,
    changed TEXT[],
    original JSONB,
    edited JSONB,
    skill_diff JSONB,
    consent BOOLEAN DEFAULT FALSE,
    cv_text TEXT
);
"""


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).casefold())


def _in_text(skill: str, text: str) -> bool:
    """Có trong CV: khớp nguyên cụm (bỏ hoa-thường), hoặc khớp theo chữ-số liền (OCR hay mất khoảng trắng)."""
    if re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", text, re.IGNORECASE):
        return True
    k = _key(skill)
    return len(k) >= 3 and k in _key(text)


def skill_diff(original: List[str], edited: List[str], cv_text: str) -> Dict[str, List[str]]:
    o = {_key(s): s for s in original or []}
    e = {_key(s): s for s in edited or []}
    added = [e[k] for k in e if k not in o]
    removed = [o[k] for k in o if k not in e]
    return {"added_in_text": [s for s in added if _in_text(s, cv_text)],
            "added_not_in_text": [s for s in added if not _in_text(s, cv_text)],
            "removed_in_text": [s for s in removed if _in_text(s, cv_text)],
            "removed_not_in_text": [s for s in removed if not _in_text(s, cv_text)],
            "kept": [o[k] for k in o if k in e]}


def record(state: Dict[str, Any]) -> Dict[str, Any]:
    """Ghi 1 dòng cv_feedback từ state sau review_profile. Trả tóm tắt để ghi log / decisions."""
    import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
    from psycopg2.extras import Json

    import parsers.cv_parser as cvp
    from db import get_db_connection

    review = state.get("review") or {}
    text = state.get("cv_clean_text") or ""
    diff = skill_diff((review.get("original") or {}).get("skills"), (review.get("edited") or {}).get("skills"), text)
    consent = bool(state.get("feedback_consent"))
    conn = get_db_connection()
    if conn is None:
        raise ConnectionError("Không kết nối được Postgres")
    try:
        with conn, conn.cursor() as cur:
            cur.execute(_CREATE)
            cur.execute("INSERT INTO cv_feedback (parser_model, cv_source, changed, original, edited, skill_diff, consent, cv_text) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id;",
                        (cvp.CV_PARSER_MODEL, (state.get("cv_meta") or {}).get("source"), review.get("changed") or [],
                         Json(review.get("original") or {}), Json(review.get("edited") or {}), Json(diff), consent,
                         text if consent else None))
            fid = cur.fetchone()[0]
    finally:
        conn.close()
    return {"id": fid, "consent": consent, "changed": review.get("changed") or [],
            "parser_missed": len(diff["added_in_text"]), "parser_invented": len(diff["removed_not_in_text"]),
            "user_claims": len(diff["added_not_in_text"])}


def stats() -> Dict[str, Any]:
    """Độ chính xác của bộ đọc CV trên CV thật (từ cv_feedback) cho trang admin."""
    import agent.nodes  # noqa: F401
    from db import get_db_connection

    conn = get_db_connection()
    if conn is None:
        return {}
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('cv_feedback') IS NOT NULL;")
            if not cur.fetchone()[0]:
                return {"n": 0}
            cur.execute("SELECT changed, skill_diff, original, consent FROM cv_feedback;")
            rows = cur.fetchall()
    finally:
        conn.close()
    n = len(rows)
    if not n:
        return {"n": 0}
    field_ok = {f: sum(f not in (r[0] or []) for r in rows) / n for f in FIELDS}
    pred = sum(len((r[2] or {}).get("skills") or []) for r in rows)
    invented = sum(len((r[1] or {}).get("removed_not_in_text") or []) for r in rows)
    missed = sum(len((r[1] or {}).get("added_in_text") or []) for r in rows)
    correct = pred - invented
    return {"n": n, "n_consent": sum(bool(r[3]) for r in rows), "field_unchanged": field_ok,
            "skill_precision": correct / pred if pred else None,
            "skill_recall": correct / (correct + missed) if correct + missed else None,
            "user_claims": sum(len((r[1] or {}).get("added_not_in_text") or []) for r in rows)}


if __name__ == "__main__":  # số cho báo cáo: python -m agent.feedback (từ src/)
    import json

    print(json.dumps(stats(), ensure_ascii=False, indent=2, default=float))
