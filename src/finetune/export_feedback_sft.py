"""
export_feedback_sft.py
-----------------------
Xuất mẫu SFT cv_parse từ phản hồi người dùng (bảng cv_feedback, agent/feedback.py) — CHỈ các lượt người dùng đồng ý
lưu CV. Nhãn chỉ lấy phần kiểm chứng được bằng text CV:
  skills    = giữ nguyên + thêm-có-trong-CV (máy bỏ sót) + xoá-nhưng-có-trong-CV (CV có thật, parser đúng);
              bỏ thêm-không-có-trong-CV (lời khai) và xoá-không-có-trong-CV (máy bịa).
  title / education : nhận bản người dùng sửa nếu có trong text CV; sửa mà không có trong CV -> bỏ cả mẫu (không chắc).
  years_experience  : sửa thì chỉ nhận khi CV có "<số> year(s)" khớp; không thì bỏ mẫu.
Prompt giống hệt parsers/cv_parser.py (như build_sft_data.py) -> trộn được với cv_parse_train.jsonl khi train lại.

CHẠY (từ src/, cần Postgres):  python -m finetune.export_feedback_sft
ĐẦU RA: data/sft/cv_parse_feedback.jsonl
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.feedback import _in_text, skill_diff
from finetune.build_sft_data import SYSTEM

OUT = Path(__file__).resolve().parents[2] / "data" / "sft" / "cv_parse_feedback.jsonl"


def label(row) -> dict | None:
    original, edited, text = row["original"] or {}, row["edited"] or {}, row["cv_text"] or ""
    changed = row["changed"] or []
    out = {k: original.get(k) for k in ("title", "years_experience", "education")}
    for k in ("title", "education"):
        if k in changed:
            if edited.get(k) and _in_text(str(edited[k]), text):
                out[k] = edited[k]
            else:
                return None
    if "years_experience" in changed:
        y = edited.get("years_experience")
        if y is None or not re.search(rf"(?<!\d){re.escape(str(y))}\+?\s*(?:years?|năm)", text, re.I):
            return None
        out["years_experience"] = y
    d = skill_diff(original.get("skills"), edited.get("skills"), text)
    out["skills"] = d["kept"] + d["added_in_text"] + d["removed_in_text"]
    return out


def main():
    from db import get_db_connection
    from parsers.cv_parser import MAX_CV_CHARS_FOR_LLM, _PROMPT
    from security.cv_guard import UNTRUSTED_NOTICE, wrap_untrusted

    conn = get_db_connection()
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('cv_feedback') IS NOT NULL;")
        if not cur.fetchone()[0]:
            print("Chưa có bảng cv_feedback (chưa có lượt người dùng kiểm tra hồ sơ).")
            return
        cur.execute("SELECT id, original, edited, changed, cv_text FROM cv_feedback WHERE consent AND cv_text IS NOT NULL;")
        rows = [dict(zip(("id", "original", "edited", "changed", "cv_text"), r)) for r in cur.fetchall()]
    conn.close()
    kept = skipped = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            lab = label(r)
            if lab is None:
                skipped += 1
                continue
            target = {"name": r["original"].get("name", ""), "email": r["original"].get("email", ""),
                      "phone": r["original"].get("phone", ""), **lab}
            f.write(json.dumps({"task": "cv_parse", "feedback_id": r["id"], "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": _PROMPT.format(notice=UNTRUSTED_NOTICE,
                                                           cv=wrap_untrusted(r["cv_text"][:MAX_CV_CHARS_FOR_LLM]))},
                {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]}, ensure_ascii=False) + "\n")
            kept += 1
    print(f"{len(rows)} lượt có đồng ý: xuất {kept} mẫu, bỏ {skipped} mẫu không kiểm chứng được -> {OUT}")


if __name__ == "__main__":
    main()
