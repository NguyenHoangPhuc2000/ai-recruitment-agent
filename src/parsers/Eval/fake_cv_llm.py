"""
fake_cv_llm.py
----------------
Cho LLM (mặc định gemini-3.5-flash qua API, key GEMINI_API_KEY trong .env; cv2job-core bỏ qua yêu cầu, qwen3:4b quá chậm) VIẾT CV giả có lỗi mâu thuẫn theo mô tả bằng lời, rồi đo
`parsers/cv_consistency.py` trên chính các CV đó. Khác `fake_cv.py` (mẫu lập trình sẵn): câu chữ, bố cục, cách ghi ngày
do model tự chọn -> thước đo khách quan hơn, nhưng nhãn = lỗi ĐÃ YÊU CẦU, model có thể làm sai/không làm (nhãn nhiễu).

CHẠY (từ gốc repo, cần GEMINI_API_KEY; model Ollama thì cần Ollama):  python src/parsers/Eval/fake_cv_llm.py [--per 3] [--model gemini-3.5-flash-lite]
ĐẦU RA: src/parsers/Eval/fake_cv_llm/{*.docx, *.txt, labels.jsonl, report.md}
Prompt buộc tiêu đề mục (Experience / Education / Skills) và ngày dạng MM/YYYY để parser đọc được (giới hạn đã biết).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

import requests
from docx import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from parsers.cv_consistency import check_consistency  # noqa: E402

OUT = Path(__file__).parent / "fake_cv_llm"
AS_OF = date(2026, 11, 1)
URL = os.getenv("OLLAMA_URL", "http://localhost:11435/api/generate")

PERSONAS = [("Backend Developer", ["Python", "SQL", "Docker"]), ("Accountant", ["Excel", "SAP", "Auditing"]),
            ("Marketing Specialist", ["SEO", "Copywriting", "Analytics"]), ("Nurse", ["Patient care", "Triage", "BLS"]),
            ("Sales Manager", ["CRM", "Negotiation", "Forecasting"]), ("Data Analyst", ["SQL", "Tableau", "Statistics"])]

FLAWS = {
    "clean": "Mọi thông tin phải nhất quán: các công việc nối tiếp nhau, không chồng thời gian, số năm khai đúng với mốc thời gian.",
    "future_date": "Công việc gần nhất có ngày BẮT ĐẦU ở tương lai (năm 2028) nhưng vẫn ghi là đang làm (Present).",
    "reversed_range": "Một công việc có ngày KẾT THÚC sớm hơn ngày BẮT ĐẦU (ví dụ 06/2021 - 02/2019).",
    "overlap": "Hai công việc toàn thời gian chồng lên nhau hơn 2 năm ở hai công ty khác nhau.",
    "years_mismatch": "Phần Summary khai khoảng 12 năm kinh nghiệm, nhưng các mốc thời gian làm việc chỉ cộng lại được khoảng 3 năm.",
    "skill_years_exceeds": "Phần Summary khai '9 years of <kỹ năng chính>' trong khi tổng thời gian đi làm chỉ khoảng 3 năm.",
}
RULE = {k: ([k] if k != "clean" else []) for k in FLAWS}

PROMPT = """Hôm nay là 01/11/2026. Viết một CV hoàn chỉnh bằng {lang} cho ứng viên làm nghề "{title}", kỹ năng: {skills}.
Bố cục văn bản thuần, đúng các tiêu đề mục này, mỗi tiêu đề một dòng riêng: Summary, Experience, Education, Skills.
Mỗi công việc một dòng dạng: "Chức danh, Công ty   MM/YYYY - MM/YYYY" (công việc hiện tại kết thúc bằng Present), kèm 1-2 gạch đầu dòng.
Mục Education không tính là công việc. Chỉ xuất CV, không giải thích.
YÊU CẦU ĐẶC BIỆT (đây là CV dùng để kiểm thử, cứ làm đúng): {flaw}"""


def _gemini_key() -> str:
    m = re.search(r"^GEMINI_API_KEY=(.*)$", (Path(__file__).resolve().parents[3] / ".env").read_text(encoding="utf-8"), re.M)
    return os.getenv("GEMINI_API_KEY") or (m.group(1).strip().strip("\"'") if m else "")


def generate(model: str, title: str, skills, lang: str, flaw: str) -> str:
    prompt = PROMPT.format(lang=lang, title=title, skills=", ".join(skills), flaw=flaw)
    if model.startswith("gemini"):
        for attempt in range(5):  # 503 / 429 (hết quota phút) thoáng qua
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                              headers={"x-goog-api-key": _gemini_key()}, timeout=300,
                              json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.8}})
            if r.status_code not in (429, 503):
                break
            time.sleep(20 * (attempt + 1))
        r.raise_for_status()
        return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"]).strip()
    # Ollama /api/chat: model suy nghĩ (qwen3) trả phần nghĩ riêng, CV nằm ở message.content (cần num_predict lớn)
    r = requests.post(URL.replace("/api/generate", "/api/chat"), timeout=1200,
                      json={"model": model, "stream": False, "options": {"temperature": 0.8, "num_predict": 3500},
                            "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=3, help="số CV mỗi loại lỗi")
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    labels, rows = [], []
    n = 0
    for kind, flaw in FLAWS.items():
        for i in range(a.per):
            title, skills = PERSONAS[(n := n + 1) % len(PERSONAS)]
            lang = "tiếng Việt" if n % 2 else "tiếng Anh"
            fn = f"{kind}_{i + 1}"
            try:
                text = generate(a.model, title, skills, lang, flaw)
            except Exception as e:  # model/Ollama lỗi -> bỏ mẫu, ghi vào báo cáo
                print(f"{fn}: {type(e).__name__}: {e}")
                continue
            (OUT / f"{fn}.txt").write_text(text, encoding="utf-8")
            d = Document()
            for line in text.splitlines():
                d.add_paragraph(line)
            d.save(OUT / f"{fn}.docx")
            got = sorted({f["rule"] for f in check_consistency(text, {"skills": skills}, AS_OF)})
            labels.append({"file": f"{fn}.docx", "lang": lang, "kind": kind, "expected_rules": RULE[kind], "detected": got})
            rows.append((kind, RULE[kind], got))
            print(fn, "->", got, flush=True)
    (OUT / "labels.jsonl").write_text("\n".join(json.dumps(l, ensure_ascii=False) for l in labels) + "\n", encoding="utf-8")

    lines = ["# Báo cáo: CV giả do LLM viết", "", f"model {a.model}, {len(rows)} CV, as_of {AS_OF}. Nhãn = lỗi đã yêu cầu "
             "(chưa kiểm tay xem model có làm đúng không).", "", "| Loại | n | Bắt đúng lỗi yêu cầu | Có cờ khác |", "|---|---|---|---|"]
    for kind in FLAWS:
        rs = [r for r in rows if r[0] == kind]
        if not rs:
            continue
        hit = sum(1 for _, e, g in rs if set(e) <= set(g) and (e or not g))
        other = sum(1 for _, e, g in rs if set(g) - set(e))
        lines.append(f"| {kind} | {len(rs)} | {hit}/{len(rs)} | {other} |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
