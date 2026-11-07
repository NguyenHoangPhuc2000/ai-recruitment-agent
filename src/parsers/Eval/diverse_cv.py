"""
diverse_cv.py
--------------
Bộ CV ĐA DẠNG có nhãn: tiếng Việt / Anh, 12 nghề, 4 bố cục (DOCX 1 cột, DOCX sidebar tối, PDF 1 cột, PDF sidebar tối)
= 48 file. Nội dung 12 hồ sơ do LLM (Gemini) viết MỘT lần rồi lưu `profiles.json` (chạy lại không gọi API);
bố cục vẽ bằng code nên nhãn (tên, chức danh, số năm, kỹ năng) đúng theo dữ liệu nguồn.
Đo: đọc chữ (cv_validate), tên + kỹ năng có trong chữ đọc được, số năm kinh nghiệm tính bằng code so với nhãn.

CHẠY (từ gốc repo, cần GEMINI_API_KEY lần đầu và font Arial; Windows có sẵn):
  python src/parsers/Eval/diverse_cv.py [--regen]
ĐẦU RA: src/parsers/Eval/diverse_cv/{profiles.json, *.docx, *.pdf, labels.jsonl, report.md}
Giới hạn: CV là bản dựng bằng mẫu, sạch hơn CV người thật (không ảnh, không bảng lệch, không lỗi chính tả); CV người
thật tiếng Việt vẫn cần thu thập (ẩn danh) để bổ sung.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import requests
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from parsers.cv_validate import check_cv_file  # noqa: E402
from parsers.Eval.fake_cv_llm import _gemini_key  # noqa: E402
from parsers.experience import merged_years, work_intervals  # noqa: E402

OUT = Path(__file__).parent / "diverse_cv"
AS_OF = date(2026, 11, 1)
MODEL = "gemini-3.5-flash-lite"
OCCUPATIONS = [("en", "Backend Developer"), ("vi", "Lập trình viên Java"), ("en", "Registered Nurse"), ("vi", "Kế toán tổng hợp"),
               ("en", "Marketing Manager"), ("vi", "Giáo viên tiểu học"), ("en", "Civil Engineer"), ("vi", "Chuyên viên nhân sự"),
               ("en", "Graphic Designer"), ("vi", "Nhân viên kinh doanh"), ("en", "Data Analyst"), ("vi", "Đầu bếp")]
LAYOUTS = ["docx_single", "docx_sidebar", "pdf_single", "pdf_sidebar"]
H = {"vi": {"summary": "Tóm tắt", "exp": "Kinh nghiệm làm việc", "edu": "Học vấn", "skills": "Kỹ năng", "langs": "Ngoại ngữ",
            "contact": "Liên hệ", "years": "{n} năm kinh nghiệm"},
     "en": {"summary": "Summary", "exp": "Experience", "edu": "Education", "skills": "Skills", "langs": "Languages",
            "contact": "Contact", "years": "{n} years of experience"}}

PROMPT = """Viết dữ liệu một CV GIẢ LẬP (người không có thật) cho nghề "{occ}" bằng {lang}. Chỉ trả JSON đúng dạng:
{{"name": str, "email": str, "phone": str, "title": str, "summary": str (2 câu, KHÔNG nêu số năm kinh nghiệm),
 "jobs": [{{"title": str, "company": str, "start": "MM/YYYY", "end": "MM/YYYY" hoặc "Present", "bullets": [str, str]}}] (2-3 việc, theo thứ tự mới nhất trước,
 nối tiếp nhau không chồng thời gian, bắt đầu sau 2012, việc mới nhất kết thúc "Present"),
 "education": [{{"degree": str, "school": str, "start": "YYYY", "end": "YYYY"}}] (1 mục, kết thúc trước việc đầu tiên),
 "skills": [str] (8-10 kỹ năng thật của nghề), "languages": [str]}}
Tên, công ty, trường phải là bịa. Với tiếng Việt dùng tên người Việt có dấu đầy đủ."""


def gen_profiles() -> list:
    out = []
    for i, (lang, occ) in enumerate(OCCUPATIONS):
        body = {"contents": [{"parts": [{"text": PROMPT.format(occ=occ, lang="tiếng Việt" if lang == "vi" else "tiếng Anh")}]}],
                "generationConfig": {"temperature": 0.9, "responseMimeType": "application/json"}}
        for attempt in range(5):
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                              headers={"x-goog-api-key": _gemini_key()}, json=body, timeout=300)
            if r.status_code not in (429, 503):
                break
            time.sleep(20 * (attempt + 1))
        r.raise_for_status()
        p = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
        p.update(lang=lang, occupation=occ, id=f"{i + 1:02d}")
        out.append(p)
        print("profile", p["id"], occ, flush=True)
    return out


def job_line(j: dict) -> str:
    return f"{j['title']}, {j['company']}   {j['start']} - {j['end']}"


def truth_years(p: dict) -> int:
    iv = work_intervals("\n".join(job_line(j) for j in p["jobs"]), AS_OF)
    return round(merged_years(iv))


def job_line(j: dict) -> str:
    return f"{j['title']}, {j['company']}   {j['start']} - {j['end']}"


# ---------------- DOCX ----------------
def _shade(cell, hex_fill: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def _write(container, text: str, bold=False, size=10.5, color=None):
    para = container.add_paragraph()
    run = para.add_run(text)
    run.bold, run.font.size = bold, Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return para


def docx_single(p: dict, path: Path, y: int) -> None:
    h, d = H[p["lang"]], Document()
    d.add_heading(p["name"], 1)
    _write(d, f"{p['title']}   {p['email']}   {p['phone']}")
    _write(d, h["years"].format(n=y))
    _write(d, h["summary"], True, 12); _write(d, p["summary"])
    _write(d, h["exp"], True, 12)
    for j in p["jobs"]:
        _write(d, job_line(j), True)
        for b in j["bullets"]:
            _write(d, "• " + b)
    _write(d, h["edu"], True, 12)
    for e in p["education"]:
        _write(d, f"{e['degree']}, {e['school']}   {e['start']} - {e['end']}")
    _write(d, h["skills"], True, 12); _write(d, ", ".join(p["skills"]))
    _write(d, h["langs"], True, 12); _write(d, ", ".join(p["languages"]))
    d.save(path)


def docx_sidebar(p: dict, path: Path, y: int) -> None:
    h, d = H[p["lang"]], Document()
    t = d.add_table(rows=1, cols=2)
    left, right = t.rows[0].cells
    _shade(left, "1F2A44")
    left.width, right.width = Pt(170), Pt(340)
    left.paragraphs[0].add_run(p["name"]).font.color.rgb = RGBColor(255, 255, 255)
    for txt, b in [(p["title"], False), (h["contact"], True), (p["email"], False), (p["phone"], False),
                   (h["skills"], True)] + [(s, False) for s in p["skills"]] + [(h["langs"], True)] + [(s, False) for s in p["languages"]]:
        _write(left, txt, b, 10, "FFFFFF")
    _write(right, h["years"].format(n=y))
    _write(right, h["summary"], True, 12); _write(right, p["summary"])
    _write(right, h["exp"], True, 12)
    for j in p["jobs"]:
        _write(right, job_line(j), True)
        for b in j["bullets"]:
            _write(right, "• " + b)
    _write(right, h["edu"], True, 12)
    for e in p["education"]:
        _write(right, f"{e['degree']}, {e['school']}   {e['start']} - {e['end']}")
    d.save(path)


# ---------------- PDF ----------------
def _fonts() -> None:
    if "Arial" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("Arial", "C:/Windows/Fonts/arial.ttf"))
        pdfmetrics.registerFont(TTFont("Arial-Bold", "C:/Windows/Fonts/arialbd.ttf"))


class Page:
    def __init__(self, path: Path, x: float, width: float, sidebar: bool):
        _fonts()
        self.c, self.x, self.w = canvas.Canvas(str(path), pagesize=A4), x, width
        self.y = 800
        if sidebar:
            self.c.setFillColor(HexColor("#1F2A44")); self.c.rect(0, 0, 190, 842, stroke=0, fill=1)

    def line(self, text: str, bold=False, size=10, color="#000000", gap=3, x=None, w=None) -> None:
        font = "Arial-Bold" if bold else "Arial"
        self.c.setFont(font, size); self.c.setFillColor(HexColor(color))
        for ln in simpleSplit(text, font, size, w or self.w):
            if self.y < 50:
                self.c.showPage(); self.y = 800; self.c.setFont(font, size); self.c.setFillColor(HexColor(color))
            self.c.drawString(x if x is not None else self.x, self.y, ln)
            self.y -= size + gap


def pdf_single(p: dict, path: Path, y: int) -> None:
    h, pg = H[p["lang"]], Page(path, 40, 515, False)
    pg.line(p["name"], True, 18, gap=6); pg.line(f"{p['title']}   {p['email']}   {p['phone']}", gap=8)
    pg.line(h["years"].format(n=y), gap=8)
    pg.line(h["summary"], True, 12); pg.line(p["summary"], gap=8)
    pg.line(h["exp"], True, 12)
    for j in p["jobs"]:
        pg.line(job_line(j), True)
        for b in j["bullets"]:
            pg.line("• " + b)
    pg.line(h["edu"], True, 12)
    for e in p["education"]:
        pg.line(f"{e['degree']}, {e['school']}   {e['start']} - {e['end']}")
    pg.line(h["skills"], True, 12); pg.line(", ".join(p["skills"]), gap=8)
    pg.line(h["langs"], True, 12); pg.line(", ".join(p["languages"]))
    pg.c.save()


def pdf_sidebar(p: dict, path: Path, y: int) -> None:
    h, pg = H[p["lang"]], Page(path, 215, 340, True)
    side = dict(color="#FFFFFF", x=20, w=150)
    pg.line(p["name"], True, 15, **side); pg.line(p["title"], **side, gap=8)
    pg.line(h["contact"], True, **side); pg.line(p["email"], **side); pg.line(p["phone"], **side, gap=8)
    pg.line(h["skills"], True, **side)
    for s in p["skills"]:
        pg.line(s, **side)
    pg.line(h["langs"], True, **side)
    for s in p["languages"]:
        pg.line(s, **side)
    pg.y = 800
    pg.line(h["years"].format(n=y), gap=8)
    pg.line(h["summary"], True, 12); pg.line(p["summary"], gap=8)
    pg.line(h["exp"], True, 12)
    for j in p["jobs"]:
        pg.line(job_line(j), True)
        for b in j["bullets"]:
            pg.line("• " + b)
    pg.line(h["edu"], True, 12)
    for e in p["education"]:
        pg.line(f"{e['degree']}, {e['school']}   {e['start']} - {e['end']}")
    pg.c.save()


RENDER = {"docx_single": docx_single, "docx_sidebar": docx_sidebar, "pdf_single": pdf_single, "pdf_sidebar": pdf_sidebar}


def fold(s: str) -> str:
    return re.sub(r"\W+", "", s.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    pf = OUT / "profiles.json"
    if a.regen or not pf.exists():
        pf.write_text(json.dumps(gen_profiles(), ensure_ascii=False, indent=1), encoding="utf-8")
    profiles = json.loads(pf.read_text(encoding="utf-8"))

    labels, per = [], defaultdict(list)
    for p in profiles:
        y = truth_years(p)
        for lay in LAYOUTS:
            fn = f"{p['id']}_{p['lang']}_{lay}.{lay.split('_')[0]}"
            RENDER[lay](p, OUT / fn, y)
            r = check_cv_file(OUT / fn)
            from parsers.cv_parser import get_cv_text

            text = get_cv_text(OUT / fn)["text"] if r["ok"] or r["code"] == "not_cv" else ""
            ft = fold(text)
            sk_hit = sum(fold(s) in ft for s in p["skills"]) / len(p["skills"])
            got_y = round(merged_years(work_intervals(text, AS_OF)))  # chỉ từ mốc thời gian, không dùng câu 'N năm' (sẽ tự đúng)
            row = {"file": fn, "lang": p["lang"], "occupation": p["occupation"], "layout": lay,
                   "name": p["name"], "title": p["title"], "years": y, "skills": p["skills"]}
            labels.append(row)
            per[(p["lang"], lay)].append((r["ok"], fold(p["name"]) in ft, sk_hit, got_y == y))
    (OUT / "labels.jsonl").write_text("\n".join(json.dumps(l, ensure_ascii=False) for l in labels) + "\n", encoding="utf-8")

    lines = ["# Bộ CV đa dạng: kết quả đọc", "",
             f"{len(labels)} file = {len(profiles)} hồ sơ x {len(LAYOUTS)} bố cục. Đo: qua kiểm tra file / tên đọc được / kỹ năng đọc được "
             "(tỉ lệ kỹ năng nguồn có trong chữ) / số năm cộng từ mốc thời gian làm việc (không đọc câu 'N năm') khớp nhãn.", "",
             "| Ngôn ngữ | Bố cục | n | Qua kiểm tra | Tên | Kỹ năng | Số năm |", "|---|---|---|---|---|---|---|"]
    for (lang, lay), rows in sorted(per.items()):
        n = len(rows)
        lines.append(f"| {lang} | {lay} | {n} | {sum(r[0] for r in rows)}/{n} | {sum(r[1] for r in rows)}/{n} | "
                     f"{sum(r[2] for r in rows) / n:.2f} | {sum(r[3] for r in rows)}/{n} |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
