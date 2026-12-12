from __future__ import annotations
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from docx import Document
from PIL import Image

ROOT = Path(__file__).resolve().parents[3] 
sys.path.insert(0, str(ROOT / "src"))
from parsers.cv_validate import check_cv_file  # noqa: E402
from parsers.Eval.diverse_cv import (AS_OF, H, Page, _shade, _write, job_line, pdf_single, truth_years)  # noqa: E402
from parsers.experience import merged_years, work_intervals  # noqa: E402
OUT = Path(__file__).parent / "complex_cv"
PROFILES = Path(__file__).parent / "diverse_cv" / "profiles.json"
# biến thể -> (có mốc thời gian, tên file đuôi)
VARIANTS = {"image_png": (True, "png"), "image_scan_jpg": (True, "jpg"), "pdf_3col": (True, "pdf"),
            "docx_timeline": (True, "docx"), "missing_contact": (True, "docx"), "missing_dates": (False, "docx"),
            "missing_skills": (True, "docx"), "minimal": (False, "docx"), "pdf_single_baseline": (True, "pdf")}


def raster(pdf_path: Path, scale: float = 2.0) -> Image.Image:
    """
    Chuyển trang đầu tiên của PDF sang ảnh RGB (PIL) với độ phân giải scale x 72 dpi.
    Args:
        pdf_path: đường dẫn tới file PDF.
        scale: hệ số phóng đại (1.0 = 72 dpi, 2.0 = 144 dpi, ...).
        Returns:
        Ảnh PIL RGB.
    """
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return doc.get_page(0).render(scale=scale).to_pil().convert("RGB")
    finally:
        doc.close()  # Windows không xoá được file còn mở


def scan_look(img: Image.Image, seed: int) -> Image.Image:
    """
    Giả lập ảnh scan (mờ, nhiễu, nghiêng) từ ảnh PIL RGB.
    Args:
        img: ảnh PIL RGB.
        seed: hạt giống cho nhiễu ngẫu nhiên.
        Returns:
        Ảnh PIL RGB đã giả lập scan.
    """
    rnd = np.random.default_rng(seed)
    g = np.asarray(img.convert("L").rotate(1.5, fillcolor=255), dtype=np.float32)
    g = np.clip(g * 0.92 + rnd.normal(0, 12, g.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(g)


def pdf_3col(p: dict, path: Path, y: int) -> None:
    """
    Tạo PDF 3 cột từ profile p.
    Args:
        p: dict chứa thông tin CV.
        path: đường dẫn tới file PDF.
        y: số năm kinh nghiệm.
    Returns:
        None. File PDF được lưu tại path.       
    """
    h, pg = H[p["lang"]], Page(path, 30, 160, False)
    cols = [30, 215, 400]
    w = 165
    pg.y = 800
    pg.line(p["name"], True, 16, x=30, w=530, gap=4); pg.line(f"{p['title']}   {h['years'].format(n=y)}", x=30, w=530, gap=10)
    top = pg.y
    pg.line(h["contact"], True, 11, x=cols[0], w=w); pg.line(p["email"], x=cols[0], w=w); pg.line(p["phone"], x=cols[0], w=w, gap=8)
    pg.line(h["skills"], True, 11, x=cols[0], w=w)
    for s in p["skills"]:
        pg.line(s, x=cols[0], w=w)
    pg.y = top
    pg.line(h["exp"], True, 11, x=cols[1], w=w)
    for j in p["jobs"]:
        pg.line(job_line(j), True, x=cols[1], w=w)
        for b in j["bullets"]:
            pg.line("• " + b, x=cols[1], w=w)
    pg.y = top
    pg.line(h["summary"], True, 11, x=cols[2], w=w); pg.line(p["summary"], x=cols[2], w=w, gap=8)
    pg.line(h["edu"], True, 11, x=cols[2], w=w)
    for e in p["education"]:
        pg.line(f"{e['degree']}, {e['school']}   {e['start']} - {e['end']}", x=cols[2], w=w)
    pg.line(h["langs"], True, 11, x=cols[2], w=w); pg.line(", ".join(p["languages"]), x=cols[2], w=w)
    pg.c.save()


def docx_timeline(p: dict, path: Path, y: int) -> None:
    """
    Tạo file DOCX dạng timeline từ profile p.
    Args:
        p: dict chứa thông tin CV.
        path: đường dẫn tới file DOCX.
        y: số năm kinh nghiệm.
    Returns:
        None. File DOCX được lưu tại path.
    """
    h, d = H[p["lang"]], Document()
    d.add_heading(p["name"], 1)
    _write(d, f"{p['title']}   {p['email']}   {p['phone']}"); _write(d, h["years"].format(n=y))
    _write(d, h["summary"], True, 12); _write(d, p["summary"])
    _write(d, h["exp"], True, 12)
    t = d.add_table(rows=len(p["jobs"]), cols=2)
    for row, j in zip(t.rows, p["jobs"]):
        _shade(row.cells[0], "E8EDF5")
        _write(row.cells[0], f"{j['start']} - {j['end']}", True)
        _write(row.cells[1], f"{j['title']}, {j['company']}", True)
        for b in j["bullets"]:
            _write(row.cells[1], "• " + b)
    _write(d, h["edu"], True, 12)
    for e in p["education"]:
        _write(d, f"{e['degree']}, {e['school']}   {e['start']} - {e['end']}")
    _write(d, h["skills"], True, 12); _write(d, ", ".join(p["skills"]))
    d.save(path)


def docx_custom(p: dict, path: Path, y: int, *, contact=True, dates=True, skills=True, minimal=False) -> None:
    """
    Tạo file DOCX từ profile p với các tuỳ chọn.
    Args:
        p: dict chứa thông tin CV.
        path: đường dẫn tới file DOCX.
        y: số năm kinh nghiệm.
        contact: có hiển thị thông tin liên hệ không.
        dates: có hiển thị ngày tháng không.
        skills: có hiển thị kỹ năng không.
        minimal: có hiển thị dạng tối giản không.
    Returns:
        None. File DOCX được lưu tại path.
    """
    h, d = H[p["lang"]], Document()
    d.add_heading(p["name"], 1)
    _write(d, f"{p['title']}   {p['email']}   {p['phone']}" if contact else p["title"])
    if not dates and not minimal:
        _write(d, h["years"].format(n=y))
    _write(d, h["summary"], True, 12); _write(d, p["summary"])
    if not minimal:
        _write(d, h["exp"], True, 12)
        for j in p["jobs"]:
            _write(d, f"{j['title']}, {j['company']}" + (f"   {j['start']} - {j['end']}" if dates else ""), True)
            for b in j["bullets"]:
                _write(d, "• " + b)
        _write(d, h["edu"], True, 12)
        for e in p["education"]:
            _write(d, f"{e['degree']}, {e['school']}   {e['start']} - {e['end']}")
        if skills:
            _write(d, h["skills"], True, 12); _write(d, ", ".join(p["skills"]))
    d.save(path)


def build(p: dict, kind: str, path: Path, y: int) -> None:
    if kind in ("image_png", "image_scan_jpg"):
        tmp = path.with_suffix(".tmp.pdf")
        pdf_single(p, tmp, y)
        img = raster(tmp)
        tmp.unlink()
        if kind == "image_png":
            img.save(path)
        else:
            scan_look(img, int(p["id"])).save(path, quality=45)
    elif kind == "pdf_3col":
        pdf_3col(p, path, y)
    elif kind == "docx_timeline":
        docx_timeline(p, path, y)
    elif kind == "pdf_single_baseline":
        pdf_single(p, path, y)
    else:
        docx_custom(p, path, y, contact=kind != "missing_contact", dates=kind not in ("missing_dates", "minimal"),
                    skills=kind != "missing_skills", minimal=kind == "minimal")


def fold(s: str) -> str:
    import re

    return re.sub(r"\W+", "", s.lower())


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from parsers.cv_parser import get_cv_text

    OUT.mkdir(parents=True, exist_ok=True)
    profiles = json.loads(PROFILES.read_text(encoding="utf-8"))[:6]
    labels, per, codes = [], defaultdict(list), defaultdict(list)
    for p in profiles:
        y = truth_years(p)
        for kind, (has_dates, ext) in VARIANTS.items():
            fn = f"{p['id']}_{p['lang']}_{kind}.{ext}"
            build(p, kind, OUT / fn, y)
            r = check_cv_file(OUT / fn)
            text = get_cv_text(OUT / fn)["text"] if r["code"] in (None, "not_cv") else ""
            ft = fold(text)
            sk = 0.0 if kind in ("missing_skills", "minimal") else sum(fold(s) in ft for s in p["skills"]) / len(p["skills"])
            yr = (round(merged_years(work_intervals(text, AS_OF))) == y) if has_dates else None
            labels.append({"file": fn, "lang": p["lang"], "kind": kind, "name": p["name"], "years": y if has_dates else None,
                           "expected_ok": True})
            per[kind].append((r["ok"], fold(p["name"]) in ft, sk, yr))
            if not r["ok"]:
                codes[kind].append(r["code"])
            print(fn, r["code"], flush=True)
    (OUT / "labels.jsonl").write_text("\n".join(json.dumps(l, ensure_ascii=False) for l in labels) + "\n", encoding="utf-8")

    lines = ["# Bộ CV phức tạp: kết quả đọc", "",
             f"{len(labels)} file = {len(profiles)} hồ sơ x {len(VARIANTS)} biến thể. Mọi file đều là CV hợp lệ, nên "
             "'qua kiểm tra' < n nghĩa là từ chối nhầm. Kỹ năng: tỉ lệ kỹ năng nguồn có trong chữ đọc được "
             "(biến thể không có mục kỹ năng ghi 0, không so). Số năm: cộng từ mốc thời gian, '-' nếu CV không có mốc.", "",
             "| Biến thể | n | Qua kiểm tra | Tên | Kỹ năng | Số năm | Mã từ chối |", "|---|---|---|---|---|---|---|"]
    for kind, rows in per.items():
        n = len(rows)
        ys = [r[3] for r in rows if r[3] is not None]
        skill = "-" if kind in ("missing_skills", "minimal") else f"{sum(r[2] for r in rows) / n:.2f}"
        lines.append(f"| {kind} | {n} | {sum(r[0] for r in rows)}/{n} | {sum(r[1] for r in rows)}/{n} | {skill} | "
                     f"{f'{sum(ys)}/{len(ys)}' if ys else '-'} | {', '.join(sorted(set(codes[kind]))) or '-'} |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
