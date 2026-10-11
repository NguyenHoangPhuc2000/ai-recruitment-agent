"""
synth_cvs.py
-------------
Sinh bộ CV dạng ẢNH có ground truth để đánh giá trích xuất CV bằng OCR / OCR-free.

Resume.csv không có tên/email/sđt (đã ẩn danh) và không có ảnh, nên mỗi CV ở đây gồm:
  - trường có nhãn (sinh ngẫu nhiên): tên, email, sđt, chức danh, số năm kinh nghiệm, bằng cấp, kỹ năng
  - phần nội dung thật lấy từ Resume.csv (cùng ngành) làm "nhiễu" thực tế cho phần Experience
Hai layout: "single" (1 cột) và "sidebar" (2 cột: liên hệ/kỹ năng/học vấn bên trái).
CV có chỉ số lẻ được làm giống ảnh scan (xoay nhẹ, nhiễu, xám, JPEG).
Ảnh KHÔNG có text layer -> bắt buộc OCR hoặc mô hình OCR-free.

CHẠY (từ src/)
  python -m parsers.cv_ocr.synth_cvs --n 60
ĐẦU RA: src/parsers/Eval/cv_synth/{images/*.png, pdf/*.pdf, labels.jsonl}
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

_SRC = Path(__file__).resolve().parents[2]
RESUME_CSV = _SRC / "db" / "Resume" / "Resume.csv"
OUT_DIR = _SRC / "parsers" / "Eval" / "cv_synth"

TITLES = {
    "ACCOUNTANT": ["Senior Accountant", "Staff Accountant"], "ADVOCATE": ["Legal Advocate", "Paralegal"],
    "AGRICULTURE": ["Agronomist", "Farm Manager"], "APPAREL": ["Fashion Merchandiser", "Apparel Designer"],
    "ARTS": ["Art Director", "Illustrator"], "AUTOMOBILE": ["Automotive Technician", "Service Advisor"],
    "AVIATION": ["Aircraft Mechanic", "Flight Operations Officer"], "BANKING": ["Loan Officer", "Credit Analyst"],
    "BPO": ["Customer Service Representative", "Call Center Agent"],
    "BUSINESS-DEVELOPMENT": ["Business Development Manager", "Partnership Manager"],
    "CHEF": ["Sous Chef", "Line Cook"], "CONSTRUCTION": ["Site Engineer", "Construction Supervisor"],
    "CONSULTANT": ["Management Consultant", "Business Analyst"], "DESIGNER": ["Graphic Designer", "UX Designer"],
    "DIGITAL-MEDIA": ["Digital Marketing Specialist", "Content Strategist"],
    "ENGINEERING": ["Mechanical Engineer", "Electrical Engineer"], "FINANCE": ["Financial Analyst", "Treasury Analyst"],
    "FITNESS": ["Personal Trainer", "Fitness Coach"], "HEALTHCARE": ["Registered Nurse", "Medical Assistant"],
    "HR": ["HR Generalist", "Talent Acquisition Specialist"],
    "INFORMATION-TECHNOLOGY": ["Software Engineer", "Data Engineer"],
    "PUBLIC-RELATIONS": ["Public Relations Specialist", "Communications Manager"],
    "SALES": ["Account Executive", "Sales Manager"], "TEACHER": ["High School Teacher", "Lecturer"],
}
SKILLS = {
    "INFORMATION-TECHNOLOGY": ["Python", "SQL", "Docker", "Kubernetes", "AWS", "Java", "React", "Git", "Linux", "Spark"],
    "HEALTHCARE": ["Patient Assessment", "BLS", "ACLS", "IV Therapy", "EMR", "Wound Care", "Triage", "HIPAA"],
    "ACCOUNTANT": ["QuickBooks", "GAAP", "Excel", "Reconciliation", "Payroll", "SAP", "Auditing", "Tax Preparation"],
    "FINANCE": ["Financial Modeling", "Excel", "Bloomberg", "Valuation", "Forecasting", "SQL", "Tableau"],
}
GENERIC_SKILLS = ["Communication", "Leadership", "Project Management", "Microsoft Office", "Negotiation",
                  "Team Building", "Problem Solving", "Customer Service", "Scheduling", "Budgeting",
                  "Data Analysis", "Training", "Time Management", "Salesforce", "Public Speaking"]
DEGREES = [("Bachelor", "Bachelor of Science in {f}"), ("Bachelor", "Bachelor of Arts in {f}"),
           ("Master", "Master of Science in {f}"), ("Master", "Master of Business Administration"),
           ("Associate", "Associate Degree in {f}"), ("PhD", "Ph.D. in {f}")]
FIELDS = ["Business Administration", "Computer Science", "Nursing", "Accounting", "Economics",
          "Mechanical Engineering", "Communications", "Education", "Graphic Design", "Finance"]


def _experience_text(resume: str, rng: random.Random, n_words: int = 140) -> str:
    words = re.sub(r"\s+", " ", resume).split()
    start = rng.randint(10, max(10, len(words) - n_words - 1)) if len(words) > n_words + 20 else 0
    return " ".join(words[start:start + n_words])


def make_record(i: int, row: pd.Series, rng: random.Random, fake) -> dict:
    cat = row["Category"]
    first, last = fake.first_name(), fake.last_name()
    level, tmpl = rng.choice(DEGREES)
    pool = SKILLS.get(cat, []) + GENERIC_SKILLS
    return {
        "id": f"cv_{i:03d}", "category": cat, "template": "single" if i % 4 < 2 else "sidebar",
        "scanned": i % 2 == 1, "name": f"{first} {last}",
        "email": f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@{rng.choice(['gmail.com', 'outlook.com', 'yahoo.com'])}",
        "phone": f"({rng.randint(201, 989)}) {rng.randint(200, 999)}-{rng.randint(1000, 9999)}",
        "title": rng.choice(TITLES[cat]), "years_experience": rng.randint(1, 15),
        "education_level": level, "education_text": tmpl.format(f=rng.choice(FIELDS)),
        "university": f"{fake.city()} {rng.choice(['University', 'State University', 'College'])}",
        "grad_year": rng.randint(2000, 2022), "city": f"{fake.city()}, {fake.state_abbr()}",
        "skills": rng.sample(pool, rng.randint(5, 8)),
        "experience_text": _experience_text(str(row["Resume_str"]), rng),
        "employer": fake.company(),
    }


def render_pdf(rec: dict, path: Path) -> None:
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Frame, Paragraph, Spacer

    W, H = A4
    from reportlab.pdfgen import canvas as rl_canvas

    c = rl_canvas.Canvas(str(path), pagesize=A4)
    body = ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, leading=12.5)
    head = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=11.5, leading=15, spaceBefore=6,
                          textColor=HexColor("#1f3a5f"))
    name = ParagraphStyle("n", fontName="Helvetica-Bold", fontSize=22, leading=26)
    title = ParagraphStyle("t", fontName="Helvetica", fontSize=13, leading=17, textColor=HexColor("#444444"))
    summary = (f"{rec['title']} with {rec['years_experience']} years of experience in "
               f"the {rec['category'].replace('-', ' ').lower()} field. Proven record of delivering results for "
               f"{rec['employer']} and other organizations.")
    edu = f"<b>{rec['education_text']}</b><br/>{rec['university']}, {rec['grad_year']}"
    contact = f"Email: {rec['email']}<br/>Phone: {rec['phone']}<br/>{rec['city']}"
    skills = ", ".join(rec["skills"])

    if rec["template"] == "single":
        story = [Paragraph(rec["name"], name), Paragraph(rec["title"], title), Spacer(0, 4),
                 Paragraph(f"{rec['email']}  |  {rec['phone']}  |  {rec['city']}", body),
                 Paragraph("Summary", head), Paragraph(summary, body),
                 Paragraph("Skills", head), Paragraph(skills, body),
                 Paragraph("Experience", head), Paragraph(f"<b>{rec['employer']}</b>", body),
                 Paragraph(rec["experience_text"], body),
                 Paragraph("Education", head), Paragraph(edu, body)]
        Frame(50, 40, W - 100, H - 80, showBoundary=0).addFromList(story, c)
    else:
        side_w = 180
        c.setFillColor(HexColor("#eef2f7"))
        c.rect(0, 0, side_w + 30, H, stroke=0, fill=1)
        left = [Paragraph("Contact", head), Paragraph(contact, body), Paragraph("Skills", head),
                Paragraph(skills, body), Paragraph("Education", head), Paragraph(edu, body)]
        right = [Paragraph(rec["name"], name), Paragraph(rec["title"], title),
                 Paragraph("Profile", head), Paragraph(summary, body),
                 Paragraph("Work Experience", head), Paragraph(f"<b>{rec['employer']}</b>", body),
                 Paragraph(rec["experience_text"], body)]
        Frame(20, 40, side_w, H - 80, showBoundary=0).addFromList(left, c)
        Frame(side_w + 50, 40, W - side_w - 80, H - 80, showBoundary=0).addFromList(right, c)
    c.showPage()
    c.save()


def rasterize(pdf_path: Path, dpi: int, scanned: bool, rng: random.Random) -> Image.Image:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(pdf_path))
    img = pdf[0].render(scale=dpi / 72).to_pil().convert("RGB")
    pdf.close()
    if scanned:
        img = img.convert("L").rotate(rng.uniform(-1.5, 1.5), expand=False, fillcolor=255,
                                      resample=Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) + np.random.RandomState(rng.randint(0, 9999)).normal(0, 8, img.size[::-1])
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=55)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def main():
    ap = argparse.ArgumentParser(description="Sinh CV ảnh có ground truth")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    from faker import Faker

    rng, fake = random.Random(args.seed), Faker("en_US")
    Faker.seed(args.seed)
    df = pd.read_csv(RESUME_CSV).dropna(subset=["Resume_str", "Category"])
    rows = df.sample(args.n, random_state=args.seed).reset_index(drop=True)
    out = Path(args.out_dir)
    (out / "pdf").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(parents=True, exist_ok=True)
    with (out / "labels.jsonl").open("w", encoding="utf-8") as f:
        for i, row in rows.iterrows():
            rec = make_record(i, row, rng, fake)
            pdf_path = out / "pdf" / f"{rec['id']}.pdf"
            render_pdf(rec, pdf_path)
            rasterize(pdf_path, args.dpi, rec["scanned"], rng).save(out / "images" / f"{rec['id']}.png")
            rec["image"] = f"images/{rec['id']}.png"
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Đã sinh {args.n} CV vào {out}")


if __name__ == "__main__":
    main()
