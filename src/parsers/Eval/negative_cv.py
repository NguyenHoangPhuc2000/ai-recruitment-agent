"""
negative_cv.py
---------------
Bộ file NỘP NHẦM có nhãn để đo `parsers/cv_validate.py`: đổi đuôi giả, file hỏng / cắt cụt, PDF/ảnh trống, tài liệu
không phải CV. Đối chứng dương: demo_cvs/ và 300 CV Resume.csv (kiểm tỉ lệ từ chối nhầm CV thật).

CHẠY (từ gốc repo):  python src/parsers/Eval/negative_cv.py
ĐẦU RA: src/parsers/Eval/negative_cv/{files, labels.jsonl, report.md}
"""

from __future__ import annotations

import io
import json
import random
import sys
import zipfile
from pathlib import Path

from docx import Document
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from parsers.cv_validate import CVRejected, check_cv_file, check_text  # noqa: E402

OUT = Path(__file__).parent / "negative_cv"

NOT_CV = {
    "invoice_en": ("Invoice #2026-0412\nBilled to: Delta Trading Co.   billing@delta.example   +84 28 3822 1234\n"
                   "Issue date 01/10/2026 - Due date 15/10/2026\nItem   Qty   Unit price   Amount\nPrinter paper A4   20   4.50   90.00\n"
                   "Toner cartridge   2   65.00   130.00\nSummary of charges: subtotal 220.00, VAT 22.00, total 242.00 USD.\n"
                   "Payment by bank transfer within 14 days. Thank you for your business."),
    "news_vi": ("Giá xăng giảm lần thứ ba liên tiếp\nHà Nội, ngày 5/11/2026 - Liên Bộ Công Thương và Bộ Tài chính vừa công bố giá xăng "
                "dầu mới. Theo đó, giá xăng RON 95 giảm 320 đồng một lít, còn xăng E5 giảm 280 đồng. Các chuyên gia cho rằng đà "
                "giảm sẽ tiếp tục trong tuần tới do giá dầu thế giới hạ nhiệt. Người tiêu dùng nhìn chung đón nhận thông tin này, "
                "tuy nhiên nhiều doanh nghiệp vận tải cho biết chi phí đầu vào vẫn còn cao so với đầu năm."),
    "recipe_en": ("Classic Banana Bread\nIngredients: 3 ripe bananas, 1/3 cup melted butter, 3/4 cup sugar, 1 egg, 1 tsp vanilla, "
                  "1 tsp baking soda, 1 1/2 cups flour.\nDirections: Preheat the oven to 175 C. Mash the bananas, mix in the butter, "
                  "sugar, egg and vanilla. Stir in the baking soda and flour. Pour into a loaf pan and bake for 60 minutes. "
                  "Let it cool before slicing. Serves 8."),
    "contract_vi": ("HỢP ĐỒNG THUÊ NHÀ\nHôm nay, ngày 01/09/2026, tại TP. Hồ Chí Minh, chúng tôi gồm: Bên A (bên cho thuê) và Bên B "
                    "(bên thuê). Điều 1: Bên A cho Bên B thuê căn hộ số 12, tầng 5 với giá 12.000.000 đồng mỗi tháng. Điều 2: Thời hạn "
                    "thuê là 12 tháng kể từ ngày ký. Điều 3: Bên B đặt cọc hai tháng tiền nhà. Điều 4: Hai bên cam kết thực hiện đúng "
                    "các điều khoản đã thoả thuận. Hợp đồng lập thành hai bản có giá trị như nhau."),
    "minutes_en": ("Weekly Sync - Meeting Minutes\nDate: 03/11/2026\nAttendees: Anna, Minh, Carlos\nAgenda: 1. Release status "
                   "2. Hiring plan 3. Budget review\nNotes: The release is on track for Friday. Minh will draft the job description for "
                   "the new analyst role. Carlos reported that cloud spending is 8% under budget. Next meeting 10/11/2026."),
    "abstract_en": ("Abstract\nWe study the effect of sparse attention on long-document classification. Using three public "
                    "benchmarks we show that a block-sparse variant reduces memory by 41% while losing under 1% accuracy. "
                    "Experiments on documents up to 16k tokens confirm that the gains grow with length. We release code and "
                    "trained models. Keywords: transformers, sparse attention, long documents."),
}


def docx_bytes(text: str) -> bytes:
    d = Document()
    for line in text.splitlines():
        d.add_paragraph(line)
    b = io.BytesIO()
    d.save(b)
    return b.getvalue()


def pdf_bytes(text: str = "") -> bytes:
    b = io.BytesIO()
    c = canvas.Canvas(b, pagesize=A4)
    y = 800
    for line in text.splitlines():
        for i in range(0, len(line), 95):
            c.drawString(40, y, line[i:i + 95].encode("latin-1", "replace").decode("latin-1"))
            y -= 16
    c.showPage()
    c.save()
    return b.getvalue()


def png_bytes(kind: str) -> bytes:
    img = Image.new("RGB", (800, 1100), "white")
    if kind == "noise":
        rnd = random.Random(7)
        img = Image.frombytes("RGB", (800, 1100), bytes(rnd.getrandbits(8) for _ in range(800 * 1100 * 3)))
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def build() -> list:
    good_docx = docx_bytes("Name\nExperience\nEducation")
    book = "\n".join(f"Chapter {i}. The river kept flowing past the old mill while the villagers argued about the harvest."
                     for i in range(1, 700))
    zipped = io.BytesIO()
    with zipfile.ZipFile(zipped, "w") as z:
        z.writestr("hello.txt", "not a word file")
    cases = [  # (tên file, nội dung, mã lỗi chấp nhận)
        ("txt_renamed.pdf", b"this is just a text file", {"bad_signature"}),
        ("txt_renamed.docx", b"this is just a text file", {"bad_signature"}),
        ("zip_not_docx.docx", zipped.getvalue(), {"bad_signature"}),
        ("truncated.docx", good_docx[:300], {"bad_signature"}),
        ("truncated.pdf", pdf_bytes(NOT_CV["invoice_en"])[:700], {"unreadable", "no_text"}),
        ("png_renamed.jpg", png_bytes("blank"), {"bad_signature"}),
        ("random_bytes.png", random.Random(1).randbytes(4000), {"bad_signature"}),
        ("blank_page.pdf", pdf_bytes(""), {"no_text"}),
        ("blank_image.png", png_bytes("blank"), {"no_text"}),
        ("noise_image.png", png_bytes("noise"), {"no_text"}),
        ("book_chapter.docx", docx_bytes(book), {"not_cv"}),
    ]
    for name, text in NOT_CV.items():
        cases.append((f"{name}.docx", docx_bytes(text), {"not_cv"}))
        if name.endswith("_en"):
            cases.append((f"{name}.pdf", pdf_bytes(text), {"not_cv"}))
    return cases


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels, rows = [], []
    for name, data, accept in build():
        (OUT / name).write_bytes(data)
        r = check_cv_file(OUT / name)
        labels.append({"file": name, "expected": sorted(accept), "got": r["code"]})
        rows.append((name, accept, r["code"]))
    (OUT / "labels.jsonl").write_text("\n".join(json.dumps(l) for l in labels) + "\n", encoding="utf-8")

    demo = sorted(p for p in (ROOT / "demo_cvs").glob("*") if p.suffix.lower() in {".pdf", ".docx", ".png", ".jpg", ".jpeg"})
    rej = [(p.name, check_cv_file(p)["code"]) for p in demo]
    rej = [x for x in rej if x[1]]
    import pandas as pd

    df = pd.read_csv(ROOT / "src" / "db" / "Resume" / "Resume.csv").dropna(subset=["Resume_str"]).sample(300, random_state=7)
    res_rej = 0
    for t in df["Resume_str"]:
        try:
            check_text(t)
        except CVRejected:
            res_rej += 1

    ok = sum(1 for _, a, g in rows if g in a)
    lines = ["# Báo cáo: nhận diện file sai / không phải CV", "", f"**Âm tính ({len(rows)} file):** từ chối đúng mã {ok}/{len(rows)}.", "",
             "| File | Mã mong đợi | Kết quả |", "|---|---|---|"]
    lines += [f"| {n} | {'/'.join(sorted(a))} | {g or 'ĐƯỢC CHẤP NHẬN'}{'' if g in a else ' ✗'} |" for n, a, g in rows]
    lines += ["", f"**Đối chứng dương:** demo_cvs từ chối nhầm {len(rej)}/{len(demo)} {rej or ''}; "
              f"Resume.csv (300 CV, chỉ kiểm text) từ chối nhầm {res_rej}/300."]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
