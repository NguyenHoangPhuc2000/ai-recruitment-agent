import pytest

from parsers.cv_validate import CVRejected, check_signature, check_text

CV = ("Nguyen Van A\nan@example.com  0901234567\nSummary\nBackend developer.\nExperience\n  Dev, ACME   01/2019 - 12/2022\n"
      "Education\n  BSc   2014 - 2018\nSkills\n  Python, SQL, Docker, FastAPI, PostgreSQL")


def code(text):
    with pytest.raises(CVRejected) as e:
        check_text(text)
    return e.value.code


def test_real_cv_accepted():
    check_text(CV)


def test_vietnamese_cv_accepted():
    check_text("Trần Thị B\nb@x.vn 0912345678\nTóm tắt\nKế toán 5 năm.\nKinh nghiệm làm việc\n  Kế toán, Masan   02/2018 - nay\n"
               "Học vấn\n  Đại học Kinh tế   2010 - 2014\nKỹ năng\n  Excel, MISA, thuế và báo cáo tài chính")


def test_empty_and_tiny_text_is_no_text():
    assert code("") == "no_text" and code("  hello  ") == "no_text"


def test_prose_is_not_cv():
    assert code("The river kept flowing past the old mill while the villagers argued about the harvest. " * 5) == "not_cv"


def test_huge_text_is_not_cv():
    assert code(CV + "\n" + "word " * 9000) == "not_cv"


@pytest.mark.parametrize("ext,data", [(".pdf", b"hello"), (".docx", b"PK-not-zip"), (".png", b"GIF89a"), (".jpg", b"\x89PNG"),
                                      (".txt", b"MZ\x00\x00")])
def test_bad_signature(ext, data):
    with pytest.raises(CVRejected) as e:
        check_signature(ext, data)
    assert e.value.code == "bad_signature"


def test_good_signature_passes():
    check_signature(".pdf", b"%PDF-1.7 x")
    check_signature(".jpeg", bytes([0xFF, 0xD8, 0xFF]))
    check_signature(".txt", "Nguyễn Văn An".encode())


def test_pasted_text_cv_is_read_and_checked(tmp_path):
    """Văn bản CV dán trực tiếp đi như file .txt: đọc được, vẫn qua bước kiểm 'có phải CV không'."""
    from parsers.cv_validate import check_cv_file

    cv = tmp_path / "cv.txt"
    cv.write_text("Nguyễn Văn An\nan@example.com 0901234567\nKinh nghiệm\n01/2020 - 03/2024 Kế toán tổng hợp, Công ty A\n"
                  "Học vấn\nCử nhân Kế toán\nKỹ năng\nExcel, SAP, lập báo cáo tài chính", encoding="utf-8")
    got = check_cv_file(cv)
    assert got["ok"] and got["source"] == "text", got
    note = tmp_path / "note.txt"
    note.write_text("Hôm nay trời đẹp. " * 20, encoding="utf-8")
    assert check_cv_file(note)["code"] == "not_cv"


def test_invoice_with_contact_dates_and_summary_is_not_cv():
    # từng lọt: email + sđt + "Issue date - Due date" + chữ "Summary" (2026-11-10)
    invoice = ("Invoice #2026-0412\nBilled to: Delta Trading Co.   billing@delta.example   +84 28 3822 1234\n"
               "Issue date 01/10/2026 - Due date 15/10/2026\nItem   Qty   Unit price   Amount\n"
               "Summary of charges: subtotal 220.00, VAT 22.00, total 242.00 USD.\nPayment by bank transfer within 14 days.")
    assert code(invoice) == "not_cv"
    check_text(CV)  # CV thật có mục cốt lõi vẫn qua (không raise)
