"""
test_data_pipeline.py — các bước của pipeline nạp job (crawler -> làm sạch -> chống trùng -> text nhúng), không cần mạng,
Postgres hay model. Metadata (lương, số năm, loại việc...) đã có ở test_job_sections.py.
"""

import pytest

from agent.dedupe import dedupe_jobs
from crawler.http import html_to_text
from crawler.run import embed_text, split_reposts
from crawler.sources import detect_lang, level_from, make_job


def test_html_to_text_keeps_blocks_drops_tags_and_blank_lines():
    html = "<h2>Yêu cầu</h2><ul><li>3 năm  Java</li><li></li><li>SQL&nbsp;Server</li></ul><script></script>"
    assert html_to_text(html) == "Yêu cầu\n3 năm Java\nSQL Server"
    assert html_to_text(None) == ""


@pytest.mark.parametrize("text, exp", [
    ("Nhân viên kinh doanh, lương thưởng hấp dẫn, làm việc tại Hà Nội", "vi"),
    ("Senior Java developer, 5 years experience with Spring Boot", "en"),
    ("", "en"),
])
def test_detect_lang(text, exp):
    assert detect_lang(text) == exp


@pytest.mark.parametrize("text, years, exp", [
    ("Experienced (non-manager)", None, "Associate"),   # nhãn VietnamWorks, không bị "manager" kéo lên
    ("Thực tập sinh Marketing", None, "Internship"),
    ("Trưởng phòng kế toán", None, "Mid-Senior level"),
    ("Giám đốc kinh doanh", None, "Director"),
    ("Kế toán", 0.5, "Entry level"),                    # không có nhãn -> theo số năm
    ("Kế toán", 5, "Mid-Senior level"),
    ("Kế toán", None, None),
])
def test_level_from(text, years, exp):
    assert level_from(text, years) == exp


def test_make_job_normalizes_and_embed_text_adds_salary_location():
    j = make_job("itviec", "42", "https://x/42", "  Data Analyst ", " ACME ", "  Phân tích dữ liệu bán hàng  ",
                 salary="20-30 triệu", location="TP.HCM")
    assert (j["job_id"], j["title"], j["company"], j["lang"]) == ("itviec-42", "Data Analyst", "ACME", "vi")
    assert j["skills"] == [] and j["crawled_at"].endswith("+00:00")
    assert embed_text(j) == "Phân tích dữ liệu bán hàng. Mức lương: 20-30 triệu. Địa điểm: TP.HCM"


def _job(jid, title, company, desc):
    return {"job_id": jid, "title": title, "company": company, "description": desc}


def test_dedupe_same_description_or_same_base_title_company():
    jobs = [_job("1", "Sales Manager - Hanoi", "J. Galt", "Lead the team"),
            _job("2", "Sales Manager (HCM)", "j.  galt", "Different text"),     # cùng tiêu đề gốc + công ty
            _job("3", "Cashier", "Other", "lead   the TEAM"),                    # mô tả giống hệt (bỏ hoa / khoảng)
            _job("4", "Cashier", "Other2", "Count money")]
    kept = dedupe_jobs(jobs)
    assert [j["job_id"] for j in kept] == ["1", "4"]
    assert [d["job_id"] for d in kept[0]["duplicates"]] == ["2", "3"]


class _Cur:
    """Cursor giả: job_postings đã có 1 tin của ACME."""

    def execute(self, sql, params):
        self.params = params

    def fetchall(self):
        return [("old-1", "Kế toán tổng hợp", "ACME", "Mô tả cũ")]


def test_split_reposts_against_db_and_within_batch():
    batch = [_job("n1", "Kế toán tổng hợp - Q1", "ACME", "Mô tả mới"),   # đăng lại tin trong DB
             _job("n2", "Thu ngân", "Shop", "Bán hàng"),
             _job("n3", "Thu ngân", "Shop 2", "bán  hàng"),              # trùng mô tả với n2 trong cùng lô
             _job("n4", "Lái xe", "", "Chở hàng")]                      # không ghi công ty: chỉ so mô tả
    cur = _Cur()
    new, dups = split_reposts(batch, cur)
    assert [j["job_id"] for j in new] == ["n2", "n4"]
    assert [(j["job_id"], rep) for j, rep in dups] == [("n1", "old-1"), ("n3", "n2")]
    assert cur.params[0] == ["acme", "shop", "shop 2"]   # chỉ hỏi DB theo công ty của lô
