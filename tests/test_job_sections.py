"""Luật metadata job (src/embeddings/job_sections.py): lương cột VN + số năm kinh nghiệm."""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src" / "embeddings"))  # cuối: không che src/main.py
from job_sections import _YEARS_RE, parse_salary_column  # noqa: E402

M = 1e6


@pytest.mark.parametrize("s,exp", [
    ("10tr-15tr ₫/tháng", (10 * M, 15 * M, "VND")), ("30-40 ₫/tháng", (30 * M, 40 * M, "VND")),
    ("800 - 2,000 USD", (800, 2000, "USD")), ("$$ 500-1,200 /tháng", (500, 1200, "USD")),
    ("$$ 13tr-17tr /tháng", (13 * M, 17 * M, "VND")), ("30-50M", (30 * M, 50 * M, "VND")),
    ("Up to 20m VND gross", (None, 20 * M, "VND")), ("Tới 35tr ₫/tháng", (None, 35 * M, "VND")),
    ("Từ 10tr ₫/tháng", (10 * M, None, "VND")), ("Up to $1800", (None, 1800, "USD")),
    ("3.000.000 - 5.000.000 VND", (3 * M, 5 * M, "VND")), ("1.5tr", (1.5 * M, 1.5 * M, "VND")),
    ("Thương lượng", None), ("You'll love it", None), ("1,000-1,500 ₫/tháng", None), (None, None),
])
def test_parse_salary_column(s, exp):
    r = parse_salary_column(s)
    assert (r and (r["min"], r["max"], r["currency"])) == exp


@pytest.mark.parametrize("s,exp", [
    ("at least 18 years of age", []), ("18 years old", []), ("a 21-year ageA", []),
    ("3+ years of experience", ["3"]), ("5-7 years experience", ["5"]), ("2 năm kinh nghiệm", ["2"]),
])
def test_years_ignores_age(s, exp):
    assert _YEARS_RE.findall(s) == exp


# Luật sửa 2026-10-15 theo lỗi đo trên 100 JD (eval_job_metadata), kiểm lại trên 30 JD holdout
from job_sections import extract_metadata  # noqa: E402


@pytest.mark.parametrize("s,exp", [("1.5 năm kinh nghiệm", ["1.5"]), ("2-year technical degree", []),
                                   ("a 4-year college degree", [])])
def test_years_decimal_and_degree(s, exp):
    assert _YEARS_RE.findall(s) == exp


@pytest.mark.parametrize("desc,field,exp", [
    ("Strong contract negotiation skills. Best Remote Employer award.", "employment_type", None),
    ("Strong contract negotiation skills. Best Remote Employer award.", "work_mode", None),
    ("Location: Denver. This is a W2 contract position, 6 month contract.", "employment_type", "contract"),
    ("Hybrid working model (2 WFH days/week).", "work_mode", "hybrid"),
    ("We hire hybrid testers who blend manual and automation skills.", "work_mode", None),
    ("Qualifications: Bachelor's degree required. Master's degree preferred.", "education", "bachelor"),
    ("Requirements: Ideal Skills:BA/BS or higher in chemistry.", "education", "bachelor"),
    ("Requirements: Tốt nghiệp Cao đẳng/Đại học chuyên ngành Marketing.", "education", "associate"),
    ("Technical Scrum Master needed. Requirements: Strong English.", "education", None),
    ("Qualifications: 5+ years of experience in QA, including 3+ years of supervision.", "years_required", 5),
    ("Requirements: Doctorate and 2 years of experience or Bachelor's and 8 years of experience.", "years_required", 2),
])
def test_extract_metadata_rules(desc, field, exp):
    assert extract_metadata("Job", desc)[field] == exp


def test_salary_k_suffix_and_vnd_column():
    assert extract_metadata("Job", "Pay range $100-$110k per year.")["salary"]["min"] == 100000
    assert parse_salary_column("3.000.000 per month")["currency"] == "VND"


@pytest.mark.parametrize("desc,exp", [
    ("Requirements: The REM must possess a minimum of one of the following: 4 year engineering degree with a minimum "
     "of 5 years of experience. Science degree with a minimum of 8 years. Non-degreed with a minimum of 12 years.", 5),
    ("Requirements: We have been a leader in engineering for more than 30 years. 2 years of experience required.", 2),
    ("Requirements: High school diploma and one year of prior related work experience required.", 1),
    ("Requirements: Admitted in good standing.3-5 years of legal experience, preferably at a law firm.", 3),
    ("Requirements: Minimum 1-2 years AV experience preferred.", None),
    ("Requirements: Có tối thiểu 2 - 4 năm kinh nghiệm BA, ưu tiên ứng viên biết SQL. Team building 1 lần/ 1 năm.", 2),
])
def test_years_rules_v2(desc, exp):
    assert extract_metadata("Job", desc)["years_required"] == exp


def test_meta_matches_same_meaning_as_qdrant_filter():
    from job_sections import meta_matches

    job = {"employment_type": "contract", "work_mode": None, "education": "master", "salary_currency": "USD"}
    assert meta_matches(job, {"employment_type": "contract", "has_salary": True})
    assert not meta_matches(job, {"work_mode": "remote"})            # không ghi chế độ -> không qua
    assert not meta_matches(job, {"education": "bachelor"})          # job đòi thạc sĩ > đại học
    assert meta_matches(job, {"education": "phd"})
    assert meta_matches({"education": None}, {"education": "high school"})  # không ghi bằng -> giữ
    assert not meta_matches({}, {"has_salary": True})
