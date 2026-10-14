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
