from datetime import date

from parsers.cv_consistency import check_consistency
from parsers.cv_schema import validate_cv_fields

AS_OF = date(2026, 11, 1)


def rules(text, skills=()):
    return {f["rule"] for f in check_consistency(text, {"skills": list(skills)}, AS_OF)}


def test_clean_cv_has_no_findings():
    text = "Experience\n  Dev, A Corp   01/2018 - 12/2020\n  Senior Dev, B Corp   01/2021 - Present\n3 years of experience"
    assert rules(text) == set()


def test_back_to_back_years_not_overlap():
    assert rules("Experience\n  A  2015 - 2018\n  B  2018 - 2020") == set()


def test_future_date():
    assert "future_date" in rules("Experience\n  Dev  03/2028 - Present")


def test_reversed_range():
    assert "reversed_range" in rules("Experience\n  Dev  06/2020 - 01/2019")


def test_overlap_over_12_months():
    assert "overlap" in rules("Experience\n  A  01/2015 - 12/2019\n  B  06/2016 - 12/2018")


def test_education_ranges_ignored():
    assert rules("Education\n  BSc  2012 - 2016\n\nExperience\n  Dev  2014 - 2016") == set()


def test_years_mismatch():
    text = "10 years of experience\n\nExperience\n  Dev  01/2023 - 12/2024"
    assert "years_mismatch" in rules(text)


def test_skill_years_exceeds_career():
    text = "8 years Python\n\nExperience\n  Dev  01/2023 - Present"
    assert "skill_years_exceeds" in rules(text, ["Python"])


def test_skill_years_vietnamese_phrase():
    text = "Với 9 năm kinh nghiệm về SQL\n\nExperience\n  Dev  01/2024 - Present"
    assert "skill_years_exceeds" in rules(text, ["SQL"])


def test_schema_bad_email_and_years_dropped():
    out, issues = validate_cv_fields({"name": "A", "title": "Dev", "email": "nope", "years_experience": 99,
                                      "skills": "Python, python, SQL", "extra": 1})
    assert out["email"] == "" and out["years_experience"] is None
    assert out["skills"] == ["Python", "SQL"] and out["extra"] == 1
    assert issues == ["invalid_email", "invalid_years_experience"]


def test_schema_missing_fields():
    _, issues = validate_cv_fields({})
    assert issues == ["missing_name", "missing_title", "missing_skills"]


def test_ocr_text_skips_summing_rules_and_downgrades_others():
    both = ("10 years of experience\n\nExperience\n  A  01/2015 - 12/2019\n  B  06/2016 - 12/2018\n"
            "  C  03/2028 - Present")
    plain = {f["rule"] for f in check_consistency(both, {}, AS_OF)}
    ocr = check_consistency(both, {}, AS_OF, ocr=True)
    assert {"overlap", "years_mismatch", "future_date"} <= plain
    assert [f["rule"] for f in ocr] == ["future_date"] and ocr[0]["severity"] == "low" and "OCR" in ocr[0]["detail"]


def test_same_range_written_twice_is_not_overlap():  # tóm tắt + mục kinh nghiệm cùng ghi một khoảng
    assert "overlap" not in rules("Summary  05/2000 - 11/2008\nExperience\n  Dev  05/2000 - 11/2008")


def test_career_span_containing_jobs_is_not_overlap():
    text = "Summary  1995 - Present\nExperience\n  A  01/2002 - 07/2012\n  B  09/2012 - 09/2014"
    assert "overlap" not in rules(text)


def test_real_overlap_between_two_jobs_still_flagged():
    assert "overlap" in rules("Experience\n  A  01/2018 - 12/2020\n  B  03/2019 - 06/2021")


def test_far_future_number_is_not_a_date():  # '2319-1902' (số điện thoại / mã) không phải khoảng làm việc
    assert rules("Contact 555-2319-1902\nExperience\n  Dev  2319 - 1902") == set()


def test_overlap_ignores_ranges_that_are_not_jobs():
    # đọc tay 84 cờ trên 300 CV thật (2026-11-10): 32/79 cờ overlap có một bên là hội viên / tình nguyện / câu kể
    from datetime import date

    from parsers.cv_consistency import check_consistency

    rules = lambda t: [f["rule"] for f in check_consistency(t, {}, date(2026, 11, 1))]  # noqa: E731
    job = "Experience\nHR Manager 06/2003 to 04/2011 Company Name\n"
    assert rules(job + "Professional Affiliations\nSHRM member 2006 - 2010\n") == []
    assert rules(job + "VOLUNTEER EXPERIENCE\nFood Pantry 01/2005 to 01/2009\n") == []
    assert rules(job + "Cut the budget each year from 2005-2008.\n") == []
    assert rules(job + "Information Technology Specialist 01/2005 to 01/2009 Company Name\n") == ["overlap"]  # hai việc thật vẫn bị cờ
    assert rules("Affiliations\nClub 2001 - 2005\nWork History\nAnalyst 01/2010 to 01/2014\nDeveloper 01/2011 to 01/2013\n") == ["overlap"]
    assert rules("Objective IT Specialist NOC Merit-2016-0031 Experienced analyst") == []  # mã hồ sơ, không phải khoảng ngày
