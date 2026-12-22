import pytest

from parsers.jd_schema import validate_jd_fields


def test_clean_jd_unchanged():
    jd = {"required_skills": ["Python", "SQL"], "min_experience": 3, "education": "Bachelor"}
    assert validate_jd_fields(jd) == (jd, [])


def test_defaults_and_missing_skills():
    fields, issues = validate_jd_fields({})
    assert fields == {"required_skills": [], "min_experience": 0, "education": "Not specified"}
    assert issues == ["missing_required_skills"]  # JD không nêu năm / học vấn là bình thường, không phải issue


@pytest.mark.parametrize("raw,years", [("3+ years", 3), ("2-4 năm", 2), (5.0, 5), (None, 0), ("", 0)])
def test_min_experience_coercion(raw, years):
    fields, issues = validate_jd_fields({"required_skills": ["x"], "min_experience": raw})
    assert fields["min_experience"] == years and issues == []


def test_invalid_fields_fall_back_with_issue():
    fields, issues = validate_jd_fields({"required_skills": ["Go"], "min_experience": "nhiều", "education": ["BSc"]})
    assert fields == {"required_skills": ["Go"], "min_experience": 0, "education": "Not specified"}
    assert issues == ["invalid_education", "invalid_min_experience"]
    assert validate_jd_fields({"required_skills": ["Go"], "min_experience": 99})[1] == ["invalid_min_experience"]
    assert validate_jd_fields({"required_skills": 12})[1] == ["invalid_required_skills", "missing_required_skills"]


def test_skills_cleaned_and_capped():
    fields, _ = validate_jd_fields({"required_skills": [" Python ", "python", "", "SQL", 7]})
    assert fields["required_skills"] == ["Python", "SQL", "7"]
    assert validate_jd_fields({"required_skills": "Excel; SAP,\nGAAP"})[0]["required_skills"] == ["Excel", "SAP", "GAAP"]
    assert len(validate_jd_fields({"required_skills": [f"s{i}" for i in range(100)]})[0]["required_skills"]) == 60


def test_extra_keys_dropped_and_non_dict():
    assert set(validate_jd_fields({"required_skills": ["a"], "salary": "x"})[0]) == {"required_skills", "min_experience", "education"}
    assert validate_jd_fields("không phải dict") == ({"required_skills": [], "min_experience": 0, "education": "Not specified"},
                                                      ["invalid_jd", "missing_required_skills"])


def test_jd_parser_uses_schema(monkeypatch):
    from parsers import jd_parser

    assert jd_parser._validate_shape({"required_skills": "Python, SQL", "min_experience": "2+ years", "education": None}) == \
        {"required_skills": ["Python", "SQL"], "min_experience": 2, "education": "Not specified"}
    with pytest.raises(ValueError):
        jd_parser._validate_shape(["không phải object"])
    monkeypatch.setattr("llm_client.generate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Ollama tắt")))
    out = jd_parser.parse_jd("Tuyển lập trình viên Python 2 năm kinh nghiệm, biết Docker. Yêu cầu bằng Cử nhân.")  # fallback rule-based
    assert set(out) == {"required_skills", "min_experience", "education"} and "Python" in out["required_skills"]


def test_jd_node_reports_issues(monkeypatch):
    from agent.graph import nodes

    monkeypatch.setattr(nodes, "_parse_jd_impl", lambda text: {"required_skills": [], "min_experience": "?", "education": ""})
    out = nodes.jd_parsing_node({"raw_jd_text": "x", "execution_logs": []})
    assert out["parsed_jd"] == {"required_skills": [], "min_experience": 0, "education": "Not specified"}
    assert out["jd_issues"] == ["invalid_min_experience", "missing_required_skills"]
    assert "missing_required_skills" in out["execution_logs"][-1]
