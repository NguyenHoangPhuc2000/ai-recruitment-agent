"""LLM lõi bản làm lại: trích kỹ năng JD theo đoạn (SkillSpan) và đọc CV 4 trường (DataTurks)."""
from agent import explain
from agent.span_tasks import chunk_groups, cv_prompt


def test_chunk_groups_limit_and_long_line_alone():
    assert chunk_groups(["a" * 1000, "b" * 600, "c" * 100, "d" * 2000]) == [[0], [1, 2], [3]]


def test_job_skills_chunked_merged_short_only(monkeypatch):
    prompts = []

    def fake(prompt, model):
        prompts.append(prompt)
        return {"skills": ["Python", "SQL", "python", "work in cross-functional teams daily", "Data analysis."]}, \
            {"prompt_tokens": 10, "completion_tokens": 5}, 0.1

    monkeypatch.setattr(explain, "llm_json", fake)
    skills, tokens, _ = explain.extract_job_skills({"title": "Data Analyst", "description": "We need Python. " * 200})
    assert len(prompts) >= 2  # mô tả dài -> nhiều đoạn
    assert skills == ["Python", "SQL", "Data analysis"]  # bỏ trùng, bỏ cụm > 4 từ, không cắt 12
    assert tokens == {"prompt_tokens": 10 * len(prompts), "completion_tokens": 5 * len(prompts)}


def test_cv_llm_fields_plus_contacts_by_code(monkeypatch):
    from parsers import cv_parser

    text = "Jane Doe\nData Analyst\njane.doe@mail.com | +1 (555) 123-4567\nSkills: SQL, Excel\nBachelor of Science"
    sent = {}

    def fake_generate(payload, timeout):
        sent.update(payload)
        return {"response": '{"name": "Jane Doe", "title": "Data Analyst", "education": "Bachelor of Science", "skills": ["SQL", "Excel"]}'}

    monkeypatch.setattr("llm_client.generate", fake_generate)
    res = cv_parser._llm_or_fallback(text)
    f = res["fields"]
    assert res["method"] == "llm" and sent["prompt"] == cv_prompt(text)
    assert f["email"] == "jane.doe@mail.com" and "555" in f["phone"]
    assert f["name"] == "Jane Doe" and f["skills"] == ["SQL", "Excel"]
