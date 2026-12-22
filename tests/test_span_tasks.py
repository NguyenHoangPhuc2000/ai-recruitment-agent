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


def test_contacts_phone_ignores_link_ids_dates_and_postcodes():
    from parsers.cv_parser import _contacts

    for text in ("indeed.com/r/Pratik-Vaidya/e88324548608d0bc", "linkedin.com/in/nitin-tr-588105129",
                 "https://www.indeed.com/r/A-B/4018c67548312089?isid=x", "from 30.07.2002 to till date", "07.2002 - 08.2005",
                 "June 2008\n\n2013, SQL Server", "2015 to 2015\n\n560029", "1st Aug 2011 - 30 Nov 2011"):
        assert _contacts(text)["phone"] == "", text
    for phone in ("+84 901 234 567", "0912345678", "(960) 481-5012", "+1 (555) 123-2012", "090.123.4567"):
        assert _contacts(f"linkedin.com/in/x-588105129\n2015 - 2016\nPhone: {phone} | Hanoi")["phone"] == phone


def test_cv_skills_drop_section_headings():
    from parsers.cv_parser import _normalize_llm

    skills = ["Skills", "Technical Skills:", "ADDITIONAL INFORMATION", "Python", "Training", "Computer Vision"]
    assert _normalize_llm({"skills": skills})["skills"] == ["Python", "Training", "Computer Vision"]


def test_cv_skills_drop_self_praise_keep_real_skills():
    from parsers.cv_parser import _normalize_llm

    praise = ["Good team worker", "Quick learner", "➢ Ability to work under pressure", "Hard worker and goal oriented", "patient",
              "Always ready to learn new skills", "Flexible and high adaptability", "Self Confidence"]
    real = ["Teamwork", "Team management", "Communication skills", "Fast API", "Patient care", "Workday", "Flexible budgeting",
            "Network Protocol Analyzers like Ethereal and WireShark"]
    assert _normalize_llm({"skills": praise + real})["skills"] == real


def test_fit_probs_from_ollama_logprobs(monkeypatch):
    from math import log

    import pytest

    from agent.fit import p_fit, predict_fit_probs

    def alt(t, p):
        return {"token": t, "logprob": log(p)}

    steps = [{"token": '{"', "top_logprobs": [alt('{"', 1)]},
             {"token": "Pot", "top_logprobs": [alt("Pot", .4), alt("No", .2), alt("Potential", .1), alt("Good", .1), alt("Bad", .2)]}]
    body = {"response": '{"fit": "Potential Fit"}', "logprobs": steps}
    monkeypatch.setattr("llm_client.generate", lambda payload, timeout: body)
    p, label, _ = predict_fit_probs("cv", "jd", "m")
    assert p == pytest.approx([.2, .5, .1]) and label == 1
    assert p_fit(p) == pytest.approx(.75)  # chuẩn hoá trên 3 nhãn
    body.pop("logprobs")  # server không trả logprobs
    p, label, _ = predict_fit_probs("cv", "jd", "m")
    assert p is None and label == 1 and p_fit(p) is None
