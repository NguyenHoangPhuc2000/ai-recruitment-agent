import json

from agent.chat import build_prompt, facts_text

RESULT = {
    "cv": {"name": "An", "title": "Dev", "years_experience": 4, "education": "BSc", "skills": ["Python", "SQL"]},
    "integrity": {"level": "clean", "findings": ["inconsistency"], "cv_issues": ["missing_name"],
                  "inconsistencies": [{"rule": "overlap", "severity": "low", "detail": "A chồng B 14 tháng"}]},
    "jobs": [{"name": "Backend Dev", "company": "ACME", "experience_level": "Mid", "matched_skills": ["Python"],
              "missing_skills": ["Go", "Kafka"]}],
}


def test_facts_text_has_counts_and_flags():
    t = facts_text(RESULT)
    assert "1/3 yêu cầu" in t and "Chưa thấy trong CV: Go, Kafka" in t
    assert "overlap (low): A chồng B 14 tháng" in t and "missing_name" in t


def test_prompt_caps_history_and_wraps_cv_data():
    hist = [{"role": "user" if i % 2 == 0 else "assistant", "text": f"msg{i}"} for i in range(10)]
    p = build_prompt(RESULT, "Ai hợp nhất?", hist)
    assert "<cv_data>" in p and "msg9" in p and "msg3" not in p and p.rstrip().endswith("Trợ lý:")
    assert "HR hỏi: Ai hợp nhất?" in p


def _sse(resp):
    return [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]


def test_chat_endpoint(client, monkeypatch):
    from web import runs

    monkeypatch.setattr(runs, "get", lambda rid: {"status": "done", "result": RESULT} if rid == "ok" else None)
    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: iter(["Việc ", "Backend Dev."]))
    r = client.post("/api/runs/ok/chat/stream", json={"question": "Việc nào hợp?"})
    evs = _sse(r)
    assert evs[-1]["final"]["text"] == "Việc Backend Dev." and evs[0]["text"].strip() == "Việc"
    assert client.post("/api/runs/ok/chat", json={"question": "x"}).json()["source"] == "llm"
    assert client.post("/api/runs/none/chat", json={"question": "x"}).status_code == 404
    assert client.post("/api/runs/ok/chat", json={"question": ""}).status_code == 422
    assert client.post("/api/runs/ok/chat", json={"question": "x", "history": [{"role": "system", "text": "t"}]}).status_code == 422


def test_unusable_answers_become_template(client, monkeypatch):
    from agent.chat import NO_ANSWER, usable

    assert not usable("DỮ KIỆN KHÔNG TIN CẬY") and not usable("ok") and usable("Việc hợp nhất là Backend Dev tại ACME.")
    from web import runs

    monkeypatch.setattr(runs, "get", lambda rid: {"status": "done", "result": RESULT})
    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: iter(["DỮ KIỆN KHÔNG TIN CẬY"]))
    r = client.post("/api/runs/x/chat", json={"question": "Ở đâu?"}).json()
    assert r["source"] == "template" and r["text"] == NO_ANSWER


def test_best_question_answered_from_facts_not_llm(client, monkeypatch):
    from agent.chat import direct_best, usable
    from web import runs

    assert direct_best(RESULT, "Việc nào hợp nhất, còn thiếu gì?").startswith("Việc hợp nhất là Backend Dev - ACME: CV đáp ứng 1/3")
    assert direct_best(RESULT, "Tóm tắt ứng viên") is None and direct_best({"jobs": []}, "hợp nhất") is None
    assert usable("Việc 1 hợp nhất với kỹ năng Python.", 2) and not usable("Việc 3 hợp nhất với kỹ năng Python.", 2)
    monkeypatch.setattr(runs, "get", lambda rid: {"status": "done", "result": RESULT})
    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: (_ for _ in ()).throw(AssertionError("không gọi LLM")))
    r = client.post("/api/runs/x/chat", json={"question": "Việc nào tốt nhất?"}).json()
    assert r["source"] == "facts" and "Backend Dev" in r["text"]
