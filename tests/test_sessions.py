import json
import time

import pytest

from tests.test_api import PDF, fake_agent  # noqa: F401  (fixture dùng lại)


@pytest.fixture(autouse=True)
def _short_jd_ok(monkeypatch):
    monkeypatch.setattr("web.sessions._MIN_JD_WORDS", 1)  # các test cũ dùng JD 2-3 từ
    monkeypatch.setattr("web.sessions._MIN_JD_UNIQUE_WORDS", 1)


def pdf(n):
    return (f"cv{n}.pdf", PDF[1] + str(n).encode(), PDF[2])


def make(client, name="Kế toán Q4", **kw):
    r = client.post("/api/sessions", json={"name": name, **kw})
    assert r.status_code == 201
    return r.json()["session_id"]


def _requirements(skills, hard_requirements=None):
    return {
        "skills": [
            {"skill": skill, "jd_evidence": skill, "aliases": [], "requirement_type": "hard", "category": "domain"}
            for skill in skills
        ],
        "hard_requirements": hard_requirements or [],
    }


def _patch_requirements_cache(monkeypatch, explain):
    def cached(job, model=None):
        requirements, tokens, seconds = explain.extract_job_requirements(job)
        return requirements, tokens, seconds, False

    monkeypatch.setattr(explain, "cached_job_requirements", cached)


def test_create_list_get(client):
    sid = make(client, jd_title="Kế toán tổng hợp", jd_text="Yêu cầu 3 năm kinh nghiệm")
    s = client.get(f"/api/sessions/{sid}").json()
    assert s["name"] == "Kế toán Q4" and s["jd_title"] == "Kế toán tổng hợp" and s["runs"] == []
    assert [x["id"] for x in client.get("/api/sessions").json()] == [sid]
    assert client.get("/api/sessions").json()[0]["n_runs"] == 0


def test_validation_and_missing(client):
    assert client.post("/api/sessions", json={"name": ""}).status_code == 422
    assert client.post("/api/sessions", json={"name": "x", "jd_text": "a" * 6001}).status_code == 422
    assert client.get("/api/sessions/nope").status_code == 404
    assert client.get("/api/sessions/..%2Fx").status_code == 404
    r = client.post("/api/runs", files={"file": PDF}, data={"session_id": "nope"})
    assert r.status_code == 404
    assert client.post("/api/batches", files=[("files", PDF)], data={"session_id": "nope"}).status_code == 404


def test_runs_and_batches_join_session(client, fake_agent):
    sid = make(client)
    rid = client.post("/api/runs", files={"file": pdf(1)}, data={"session_id": sid}).json()["run_id"]
    t = time.time()
    while client.get(f"/api/runs/{rid}").json()["status"] not in ("review", "done", "error") and time.time() - t < 5:
        time.sleep(0.02)
    bid = client.post("/api/batches", files=[("files", pdf(2)), ("files", pdf(3))], data={"session_id": sid}).json()["batch_id"]
    t = time.time()
    while client.get(f"/api/batches/{bid}").json()["finished"] < 2 and time.time() - t < 5:
        time.sleep(0.02)
    s = client.get(f"/api/sessions/{sid}").json()
    assert len(s["runs"]) == 3 and s["runs"][0]["id"] == rid
    assert [r["batch"] for r in s["runs"]] == [None, bid, bid]
    assert client.get(f"/api/sessions/{sid}").json()["runs"][1]["top_job"] == "Kế toán tổng hợp"
    assert client.get(f"/api/runs/{rid}").json()["session"] == sid
    other = make(client, "Khác")
    assert client.get(f"/api/sessions/{other}").json()["runs"] == []  # phiên khác không lẫn lượt


def test_ranking(client, fake_agent, monkeypatch):
    from agent import explain

    class M:  # khớp theo nguyên văn, không cần bge-m3
        def match(self, skills, phrases, text):
            ok = [s for s in skills if s in phrases]
            return {"matched": [(s, "x") for s in ok], "missing": [s for s in skills if s not in ok], "text_only": []}

    monkeypatch.setattr(explain, "SkillMatcher", M)
    skills = [["Excel", "Kế toán"]]
    monkeypatch.setattr(explain, "extract_job_requirements", lambda job: (_requirements(skills[0]), {}, 0.0))
    _patch_requirements_cache(monkeypatch, explain)
    assert client.get("/api/sessions/nope/ranking").status_code == 404
    assert client.get(f"/api/sessions/{make(client)}/ranking").status_code == 400  # không có JD
    sid = make(client, jd_text="Cần Excel, Kế toán")
    skills[0] = []  # LLM lỗi: báo lỗi và không lưu cache rỗng
    assert client.get(f"/api/sessions/{sid}/ranking").status_code == 400
    skills[0] = ["Excel", "Kế toán"]
    assert client.get(f"/api/sessions/{sid}/ranking").json()["ranking"] == []
    bid = client.post("/api/batches", files=[("files", PDF)], data={"session_id": sid}).json()["batch_id"]
    t = time.time()
    while client.get(f"/api/batches/{bid}").json()["finished"] < 1 and time.time() - t < 5:
        time.sleep(0.02)
    r = client.get(f"/api/sessions/{sid}/ranking").json()
    assert [x["skill"] for x in r["jd"]["skills"]] == ["Excel", "Kế toán"] and len(r["ranking"]) == 1
    assert r["ranking"][0]["skill_score"] == len(r["ranking"][0]["matched"]) / 2
    assert r["ranking"][0]["score"] == round(
        0.65 * r["ranking"][0]["skill_score"] + 0.25 * r["ranking"][0]["hard_score"]
        + 0.10 * (r["ranking"][0]["jd_sim"] or 0), 4,
    )
    # lượt xong trong phiên có JD: đã so với toàn văn CV, chỉ lưu kết quả so (không lưu text)
    rid = r["ranking"][0]["id"]
    fit = client.get(f"/api/runs/{rid}").json()["session_fit"]
    assert r["ranking"][0]["basis"] == "cv_text" and fit["skills"] == ["Excel", "Kế toán"]
    assert set(fit) == {"skills", "matched", "missing", "jd_sim", "hard_score", "hard_notes"}
    skills[0] = ["SAP"]  # JD sửa sau khi CV đã chạy, không còn toàn văn (graph giả không có text) -> lùi về hồ sơ đã parse
    client.patch(f"/api/sessions/{sid}", json={"jd_text": "Cần SAP"})
    r = client.get(f"/api/sessions/{sid}/ranking").json()
    assert [x["skill"] for x in r["jd"]["skills"]] == ["SAP"] and r["ranking"][0]["basis"] == "parsed"
    # toàn văn còn trong bộ nhớ: sửa JD thì so lại với toàn văn, lưu kết quả so mới, vẫn không lưu / trả text
    from web import runs

    runs._runs[rid]["_cv"] = ({"skills": ["SAP"]}, "Dùng SAP 3 năm")
    skills[0] = ["SAP", "Excel"]
    client.patch(f"/api/sessions/{sid}", json={"jd_text": "Cần SAP, Excel"})
    row = client.get(f"/api/sessions/{sid}/ranking").json()["ranking"][0]
    assert row["basis"] == "cv_text" and row["matched"] == ["SAP"] and row["not_seen"] == ["Excel"]
    saved = (runs.RUN_DIR / f"{rid}.json").read_text(encoding="utf-8")
    assert '"_cv"' not in saved and "Dùng SAP" not in saved and "_cv" not in client.get(f"/api/runs/{rid}").json()
    assert client.get(f"/api/runs/{rid}").json()["session_fit"]["skills"] == ["SAP", "Excel"]


def test_ranking_similar_is_not_matched(client, fake_agent, monkeypatch):
    """Kỹ năng chỉ khớp nhờ so nghĩa ("≈ ...") là mức "gần giống": nửa điểm, không nằm trong "đã có"; nếu toàn văn CV có
    chữ thì vẫn là "đã có"."""
    from agent import explain
    from web import runs

    class M:
        def match(self, skills, phrases, text):
            ev = {"Excel": "nguyên văn trong CV", "Payroll processing": "≈ Invoice processing (0.74)", "Lead generation": "≈ Sales (0.73)"}
            return {"matched": [(s, ev[s]) for s in skills if s in ev], "missing": [s for s in skills if s not in ev], "text_only": []}

    monkeypatch.setattr(explain, "SkillMatcher", M)
    jd = [["Excel"]]
    monkeypatch.setattr(explain, "extract_job_requirements", lambda job: (_requirements(jd[0]), {}, 0.0))
    _patch_requirements_cache(monkeypatch, explain)
    sid = make(client, jd_text="Cần Excel")
    bid = client.post("/api/batches", files=[("files", PDF)], data={"session_id": sid}).json()["batch_id"]
    t = time.time()
    while client.get(f"/api/batches/{bid}").json()["finished"] < 1 and time.time() - t < 5:
        time.sleep(0.02)
    rid = client.get(f"/api/sessions/{sid}").json()["runs"][0]["id"]
    runs._runs[rid]["_cv"] = ({"skills": ["Excel"]}, "Excel. Generated 40 leads per month. Processed invoices.")
    jd[0] = ["Excel", "Payroll processing", "Lead generation", "SAP"]
    client.patch(f"/api/sessions/{sid}", json={"jd_text": "Cần Excel, Payroll processing, Lead generation, SAP"})  # đổi JD -> so lại với toàn văn ở trên
    row = client.get(f"/api/sessions/{sid}/ranking").json()["ranking"][0]
    assert row["matched"] == ["Excel", "Lead generation"]  # "Generated ... leads" có chữ trong CV: không còn là gần giống
    assert row["similar"] == [["Payroll processing", "Invoice processing"]] and row["not_seen"] == ["SAP"]
    assert row["skill_score"] == (2 + 0.5) / 4
    assert row["score"] == round(0.65 * row["skill_score"] + 0.25 * row["hard_score"] + 0.10 * row["jd_sim"], 4)
    from agent.chat import session_facts

    facts = session_facts(["Excel", "Payroll processing", "Lead generation", "SAP"], [row])
    assert "đáp ứng 2/4 kỹ năng JD" in facts and 'Payroll processing (CV ghi "Invoice processing")' in facts


def test_structured_jd_filters_aliases_and_scores_hard_requirements(client, monkeypatch):
    from agent import explain
    from web import sessions

    jd_text = (
        "Credit Risk Management role. Requires credit analysis and loan underwriting. "
        "At least 5 years of experience and previous banking experience are required."
    )
    raw = {
        "skills": [
            {
                "skill": "Credit Risk Management",
                "jd_evidence": "Credit Risk Management",
                "aliases": ["credit analysis", "loan underwriting", "management", "fake banking phrase", "credit analysis"],
                "requirement_type": "hard",
                "category": "domain",
            },
            {
                "skill": "Customer Service",
                "jd_evidence": "customer service",
                "aliases": [],
                "requirement_type": "preferred",
                "category": "domain",
            },
        ],
        "hard_requirements": [
            {"type": "min_years_experience", "value": "5 years", "jd_evidence": "At least 5 years of experience"},
            {"type": "domain_experience", "value": "banking", "jd_evidence": "previous banking experience"},
        ],
    }
    monkeypatch.setattr(explain, "extract_job_requirements", lambda job: (raw, {}, 0.0))
    _patch_requirements_cache(monkeypatch, explain)
    sid = make(client, jd_title="Credit Risk Analyst", jd_text=jd_text)
    session = sessions._load(sid)
    jd = sessions._jd_requirements(session)

    assert jd["skills"] == [{
        "skill": "Credit Risk Management",
        "jd_evidence": "Credit Risk Management",
        "aliases": ["credit analysis", "loan underwriting"],
        "requirement_type": "hard",
        "category": "domain",
    }]
    assert jd["dropped"] == ["Customer Service"]

    class MissingMatcher:
        def match(self, skills, phrases, text):
            return {"matched": [], "missing": list(skills), "text_only": []}

    matched = sessions._match_with_aliases(
        MissingMatcher(), jd, [], "Performed credit analysis while working in banking for 4 years.",
    )
    assert matched["matched"][0][0] == "Credit Risk Management"
    assert matched["matched"][0][1].startswith("Khớp qua cụm tương đương")
    assert matched["missing"] == []

    hard_score, notes = sessions._hard_requirement_score(
        jd, {"years_experience": 4}, "Performed credit analysis while working in banking for 4 years.",
    )
    assert hard_score == 0.9 and len(notes) == 2


def test_session_accepts_jd_with_only_hard_requirements(client, monkeypatch):
    from agent import explain
    from web import sessions

    raw = {
        "skills": [],
        "hard_requirements": [
            {"type": "location", "value": "Toronto", "jd_evidence": "based in Toronto"},
        ],
    }
    monkeypatch.setattr(explain, "cached_job_requirements", lambda job, model: (raw, {}, 0.0, False))
    sid = make(client, jd_title="Analyst", jd_text="This role is based in Toronto and supports financial reporting.")

    jd = sessions._jd_requirements(sessions._load(sid))

    assert jd["skills"] == []
    assert jd["hard_requirements"] == raw["hard_requirements"]


def test_legacy_session_jd_is_migrated(client):
    from web import sessions

    sid = make(client, jd_title="Accountant", jd_text="Excel is required")
    session = sessions._load(sid)
    session["jd"] = {"skills": ["Excel"], "dropped": ["Customer Service"]}
    sessions._path(sid).write_text(json.dumps(session), encoding="utf-8")

    jd = sessions._jd_requirements(session)

    assert jd["skills"] == [{
        "skill": "Excel",
        "jd_evidence": "Excel",
        "aliases": [],
        "requirement_type": "preferred",
        "category": "domain",
    }]
    assert jd["hard_requirements"] == [] and jd["dropped"] == ["Customer Service"]


def test_rank_weights_alias_and_hard_scores(monkeypatch):
    from web import runs, sessions

    jd = {
        "skills": [{
            "skill": "Credit Risk Management",
            "jd_evidence": "Credit Risk Management",
            "aliases": ["credit analysis"],
            "requirement_type": "hard",
            "category": "domain",
        }],
        "hard_requirements": [],
        "dropped": [],
    }
    session = {"id": "rankcase001", "jd_title": "Credit Analyst", "jd_text": "Credit Risk Management", "jd": jd}
    fit = {
        "skills": ["Credit Risk Management"],
        "matched": [["Credit Risk Management", "Khớp qua cụm tương đương “credit analysis” — CV ghi: credit analysis"]],
        "missing": [],
        "jd_sim": 0.4,
        "hard_score": 0.8,
        "hard_notes": [],
    }
    run = {
        "id": "run1",
        "status": "done",
        "session_fit": fit,
        "filename": "cv.pdf",
        "cv": {},
        "integrity_level": "clean",
        "inconsistencies": [],
    }
    monkeypatch.setattr(sessions, "_load", lambda sid: session)
    monkeypatch.setattr(sessions, "get", lambda sid: {"runs": [run]})
    monkeypatch.setattr(runs, "refit", lambda rid: None)
    sessions._rank_cache.pop(session["id"], None)

    row = sessions.rank(session["id"])["ranking"][0]

    assert row["alias_matched"] == ["Credit Risk Management"] and row["matched"] == []
    assert row["skill_score"] == 0.75
    assert row["final_score"] == row["score"] == 0.7275


def test_edit_and_delete(client, monkeypatch):
    from agent import explain

    calls = []
    def extract_requirements(job):
        calls.append(job["description"])
        return _requirements(["Excel", "excel", "2 năm kinh nghiệm"]), {}, 0.0

    monkeypatch.setattr(explain, "extract_job_requirements", extract_requirements)
    _patch_requirements_cache(monkeypatch, explain)
    sid = make(client, jd_text="Cần Excel")
    assert [x["skill"] for x in client.get(f"/api/sessions/{sid}/ranking").json()["jd"]["skills"]] == ["Excel"]
    assert client.patch(f"/api/sessions/{sid}", json={"name": "Tên mới"}).status_code == 200
    client.get(f"/api/sessions/{sid}/ranking")
    assert len(calls) == 1  # chỉ đổi tên: giữ kỹ năng đã trích
    client.patch(f"/api/sessions/{sid}", json={"jd_text": "Cần SAP"})
    client.get(f"/api/sessions/{sid}/ranking")
    s = client.get(f"/api/sessions/{sid}").json()
    assert calls == ["Cần Excel", "Cần SAP"] and s["name"] == "Tên mới" and s["jd_text"] == "Cần SAP"
    assert client.patch(f"/api/sessions/{sid}", json={"name": ""}).status_code == 422
    assert client.patch("/api/sessions/nope", json={"name": "x"}).status_code == 404
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404 and client.delete(f"/api/sessions/{sid}").status_code == 404
    assert client.get("/api/sessions").json() == []


def test_sessions_page(client):
    r = client.get("/sessions")
    assert r.status_code == 200 and "sessions.js" in r.text and client.get("/static/sessions.js").status_code == 200


# --------------------------------------------------------------------------
# Chat cấp phiên
# --------------------------------------------------------------------------
ROWS = [
    {"id": "a", "filename": "a.pdf", "cv": {"name": "An", "title": "Kế toán", "years_experience": 4}, "matched": ["Excel", "GAAP"],
     "not_seen": ["SAP"], "flags": [{"rule": "overlap", "severity": "low", "detail": "A chồng B 14 tháng"}]},
    {"id": "b", "filename": "b.pdf", "cv": {"name": "Bình"}, "matched": ["Excel"], "not_seen": ["GAAP", "SAP"], "flags": []},
]


def test_session_chat_answers(client, monkeypatch):
    from agent.chat import NO_ANSWER_SESSION
    from web import sessions

    sid = make(client, jd_text="Cần Excel, GAAP, SAP")
    monkeypatch.setattr(sessions, "rank", lambda s: {"jd": {"skills": ["Excel", "GAAP", "SAP"]}, "ranking": ROWS})
    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: (_ for _ in ()).throw(AssertionError("không gọi LLM")))
    ask = lambda q: client.post(f"/api/sessions/{sid}/chat", json={"question": q}).json()  # noqa: E731
    for q in ("CV nào hợp nhất?", "CV nào hợp JD nhất?"):  # thứ hạng trả thẳng từ dữ kiện
        r = ask(q)
        assert r["source"] == "facts" and "An" in r["text"] and "2/3" in r["text"]
    r = ask("Ai chưa thấy kỹ năng GAAP?")  # các câu dữ kiện trả lời được: bằng code, không gọi LLM
    assert r["source"] == "facts" and "đã có ở CV 1 (An)" in r["text"] and "chưa thấy trong CV ở CV 2 (Bình)" in r["text"]
    r = ask("So sánh hai CV đầu bảng")
    assert r["source"] == "facts" and "Cả hai đều có: Excel" in r["text"] and "Chỉ CV 1 có: GAAP" in r["text"] and "Cả hai đều chưa thấy: SAP" in r["text"]
    r = ask("CV nào có điểm cần xem lại?")
    assert r["source"] == "facts" and "CV 1 (An): A chồng B 14 tháng" in r["text"] and "Bình" not in r["text"]

    prompts = []
    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: (prompts.append(payload["prompt"]), iter(["CV 1 có nhiều năm kinh nghiệm hơn."]))[1])
    r = ask("Ai nhiều kinh nghiệm hơn?")
    assert r["source"] == "llm" and "<cv_data>" in prompts[0] and "overlap (low): A chồng B 14 tháng" in prompts[0]
    assert "CV 2 (b.pdf): Bình" in prompts[0] and "Dữ kiện của phiên này" in prompts[0]

    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: iter(["CV 7 thiếu rất nhiều kỹ năng."]))  # CV không tồn tại
    r = client.post(f"/api/sessions/{sid}/chat", json={"question": "Ai thiếu?"}).json()
    assert r["source"] == "template" and r["text"] == NO_ANSWER_SESSION
    # câu tự do nói về một CV: gọi kỹ năng đã có là thiếu, hoặc bịa mâu thuẫn -> thay bằng dòng dữ kiện của CV đó
    for bad in ("An có 4 năm kinh nghiệm nhưng thiếu GAAP và SAP.", "CV 2 phù hợp. Mâu thuẫn giữa Excel và GAAP."):
        monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout, bad=bad: iter([bad]))
        r = ask("Nhận xét ứng viên này")
        assert r["source"] == "facts" and r["text"].startswith("CV ") and "Đã có:" in r["text"]
    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: iter(["An có 4 năm kinh nghiệm, chưa thấy SAP trong CV."]))
    assert ask("Nhận xét ứng viên này")["source"] == "llm"  # đúng dữ kiện: giữ câu của model
    from agent.chat import session_fix

    rows3 = ROWS + [{"id": "c", "filename": "c.pdf", "cv": {"name": "Chi"}, "matched": [], "not_seen": ["Excel", "GAAP", "SAP"], "flags": []}]
    fix = lambda t: session_fix(t, rows3, True)  # noqa: E731
    # câu nói về nhiều CV: kiểm từng vế
    assert fix("CV 1 có Excel và GAAP, chưa thấy SAP; CV 2 có Excel nhưng thiếu GAAP và SAP.") is None
    assert fix("CV 1 thiếu SAP nhưng có Excel. CV 3 chưa phù hợp, không đáp ứng kỹ năng nào.") is None
    assert fix("CV 1 có Excel, còn CV 2 có Excel và GAAP.").startswith("CV 2 (b.pdf)")  # nói "có" kỹ năng chưa thấy
    assert fix("CV 1 đáp ứng tốt. CV 2 thì thiếu Excel.").startswith("CV 2 (b.pdf)")  # gọi kỹ năng đã có là thiếu
    assert fix("CV 1 đáp ứng tốt, CV 2 thì thiếu Excel.") is None  # giới hạn: hai CV trong một vế (nối bằng dấu phẩy) không kiểm kỹ năng
    out = fix("CV 2 và CV 3 phù hợp với vị trí Marketing.")  # khen CV không đáp ứng kỹ năng JD nào
    assert out.startswith("CV 3 (c.pdf)") and "CV 2" not in out
    assert fix("An và Chi đều là ứng viên tốt.").startswith("CV 3 (c.pdf)")  # theo tên khi không có số
    # gọi chung "hai CV / cả hai": điều nói ra phải đúng với mọi CV
    two = lambda t: session_fix(t, ROWS, True)  # noqa: E731
    out = two("Không, hai CV này chưa phù hợp do thiếu các kỹ năng như GAAP, SAP.")  # An có GAAP
    assert out.startswith("CV 1 (a.pdf)") and "CV 2" not in out
    assert two("Cả hai đều có Excel và chưa thấy SAP.") is None
    assert two("Cả hai đều có Excel và GAAP.").startswith("CV 2 (b.pdf)")  # Bình chưa thấy GAAP
    assert two("Không, CV 1 có Excel và GAAP.") is None  # "Không," đầu câu không phải nói thiếu kỹ năng
    assert two("Hai CV 1 và 2 đều có Excel.") is None
    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: iter(["DỮ KIỆN: JD yêu cầu: Excel, GAAP, SAP."]))  # chép lại prompt
    assert ask("Nhận xét ứng viên này")["source"] == "template"
    r = ask("Ai chưa thấy kỹ năng nào của JD?")  # bằng code, không tới LLM
    assert r["source"] == "facts" and "CV 1 (An): SAP." in r["text"] and "CV 2 (Bình): GAAP, SAP." in r["text"]
    assert ask("Ai thiếu?")["source"] == "template"


def test_session_chat_errors(client, monkeypatch):
    from web import sessions

    assert client.post("/api/sessions/nope/chat", json={"question": "x"}).status_code == 404
    sid = make(client, jd_text="Cần Excel")
    monkeypatch.setattr(sessions, "rank", lambda s: {"jd": {"skills": ["Excel"]}, "ranking": []})
    assert client.post(f"/api/sessions/{sid}/chat", json={"question": "x"}).status_code == 409  # chưa CV nào xong

    def boom(s):
        raise ValueError("Không trích được kỹ năng nào từ JD")
    monkeypatch.setattr(sessions, "rank", boom)
    assert client.post(f"/api/sessions/{sid}/chat", json={"question": "x"}).status_code == 400
    assert client.post(f"/api/sessions/{sid}/chat", json={"question": ""}).status_code == 422


def test_session_chat_without_jd_lists_cvs(client, monkeypatch):
    from web import runs, sessions

    sid = make(client)
    sessions.add_runs(sid, ["r1"])
    res = {"cv": {"name": "An", "title": "Dev", "years_experience": 3, "skills": ["Python"]},
           "integrity": {"inconsistencies": [{"rule": "years_mismatch", "severity": "medium", "detail": "khai 9 năm"}]}}
    monkeypatch.setattr(runs, "get", lambda rid: {"id": rid, "filename": "r1.pdf", "status": "done", "result": res})
    prompts = []
    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: (prompts.append(payload["prompt"]), iter(["CV 1 là An, có kỹ năng Python."]))[1])
    r = client.post(f"/api/sessions/{sid}/chat", json={"question": "Tóm tắt các CV"}).json()
    assert r["source"] == "llm" and "không có JD" in prompts[0] and "years_mismatch (medium): khai 9 năm" in prompts[0]


def test_duplicate_cv_is_rejected_in_session(client, fake_agent):
    sid = make(client)
    r = client.post("/api/runs", files={"file": pdf(1)}, data={"session_id": sid})
    assert r.status_code == 202
    rid = r.json()["run_id"]
    assert client.post("/api/runs", files={"file": pdf(1)}, data={"session_id": sid}).status_code == 409
    t = time.time()
    while client.get(f"/api/runs/{rid}").json()["status"] not in ("review", "done", "error") and time.time() - t < 5:
        time.sleep(0.02)
    r = client.post("/api/batches", files=[("files", pdf(1)), ("files", pdf(2))], data={"session_id": sid})
    assert r.status_code == 202 and r.json()["skipped_duplicates"] == ["cv1.pdf"]


def test_short_or_nonsense_jd_is_refused(monkeypatch):
    from web import sessions

    monkeypatch.setattr(sessions, "_MIN_JD_WORDS", 25)
    monkeypatch.setattr(sessions, "_MIN_JD_UNIQUE_WORDS", 8)
    for bad in ("utyutyu", "utyutyu " * 40):
        with pytest.raises(ValueError):
            sessions._check_jd(bad)


def test_ground_jd_drops_invented_skills():
    from web.sessions import _ground_jd

    jd = ("Staff Accountant. Responsibilities: month-end close, general ledger maintenance, journal entries, account "
          "reconciliation, accounts payable, financial reporting. Requirements: proficiency in Microsoft Excel.")
    kept, dropped = _ground_jd(["General ledger", "Microsoft Excel", "Customer service", "Inventory management"],
                               "Staff Accountant", jd)
    assert kept == ["General ledger", "Microsoft Excel"] and dropped == ["Customer service", "Inventory management"]
    kept, _ = _ground_jd(["Customer service", "Sales", "Inventory management"], "teacher", "utyutyu " * 40)
    assert kept == []
