import time

from tests.test_api import PDF, fake_agent  # noqa: F401  (fixture dùng lại)


def make(client, name="Kế toán Q4", **kw):
    r = client.post("/api/sessions", json={"name": name, **kw})
    assert r.status_code == 201
    return r.json()["session_id"]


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
    rid = client.post("/api/runs", files={"file": PDF}, data={"session_id": sid}).json()["run_id"]
    t = time.time()
    while client.get(f"/api/runs/{rid}").json()["status"] not in ("review", "done", "error") and time.time() - t < 5:
        time.sleep(0.02)
    bid = client.post("/api/batches", files=[("files", PDF), ("files", PDF)], data={"session_id": sid}).json()["batch_id"]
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
    monkeypatch.setattr(explain, "extract_job_skills", lambda job: (skills[0], {}, 0.0))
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
    assert r["jd"]["skills"] == ["Excel", "Kế toán"] and len(r["ranking"]) == 1
    assert r["ranking"][0]["score"] == len(r["ranking"][0]["matched"]) / 2


def test_sessions_page(client):
    r = client.get("/sessions")
    assert r.status_code == 200 and "sessions.js" in r.text and client.get("/static/sessions.js").status_code == 200
