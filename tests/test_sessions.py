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
