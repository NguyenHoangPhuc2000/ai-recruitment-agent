"""
test_api.py — kiểm thử API web (src/main.py + web/runs.py + web/suggest.py) không cần model.
CHẠY (từ thư mục gốc repo):  python -m pytest tests -q
"""

from types import SimpleNamespace

import pytest

PDF = ("cv.pdf", b"%PDF-1.4 fake", "application/pdf")
PNG = bytes([0x89, 0x50, 0x4E, 0x47]) + b"fake"


def wait_status(client, run_id, want):
    client.settle()
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] in want, f"run {run_id} không tới {want}: {run}"
    return run


# --------------------------------------------------------------------------
# Graph giả: parse_cv -> interrupt (review) -> resume -> các bước còn lại
# --------------------------------------------------------------------------
class FakeAgent:
    REST = ["retrieve_jobs", "rank_jobs", "explain_jobs", "verify_explanations", "career_advice", "log_to_db"]

    def __init__(self, fail_after_resume=False):
        self.states, self.fail = {}, fail_after_resume

    def stream(self, payload, config, stream_mode="updates"):
        tid = config["configurable"]["thread_id"]
        if isinstance(payload, dict):
            cv = {"name": "A", "title": "Kế toán", "years_experience": 2, "education": "Cử nhân", "skills": ["Excel"]}
            self.states[tid] = {"parsed_cv": cv, "cv_meta": {"pages": 1}, "agent_decisions": [],
                                "cv_clean_text": "Toàn văn CV: Excel"}
            yield {"parse_cv": {}}
            if payload.get("human_review", True):
                yield {"__interrupt__": (SimpleNamespace(value={"cv": cv, "decisions": []}),)}
                return
            resume = {}  # xử lý theo lô: chạy thẳng, không dừng hỏi
        else:
            if self.fail:
                raise RuntimeError("Ollama 500")
            resume = payload.resume
        st = self.states[tid]
        st["parsed_cv"] = {**st["parsed_cv"], **{k: v for k, v in resume.items() if not k.startswith("_")}}
        st["review"] = {"changed": [k for k in resume if k in ("title", "skills")]}
        st["final_ranking_report"] = [{"id": "j1", "name": "Kế toán tổng hợp", "company": "X", "matched_skills": ["Excel"],
                                       "missing_skills": ["SAP"], "reason": "khớp", "hr_facts": {"job": "j1"},
                                       "job_skills": ["Excel", "SAP"]}]
        st["career_advice"] = {"facts": {"learn": ["SAP"]}}
        for n in self.REST:
            yield {n: {}}

    def get_state(self, config):
        return SimpleNamespace(values=self.states[config["configurable"]["thread_id"]])


@pytest.fixture()
def fake_agent(monkeypatch):
    from web import runs

    agent = FakeAgent()
    monkeypatch.setattr(runs, "_agent", lambda: agent)
    return agent


# --------------------------------------------------------------------------
# Cơ bản
# --------------------------------------------------------------------------
def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"status": "running", "busy": False}


def test_home_and_docs(client):
    home = client.get("/").text
    assert 'href="/cv"' in home and 'href="/sessions"' in home  # trang chủ: chọn một trong hai luồng
    assert 'id="upload"' in client.get("/cv").text
    r = client.get("/?run=a%26b", follow_redirects=False)  # liên kết kết quả cũ
    assert r.status_code == 307 and r.headers["location"] == "/cv?run=a%26b"
    assert client.get("/openapi.json").status_code == 200


# --------------------------------------------------------------------------
# POST /api/runs: kiểm tra đầu vào
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name,data,code", [
    ("cv.exe", b"hello", 415),
    ("cv", b"hello", 415),
    ("cv.pdf", b"", 400),
    ("cv.pdf", b"x" * (10 * 1024 * 1024 + 1), 413),
], ids=["exe", "no-ext", "empty", "over-10MB"])
def test_upload_rejects_bad_file(client, monkeypatch, name, data, code):
    from web import runs

    monkeypatch.setattr(runs, "start", lambda *a, **k: pytest.fail("không được chạy agent"))
    assert client.post("/api/runs", files={"file": (name, data)}).status_code == code


def test_upload_rejects_fake_extension(client, monkeypatch):
    from web import runs

    monkeypatch.setattr(runs, "start", lambda *a, **k: pytest.fail("không được chạy agent"))
    for name, data in [("cv.pdf", b"not a pdf at all"), ("cv.docx", b"PK-not-a-zip"), ("cv.png", b"GIF89a"),
                       ("cv.txt", b"MZ\x00\x00binary")]:
        r = client.post("/api/runs", files={"file": (name, data)})
        assert r.status_code == 415 and r.json()["detail"]["code"] == "bad_signature", name


def test_validate_cv_endpoint(client):
    r = client.post("/api/validate-cv", files={"file": ("cv.docx", b"PK-not-a-zip")})
    assert r.status_code == 200 and r.json()["ok"] is False and r.json()["code"] == "bad_signature"
    assert client.post("/api/validate-cv", files={"file": ("cv.exe", b"x")}).status_code == 415
    assert client.post("/api/validate-cv", files={"file": ("cv.txt", b"x")}).json()["code"] == "no_text"


@pytest.mark.parametrize("form", [{"market": "us"}, {"lang": "fr"}, {"level": "Boss"}, {"max_age_days": "400"},
                                  {"max_age_days": "-1"}, {"employment_type": "gig"}, {"work_mode": "moon"},
                                  {"education": "doctor"}])
def test_upload_rejects_bad_filters(client, form):
    assert client.post("/api/runs", files={"file": PDF}, data=form).status_code == 422


def test_upload_passes_clamped_top_k_and_filters(client, monkeypatch):
    from web import runs

    seen = {}
    monkeypatch.setattr(runs, "start", lambda fn, data, top_k, filters, session="": seen.update(fn=fn, top_k=top_k, f=filters) or "abc123")
    r = client.post("/api/runs", files={"file": ("My CV.PNG", PNG, "image/png")},
                    data={"top_k": "99", "market": "vn", "lang": "", "max_age_days": "30"})
    assert r.status_code == 202 and r.json() == {"run_id": "abc123"}
    assert seen == {"fn": "My CV.PNG", "top_k": 10, "f": {"market": "vn", "max_age_days": 30}}
    client.post("/api/runs", files={"file": PDF})  # mặc định: chỉ tin Việt Nam
    assert seen["f"] == {"market": "vn"}
    client.post("/api/runs", files={"file": PDF}, data={"market": "all"})  # cả LinkedIn khi người dùng chọn
    assert seen["f"] == {}


def test_upload_busy_returns_429(client):
    from web import runs

    with runs._busy:  # đang có lượt khác giữ máy
        r = client.post("/api/runs", files={"file": PDF})
    assert r.status_code == 429


# --------------------------------------------------------------------------
# Trọn vòng đời 1 lượt: review -> confirm -> done -> giải thích / tư vấn (cache)
# --------------------------------------------------------------------------
def test_run_lifecycle(client, fake_agent, monkeypatch):
    from agent import hr_reasoning
    from web import runs

    r = client.post("/api/runs", files={"file": PDF})
    assert r.status_code == 202
    rid = r.json()["run_id"]

    run = wait_status(client, rid, {"review"})
    assert run["profile"]["cv"]["title"] == "Kế toán"
    steps = {s["node"]: s["status"] for s in run["steps"]}
    assert steps["parse_cv"] == "done" and steps["review_profile"] == "waiting"
    assert not list(runs.UPLOAD_DIR.glob("*")), "file CV phải bị xoá sau khi đọc"
    assert not client.get("/api/health").json()["busy"], "lúc chờ người dùng phải nhả máy"

    # chưa xong -> chưa có giải thích, chưa nhận đánh giá
    assert client.post(f"/api/runs/{rid}/jobs/0/explain").status_code == 404
    assert client.post(f"/api/runs/{rid}/jobs/0/feedback", json={"vote": "up"}).status_code == 404

    r = client.post(f"/api/runs/{rid}/confirm", json={"title": "  Kế toán tổng hợp ", "skills": ["Excel", "excel", "SAP"]})
    assert r.status_code == 202
    run = wait_status(client, rid, {"done", "error"})
    assert run["status"] == "done", run.get("error")
    assert all(s["status"] == "done" for s in run["steps"])
    assert run["result"]["cv"]["title"] == "Kế toán tổng hợp"
    assert run["result"]["cv"]["skills"] == ["Excel", "SAP"]
    assert run["result"]["jobs"][0]["id"] == "j1"
    assert (runs.RUN_DIR / f"{rid}.json").exists()

    # confirm lần 2 -> 409
    assert client.post(f"/api/runs/{rid}/confirm", json={}).status_code == 409

    calls = []
    monkeypatch.setattr(hr_reasoning, "generate",
                        lambda task, facts, vocab=(): calls.append(task) or {"text": f"{task} ok", "source": "llm"})
    for _ in range(2):
        r = client.post(f"/api/runs/{rid}/jobs/0/explain")
        assert r.status_code == 200 and r.json()["text"] == "explain ok"
    assert client.post(f"/api/runs/{rid}/jobs/5/explain").status_code == 404
    assert client.post(f"/api/runs/{rid}/career-advice").json()["text"] == "career ok"
    assert calls == ["explain", "career"], "kết quả LLM phải được cache"

    # đánh giá hợp / không hợp: lưu theo lượt, bỏ chọn được, giá trị lạ bị từ chối
    vote = lambda v, i=0: client.post(f"/api/runs/{rid}/jobs/{i}/feedback", json={"vote": v})  # noqa: E731
    assert vote("down").json() == {"vote": "down"}
    assert client.get(f"/api/runs/{rid}").json()["result"]["jobs"][0]["feedback"] == "down"
    assert vote(None).status_code == 200 and "feedback" not in client.get(f"/api/runs/{rid}").json()["result"]["jobs"][0]
    assert vote("up").status_code == 200
    assert vote("maybe").status_code == 422 and vote("up", 5).status_code == 404

    m = client.get("/metrics")
    assert 'agent_job_feedback_total{vote="up"}' in m.text
    assert m.status_code == 200 and m.headers["content-type"].startswith("text/plain")
    assert 'agent_runs_total{status="done"}' in m.text and 'agent_step_seconds_count{node="parse_cv"}' in m.text

    # khởi động lại server: lượt đọc lại từ đĩa, cache còn
    runs._runs.clear()
    again = client.get(f"/api/runs/{rid}").json()
    assert again["status"] == "done" and again["result"]["jobs"][0]["llm_explain"]["text"] == "explain ok"
    assert again["result"]["jobs"][0]["feedback"] == "up"

    # Ollama lỗi tạm thời không dính cache; câu bị check() loại thì giữ
    job = runs._load_for_update(rid)["result"]["jobs"][0]
    job["llm_explain"] = {"text": "mẫu", "source": "template", "note": "LLM lỗi (ConnectionError)"}
    assert client.post(f"/api/runs/{rid}/jobs/0/explain").json()["text"] == "explain ok"
    job = runs._load_for_update(rid)["result"]["jobs"][0]
    job["llm_explain"] = {"text": "mẫu", "source": "template", "note": "quá dài"}
    assert client.post(f"/api/runs/{rid}/jobs/0/explain").json()["text"] == "mẫu"


def test_batch(client, fake_agent, recruiting):
    from web import runs

    sid = recruiting.session()
    data = {"session_id": sid}
    assert client.post("/api/batches", files=[("files", PDF)]).status_code == 422  # lô luôn thuộc một phiên
    assert client.post("/api/batches", files=[("files", ("a.exe", b"x", "text/plain"))], data=data).status_code == 415
    assert client.post("/api/batches", files=[("files", PDF)] * (runs.MAX_BATCH + 1), data=data).status_code == 422
    r = client.post("/api/batches", files=[("files", PDF), ("files", ("b.png", PNG, "image/png"))], data=data)
    assert r.status_code == 202
    bid = r.json()["batch_id"]
    client.settle()
    b = client.get(f"/api/batches/{bid}").json()
    assert b["total"] == 2 and [x["status"] for x in b["runs"]] == ["done", "done"], b
    assert b["runs"][1]["filename"] == "b.png" and b["runs"][0]["jobs"] == []
    assert client.get(f"/api/runs/{b['runs'][0]['id']}").json()["batch"] == bid  # mở chi tiết như lượt thường
    assert client.get("/api/batches/nope").status_code == 404 and runs.get_batch("../x") is None


def test_run_error_is_reported(client, monkeypatch):
    from web import runs

    monkeypatch.setattr(runs, "_agent", lambda agent=FakeAgent(fail_after_resume=True): agent)
    rid = client.post("/api/runs", files={"file": PDF}).json()["run_id"]
    wait_status(client, rid, {"review"})
    client.post(f"/api/runs/{rid}/confirm", json={})
    run = wait_status(client, rid, {"done", "error"})
    assert run["status"] == "error" and "Ollama 500" in run["error"]
    assert any(s["status"] == "error" for s in run["steps"])


def test_confirm_invalid_and_missing(client, fake_agent):
    assert client.post("/api/runs/nope/confirm", json={}).status_code == 404
    rid = client.post("/api/runs", files={"file": PDF}).json()["run_id"]
    wait_status(client, rid, {"review"})
    assert client.post(f"/api/runs/{rid}/confirm", json={"years_experience": "abc"}).status_code == 422
    assert client.post(f"/api/runs/{rid}/confirm", json={"skills": "Excel"}).status_code == 422


def test_get_run_not_found_and_path_traversal(client):
    from web import runs

    assert client.get("/api/runs/doesnotexist").status_code == 404
    assert runs.get("../../.env") is None and runs.get("..") is None


# --------------------------------------------------------------------------
# clean_edits: chuẩn hoá hồ sơ người dùng gửi
# --------------------------------------------------------------------------
def test_clean_edits():
    from web.runs import MAX_SKILLS, clean_edits

    out = clean_edits({"title": "x" * 500, "years_experience": "3.0", "skills": [" Python", "python", "", None, "SQL"],
                       "name": "bị bỏ", "allow_training": 1})
    assert len(out["title"]) == 200 and out["years_experience"] == 3 and isinstance(out["years_experience"], int)
    assert out["skills"] == ["Python", "SQL"] and "name" not in out and out["allow_training"] is True
    assert clean_edits({"years_experience": 99})["years_experience"] == 60
    assert clean_edits({"years_experience": -2})["years_experience"] == 0
    assert clean_edits({"years_experience": 1.5})["years_experience"] == 1.5
    assert clean_edits({"years_experience": ""})["years_experience"] is None
    assert len(clean_edits({"skills": [f"s{i}" for i in range(100)]})["skills"]) == MAX_SKILLS
    with pytest.raises(ValueError):
        clean_edits({"years_experience": "ba năm"})


# --------------------------------------------------------------------------
# Gợi ý khi sửa hồ sơ (từ điển giả, không cần DB)
# --------------------------------------------------------------------------
@pytest.fixture()
def vocab(monkeypatch):
    from web import suggest

    data = {"skill": [("Python", "python", 900), ("PostgreSQL", "postgresql", 300), ("Kế toán thuế", "ke toan thue", 120),
                      ("Microsoft Excel", "microsoft excel", 800), ("Excel", "excel", 500)],
            "title": [("Kế toán tổng hợp", "ke toan tong hop", 50), ("Data Analyst", "data analyst", 40)]}
    data = {k: [(d, suggest.fold(d), n) for d, _, n in v] for k, v in data.items()}
    monkeypatch.setattr(suggest, "_vocab", data)
    return data


def test_suggest(client, vocab):
    items = client.get("/api/suggest", params={"q": "py"}).json()["items"]
    assert items[0] == {"text": "Python", "count": 900, "match": "prefix"}
    # bỏ dấu, khớp đầu từ
    assert client.get("/api/suggest", params={"kind": "title", "q": "ke toan"}).json()["items"][0]["text"] == "Kế toán tổng hợp"
    assert client.get("/api/suggest", params={"q": "toan"}).json()["items"][0]["match"] == "word"
    # gõ sai
    fuzzy = client.get("/api/suggest", params={"q": "pyhton"}).json()["items"]
    assert fuzzy and fuzzy[0]["text"] == "Python" and fuzzy[0]["match"] == "fuzzy"
    # loại trừ kỹ năng đã có
    texts = [i["text"] for i in client.get("/api/suggest", params={"q": "excel", "exclude": "Excel"}).json()["items"]]
    assert "Excel" not in texts and "Microsoft Excel" in texts
    assert client.get("/api/suggest", params={"q": ""}).json()["items"] == []
    assert len(client.get("/api/suggest", params={"q": "e", "limit": 999}).json()["items"]) <= 20
    assert client.get("/api/suggest", params={"kind": "company", "q": "a"}).status_code == 422


def test_suggest_check(client, vocab):
    items = client.get("/api/suggest/check", params={"items": "python|Pyhton|xyzabc"}).json()["items"]
    assert items[0] == {"text": "python", "known": True, "canonical": "Python"}
    assert items[1]["known"] is False and items[1]["suggestion"] == "Python"
    assert items[2] == {"text": "xyzabc", "known": False, "suggestion": None}


# --------------------------------------------------------------------------
# Admin: mã truy cập + kiểm tra đầu vào
# --------------------------------------------------------------------------
def test_admin_disabled_without_token(client):
    assert client.get("/api/admin/tasks").status_code == 503


def test_admin_auth(client, monkeypatch):
    from web import admin

    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    monkeypatch.setattr(admin, "list_tasks", lambda: [])
    assert client.get("/api/admin/tasks").status_code == 401
    assert client.get("/api/admin/tasks", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert client.get("/api/admin/tasks", headers={"X-Admin-Token": "s3cret"}).json() == []


def test_admin_validation(client, monkeypatch):
    from web import admin

    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    h = {"X-Admin-Token": "s3cret"}
    monkeypatch.setattr(admin, "add_job", lambda *a: pytest.fail("không được ghi job sai"))
    job = {"title": "Kế toán", "company": "X", "description": "d" * 60}
    assert client.post("/api/admin/jobs", json={**job, "experience": "Boss"}, headers=h).status_code == 422
    assert client.post("/api/admin/jobs", json={**job, "description": "ngắn"}, headers=h).status_code == 422
    assert client.post("/api/admin/tasks/rm-rf", json={}, headers=h).status_code == 404
    assert client.post("/api/admin/tasks/crawl", json={"limit": 0}, headers=h).status_code == 422


def test_upload_passes_metadata_filters(client, monkeypatch):
    from web import runs

    seen = {}
    monkeypatch.setattr(runs, "start", lambda fn, data, top_k, filters, session="": seen.update(f=filters) or "abc123")
    r = client.post("/api/runs", files={"file": PDF}, data={"employment_type": "contract", "work_mode": "remote",
                                                           "education": "bachelor", "has_salary": "true"})
    assert r.status_code == 202
    assert seen["f"] == {"market": "vn", "employment_type": "contract", "work_mode": "remote", "education": "bachelor",
                         "has_salary": True}
