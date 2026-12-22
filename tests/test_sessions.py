import threading

import pytest

from tests.test_api import PDF, fake_agent  # noqa: F401  (fixture dùng lại)


def pdf(n):
    return (f"cv{n}.pdf", PDF[1] + str(n).encode(), PDF[2])


def submit(client, sid, *ns):
    r = client.post("/api/batches", files=[("files", pdf(n)) for n in ns], data={"session_id": sid})
    assert r.status_code == 202, r.text
    return r.json()


def ranking(client, sid, jd=""):
    r = client.get(f"/api/sessions/{sid}/ranking", params={"jd": jd})
    assert r.status_code == 200, r.text
    return r.json()


def restart(client, monkeypatch):
    """Server tắt rồi bật lại: mất bộ nhớ, còn đĩa."""
    import main
    from web import runs

    client.settle()
    monkeypatch.setattr(runs, "_runs", {})
    main._warm_up()


def test_create_list_get(client, recruiting):
    sid = recruiting.session("Cần Excel", "Cần SAP", confirm=False)
    s = client.get(f"/api/sessions/{sid}").json()
    assert s["name"] == "Kế toán Q4" and s["runs"] == [] and [j["id"] for j in s["jds"]] == ["1", "2"]
    assert s["jds"][0]["skills"] == ["Excel", "SAP"] and not s["jds"][0]["confirmed"]  # trích sẵn, chờ HR duyệt
    lst = client.get("/api/sessions").json()
    assert [x["id"] for x in lst] == [sid] and lst[0]["n_runs"] == 0 and lst[0]["jd_titles"] == ["Vị trí Cần Excel", "Vị trí Cần SAP"]


def test_validation_and_missing(client, recruiting):
    ok = {"title": "x", "text": "Cần Excel"}
    for body in ({"name": "", "jds": [ok]}, {"name": "x"}, {"name": "x", "jds": []}, {"name": "x", "jds": [{"text": " "}]},
                 {"name": "x", "jds": [{"text": "a" * 6001}]}):
        assert client.post("/api/sessions", json=body).status_code == 422, body
    assert client.get("/api/sessions/nope").status_code == 404
    assert client.get("/api/sessions/..%2Fx").status_code == 404
    assert client.get("/api/sessions/nope/ranking").status_code == 404
    assert client.post("/api/sessions/nope/jds", json=ok).status_code == 404
    assert client.post("/api/runs", files={"file": PDF}, data={"session_id": "nope"}).status_code == 404
    assert client.post("/api/batches", files=[("files", PDF)], data={"session_id": "nope"}).status_code == 404
    sid = recruiting.session()
    assert client.patch(f"/api/sessions/{sid}/jds/9", json={"title": "x"}).status_code == 404
    assert client.get(f"/api/sessions/{sid}/ranking?jd=9").status_code == 404
    assert client.patch(f"/api/sessions/{sid}/jds/1", json={"skills": []}).status_code == 400  # JD đã duyệt không được trống yêu cầu


def test_runs_and_batches_join_session(client, fake_agent, recruiting):
    sid = recruiting.session()
    rid = client.post("/api/runs", files={"file": pdf(1)}, data={"session_id": sid}).json()["run_id"]
    client.settle()
    bid = submit(client, sid, 2, 3)["batch_id"]
    client.settle()
    s = client.get(f"/api/sessions/{sid}").json()
    assert len(s["runs"]) == 3 and s["runs"][0]["id"] == rid and [r["batch"] for r in s["runs"]] == [None, bid, bid]
    assert client.get(f"/api/runs/{rid}").json()["session"] == sid
    # lô chỉ đọc hồ sơ: không tìm việc cho ứng viên
    run = client.get(f"/api/runs/{s['runs'][1]['id']}").json()
    assert run["status"] == "done" and not run["result"]["jobs"] and all(x["status"] == "done" for x in run["steps"])
    assert client.get(f"/api/sessions/{recruiting.session()}").json()["runs"] == []  # phiên khác không lẫn lượt


def test_requirements_must_be_confirmed_first(client, fake_agent, recruiting):
    sid = recruiting.session(confirm=False)
    assert client.post("/api/batches", files=[("files", PDF)], data={"session_id": sid}).status_code == 409
    assert client.get(f"/api/sessions/{sid}/ranking").status_code == 400
    jd = client.patch(f"/api/sessions/{sid}/jds/1", json={"skills": ["Excel", " excel ", "GAAP"], "confirmed": True}).json()
    assert jd["skills"] == ["Excel", "GAAP"] and jd["confirmed"]
    submit(client, sid, 1)
    client.settle()
    llm = lambda: [len(recruiting.calls[k]) for k in ("extract", "fit")]  # noqa: E731
    n = llm()
    client.patch(f"/api/sessions/{sid}/jds/1", json={"skills": ["Excel"]})  # sửa yêu cầu: so lại kỹ năng, không gọi LLM
    client.settle()
    r = ranking(client, sid)
    assert r["pending"] == 0 and r["ranking"][0]["matched"] == ["Excel"] and r["ranking"][0]["score"] == 1 and r["ranking"][0]["band"] == 2
    assert llm() == n


def test_extraction_failure_can_be_retried(client, recruiting):
    recruiting.skills["Cần Excel"] = []  # LLM lỗi: phiên vẫn tạo được
    sid = recruiting.session(confirm=False)
    assert client.patch(f"/api/sessions/{sid}/jds/1", json={"confirmed": True}).status_code == 400
    recruiting.skills["Cần Excel"] = ["Excel"]
    assert client.patch(f"/api/sessions/{sid}/jds/1", json={"text": "Cần Excel"}).json()["skills"] == ["Excel"]


def test_two_jds_parse_once_score_twice(client, fake_agent, recruiting):
    recruiting.skills.update({"JD A": ["Excel", "SAP"], "JD B": ["Excel"]})
    recruiting.fit = lambda cv, jd: ([.9, .1, 0.], 0, 0.0) if "JD A" in jd else ([.1, .5, .4], 1, 0.0)
    sid = recruiting.session("JD A", "JD B")
    parsed = []
    stream = fake_agent.stream
    fake_agent.stream = lambda *a, **k: (parsed.append(1), stream(*a, **k))[1]
    submit(client, sid, 1)
    client.settle()
    assert len(parsed) == 1 and len(recruiting.calls["fit"]) == 2
    a, b = ranking(client, sid)["ranking"][0], ranking(client, sid, "2")["ranking"][0]
    assert (a["band"], a["matched"], a["not_seen"], a["better_jd"]) == (0, ["Excel"], ["SAP"], "Vị trí JD B")
    assert (b["band"], b["score"], b["better_jd"]) == (2, 1, None)
    assert a["basis"] == "cv_text" and a["evidence"] == [["Excel", "nguyên văn trong CV"]]
    run = client.get(f"/api/runs/{a['id']}").text  # toàn văn CV không ra API
    assert "Toàn văn CV" not in run and "Toàn văn CV" not in client.get(f"/api/sessions/{sid}").text


def test_add_and_edit_jd_after_restart(client, fake_agent, recruiting, monkeypatch):
    sid = recruiting.session("JD A")
    submit(client, sid, 1, 2)
    restart(client, monkeypatch)
    jd = client.post(f"/api/sessions/{sid}/jds", json={"title": "B", "text": "JD B"}).json()
    assert jd["id"] == "2" and not jd["confirmed"]
    recruiting.calls["fit"].clear()
    client.patch(f"/api/sessions/{sid}/jds/2", json={"confirmed": True})
    client.settle()
    r = ranking(client, sid, "2")
    assert [x["basis"] for x in r["ranking"]] == ["cv_text"] * 2 and r["pending"] == 0 and r["ranking"][0]["p_fit"] == .8
    assert [(cv, j.splitlines()[1]) for cv, j in recruiting.calls["fit"]] == [("Toàn văn CV: Excel", "JD B")] * 2  # JD cũ không chấm lại
    # sửa nội dung: trích lại, chờ duyệt, rồi chấm lại cả fit
    recruiting.skills["JD B2"] = ["GAAP"]
    jd = client.patch(f"/api/sessions/{sid}/jds/2", json={"text": "JD B2", "confirmed": True}).json()
    assert jd["skills"] == ["GAAP"] and not jd["confirmed"]
    client.patch(f"/api/sessions/{sid}/jds/2", json={"confirmed": True})
    client.settle()
    assert ranking(client, sid, "2")["ranking"][0]["not_seen"] == ["GAAP"] and len(recruiting.calls["fit"]) == 4


def test_llm_failure_keeps_skills_and_scores_later(client, fake_agent, recruiting):
    good = recruiting.fit

    def down(cv, jd):
        raise ConnectionError("Ollama")
    recruiting.fit = down
    sid = recruiting.session()
    submit(client, sid, 1)
    client.settle()
    r = ranking(client, sid)
    assert r["pending"] == 1 and r["ranking"][0]["band"] is None and r["ranking"][0]["matched"] == ["Excel"]
    client.settle()
    recruiting.fit = good
    ranking(client, sid)  # xem lại bảng: chấm tiếp phần còn thiếu
    client.settle()
    r = ranking(client, sid)
    assert r["pending"] == 0 and r["ranking"][0]["band"] == 2


def test_old_session_reads_as_one_jd(client, recruiting):
    """Phiên và lượt lưu trước khi có nhiều JD: cùng thứ hạng, không gọi LLM."""
    from web import runs

    fit = lambda p, *ok: {"skills": ["Excel", "SAP"], "matched": [[s, "x"] for s in ok], "missing": [s for s in ("Excel", "SAP") if s not in ok], "fit": 1, "p_fit": p}  # noqa: E731
    old = {"r1": fit(.5, "Excel"), "r2": fit(.9), "r3": None, "r4": {**fit(.9, "Excel"), "skills": ["GAAP"]}}
    for rid, f in old.items():
        runs.write_json(runs.RUN_DIR / f"{rid}.json", {"id": rid, "filename": f"{rid}.pdf", "status": "done", "session": "old1", "session_fit": f,
                                                       "result": {"cv": {"name": rid, "skills": ["SAP"]}, "jobs": []}})
    runs.write_json(runs.RUN_DIR / "session_old1.json", {"id": "old1", "name": "Cũ", "jd_title": "Kế toán", "jd_text": "Cần Excel, SAP",
                                                         "created_at": 1, "runs": list(old), "jd": {"skills": ["Excel", "SAP"]}})
    r = ranking(client, "old1")
    assert [(x["id"], x["band"]) for x in r["ranking"]] == [("r2", 2), ("r1", 1)] and r["pending"] == 2
    client.settle()
    r = ranking(client, "old1")  # lượt chưa so / so với JD khác: chỉ còn hồ sơ đã đọc
    assert [(x["id"], x["band"], x["basis"]) for x in r["ranking"][2:]] == [("r3", None, "parsed"), ("r4", None, "parsed")]
    assert r["pending"] == 0 and not recruiting.calls["fit"] and client.get("/api/sessions").json()[0]["jd_titles"] == ["Kế toán"]
    # phiên cũ không có JD: xem được, muốn nộp thêm thì phải có JD
    runs.write_json(runs.RUN_DIR / "session_old2.json", {"id": "old2", "name": "Cũ", "jd_title": "", "jd_text": "", "created_at": 1, "runs": ["r1"]})
    assert len(client.get("/api/sessions/old2").json()["runs"]) == 1 and client.get("/api/sessions/old2/ranking").status_code == 400
    assert client.post("/api/batches", files=[("files", PDF)], data={"session_id": "old2"}).status_code == 409


def test_queue_survives_restart(client, fake_agent, recruiting, monkeypatch):
    """Server tắt lúc CV thứ hai đang chạy: khởi động lại thì mọi CV xong, không CV nào có hai lượt."""
    from web import runs

    sid = recruiting.session()
    at_second, go = threading.Event(), threading.Event()
    stream, n = fake_agent.stream, []

    def slow(*a, **k):
        n.append(1)
        if len(n) == 2:
            at_second.set()
            go.wait(10)
            raise RuntimeError("cannot schedule new futures after shutdown")
        yield from stream(*a, **k)
    fake_agent.stream = slow
    submit(client, sid, 1, 2, 3)
    assert at_second.wait(10)
    runs.stopping.set()
    go.set()
    client.settle()
    fake_agent.stream = stream
    assert len(list(runs.UPLOAD_DIR.iterdir())) == 2
    restart(client, monkeypatch)
    client.settle()
    rows = client.get(f"/api/sessions/{sid}").json()["runs"]
    assert [r["status"] for r in rows] == ["done"] * 3 and len(ranking(client, sid)["ranking"]) == 3
    assert list(runs.UPLOAD_DIR.iterdir()) == [] and not list(runs.RUN_DIR.glob("*.tmp"))


def test_lost_file_is_reported_and_can_be_resubmitted(client, fake_agent, recruiting, monkeypatch):
    from web import runs

    sid = recruiting.session()
    monkeypatch.setattr(runs, "_run_queue", lambda ids: None)  # server tắt trước khi CV nào chạy
    submit(client, sid, 1)
    for f in runs.UPLOAD_DIR.iterdir():
        f.unlink()
    restart(client, monkeypatch)
    row = client.get(f"/api/sessions/{sid}").json()["runs"][0]
    assert row["status"] == "error" and "nộp lại" in row["error"]
    assert submit(client, sid, 1)["skipped_duplicates"] == []  # cùng file: không bị coi là trùng, thay cho lượt lỗi
    rows = client.get(f"/api/sessions/{sid}").json()["runs"]
    assert len(rows) == 1 and rows[0]["id"] != row["id"]


def test_duplicates_are_skipped_by_name(client, fake_agent, recruiting):
    sid = recruiting.session()
    submit(client, sid, 1)
    client.settle()
    assert submit(client, sid, 1, 2)["skipped_duplicates"] == ["cv1.pdf"]
    client.settle()
    assert client.post("/api/batches", files=[("files", pdf(1))], data={"session_id": sid}).status_code == 409


def test_decisions_persist_per_jd(client, fake_agent, recruiting, monkeypatch):
    sid = recruiting.session("JD A", "JD B")
    submit(client, sid, 1)
    client.settle()
    rid = client.get(f"/api/sessions/{sid}").json()["runs"][0]["id"]
    put = lambda **b: client.put(f"/api/sessions/{sid}/decisions", json={"run_id": rid, "jd_id": "1", **b}).status_code  # noqa: E731
    assert put(decision="pick") == 200 and put(jd_id="2", decision="reject") == 200
    assert put(decision="hire") == 422 and put(jd_id="9", decision="pick") == 404 and put(run_id="nope", decision="pick") == 404
    restart(client, monkeypatch)
    assert [ranking(client, sid, j)["ranking"][0]["decision"] for j in "12"] == ["pick", "reject"]
    assert put(decision=None) == 200 and ranking(client, sid)["ranking"][0]["decision"] is None


def test_ranking_matches_words_only(client, fake_agent, recruiting, monkeypatch):
    """Hai mức: có chữ trong CV (nguyên văn, cùng từ gốc, tên gọi khác) kèm bằng chứng, hoặc chưa thấy; không gọi bge-m3."""
    from agent import explain

    monkeypatch.setattr(explain.SkillMatcher, "_encode_raw", lambda *a: pytest.fail("không được nhúng"))
    recruiting.skills["JD"] = ["Microsoft Excel", "Payroll processing", "Lead generation", "REST APIs", "SQL", "accounting"]
    stream = fake_agent.stream

    def with_text(payload, config, **k):
        for ev in stream(payload, config, **k):
            fake_agent.states[config["configurable"]["thread_id"]]["cv_clean_text"] = (
                "Kế toán. Excel. Generated 40 leads per month.\nProcessed invoices. RESTful API, MySQL")
            yield ev
    fake_agent.stream = with_text
    sid = recruiting.session("JD")
    submit(client, sid, 1)
    client.settle()
    row = ranking(client, sid)["ranking"][0]
    assert row["matched"] == ["Microsoft Excel", "Lead generation", "REST APIs", "SQL", "accounting"]
    assert row["not_seen"] == ["Payroll processing"] and row["score"] == 5 / 6
    assert dict(row["evidence"])["SQL"] == "CV ghi: MySQL" and dict(row["evidence"])["accounting"] == "CV ghi: Kế toán"
    from agent.chat import session_facts

    assert "đáp ứng 5/6 kỹ năng JD" in session_facts(recruiting.skills["JD"], [row])


def test_old_near_matches_are_converted():
    """Điểm cũ có mục so nghĩa: tên gọi khác thì là đã có, còn lại là chưa thấy (đợt cũ không còn toàn văn CV để so lại)."""
    from web.sessions import _fits

    old = {"skills": ["a"], "matched": [["GAAP", "nguyên văn trong CV"], ["Microsoft Excel", "≈ Excel (0.92)"], ["Tax Filing", "≈ Accounting (0.73)"]], "missing": ["SAP"]}
    f = _fits({"session_fit": old})["1"]
    assert f["matched"] == [["GAAP", "nguyên văn trong CV"], ["Microsoft Excel", "CV ghi: Excel"]] and f["missing"] == ["SAP", "Tax Filing"]


def test_rename_and_delete(client, fake_agent, recruiting, monkeypatch):
    from web import runs

    sid = recruiting.session()
    assert client.patch(f"/api/sessions/{sid}", json={"name": "Tên mới"}).status_code == 200
    assert client.get(f"/api/sessions/{sid}").json()["name"] == "Tên mới" and len(recruiting.calls["extract"]) == 1
    assert client.patch(f"/api/sessions/{sid}", json={"name": ""}).status_code == 422
    assert client.patch("/api/sessions/nope", json={"name": "x"}).status_code == 404
    submit(client, sid, 1)
    client.settle()
    texts = lambda: list(runs.RUN_DIR.glob("cvtext_*"))  # noqa: E731
    assert len(texts()) == 1
    # xoá khi còn CV đang chạy và đang chờ: không để lại toàn văn hay file CV nào
    running, go = threading.Event(), threading.Event()
    stream = fake_agent.stream

    def slow(*a, **k):
        running.set()
        go.wait(10)
        yield from stream(*a, **k)
    fake_agent.stream = slow
    submit(client, sid, 2, 3)
    assert running.wait(10)
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    go.set()
    client.settle()
    assert texts() == [] and list(runs.UPLOAD_DIR.iterdir()) == []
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


def test_session_chat_answers(client, monkeypatch, recruiting):
    from agent.chat import NO_ANSWER_SESSION
    from web import sessions

    sid = recruiting.session()
    monkeypatch.setattr(sessions, "rank", lambda s, jd: {"jd": {"skills": ["Excel", "GAAP", "SAP"]}, "ranking": ROWS})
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


def test_session_chat_errors(client, monkeypatch, recruiting):
    from web import sessions

    assert client.post("/api/sessions/nope/chat", json={"question": "x"}).status_code == 404
    sid = recruiting.session()
    monkeypatch.setattr(sessions, "rank", lambda s, jd: {"jd": {"skills": ["Excel"]}, "ranking": []})
    assert client.post(f"/api/sessions/{sid}/chat", json={"question": "x"}).status_code == 409  # chưa CV nào xong

    def boom(s, jd):
        raise ValueError("Hãy duyệt yêu cầu của JD")
    monkeypatch.setattr(sessions, "rank", boom)
    assert client.post(f"/api/sessions/{sid}/chat", json={"question": "x"}).status_code == 400
    assert client.post(f"/api/sessions/{sid}/chat", json={"question": ""}).status_code == 422


def test_session_chat_without_jd_lists_cvs(client, monkeypatch):
    from web import runs

    sid = "old1"  # phiên cũ, tạo khi JD còn là tuỳ chọn
    runs.write_json(runs.RUN_DIR / "session_old1.json", {"id": sid, "name": "Cũ", "jd_title": "", "jd_text": "", "created_at": 1, "runs": ["r1"]})
    res = {"cv": {"name": "An", "title": "Dev", "years_experience": 3, "skills": ["Python"]},
           "integrity": {"inconsistencies": [{"rule": "years_mismatch", "severity": "medium", "detail": "khai 9 năm"}]}}
    monkeypatch.setattr(runs, "get", lambda rid: {"id": rid, "filename": "r1.pdf", "status": "done", "result": res})
    prompts = []
    monkeypatch.setattr("llm_client.generate_stream", lambda payload, timeout: (prompts.append(payload["prompt"]), iter(["CV 1 là An, có kỹ năng Python."]))[1])
    r = client.post(f"/api/sessions/{sid}/chat", json={"question": "Tóm tắt các CV"}).json()
    assert r["source"] == "llm" and "không có JD" in prompts[0] and "years_mismatch (medium): khai 9 năm" in prompts[0]

def test_order_key():
    """Theo nhóm, trong nhóm theo P(Fit), hoà mới tới độ phủ; lượt cũ chỉ có nhãn vẫn xếp được; chưa chấm đứng cuối."""
    from agent.fit import fit_band
    from web.sessions import order_key

    assert [fit_band(0, .8), fit_band(2, .79), fit_band(0, .2), fit_band(1, .19)] == [2, 1, 1, 0]
    assert [fit_band(2, None), fit_band(1, None), fit_band(0, None), fit_band(None, None)] == [2, 1, 0, None]
    best = [(2, .9, .1), (2, None, 1.0), (1, .6, .8), (1, .6, .2), (1, .3, .9), (0, .1, .9), (0, None, .9), (None, None, 1.0)]
    assert sorted(best[::-1], key=lambda r: order_key(*r), reverse=True) == best


def test_session_facts_show_band():
    from agent.chat import session_facts

    rows = [{**ROWS[0], "band": 2}, {**ROWS[1], "band": 0}, ROWS[1]]
    a, b, c = session_facts(["Excel", "GAAP", "SAP"], rows).splitlines()[1:]
    assert "Máy xếp nhóm: Nên đọc trước." in a and "Máy xếp nhóm: Ít khả năng." in b and "Máy xếp" not in c
