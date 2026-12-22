import sys
import threading
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import main  # noqa: E402  (nạp trước mọi test, như lúc chạy thật: agent.graph.nodes đưa src/embeddings/main.py lên đầu sys.path)


@pytest.fixture()
def client(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from web import runs, sessions

    monkeypatch.setattr(runs, "warm_up", lambda: None)          # không nạp model khi startup
    monkeypatch.setattr(runs, "_prefetch", lambda run_id, ready: ready.set())  # không tìm job thật lúc chờ review
    monkeypatch.setattr(runs, "RUN_DIR", tmp_path / "web_runs")  # không đọc / ghi logs/ thật
    monkeypatch.setattr(runs, "UPLOAD_DIR", tmp_path / "web_uploads")
    monkeypatch.setattr(runs, "_runs", {})
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)

    started = []  # thread nền runs mở (lượt, lô, confirm): test chờ chúng xong thay vì poll theo đồng hồ

    class Thread(threading.Thread):
        def start(self):
            super().start()
            started.append(self)

    def settle():
        while started:
            started.pop().join()

    for m in (runs, sessions):
        monkeypatch.setattr(m, "threading", types.SimpleNamespace(**{**vars(threading), "Thread": Thread}))
    with TestClient(main.app) as c:
        c.settle = settle
        yield c


@pytest.fixture()
def recruiting(client, monkeypatch):
    """Phiên tuyển dụng không cần model: skills[text JD] = yêu cầu máy trích, khớp nguyên văn, chấm fit bằng fit(cv, jd).
    calls đếm số lần gọi LLM."""
    from agent import explain

    r = types.SimpleNamespace(skills={}, calls={"extract": [], "fit": []}, fit=lambda cv, jd: ([.2, .5, .3], 1, 0.0))

    def extract(job):
        r.calls["extract"].append(job["description"])
        return r.skills.get(job["description"], ["Excel", "SAP"]), {}, 0.0

    def predict(cv, jd):
        r.calls["fit"].append((cv, jd))
        return r.fit(cv, jd)

    monkeypatch.setattr(explain, "extract_job_skills", extract)
    monkeypatch.setattr("agent.fit.predict_fit_probs", predict)

    def session(*texts, name="Kế toán Q4", confirm=True):
        res = client.post("/api/sessions", json={"name": name, "jds": [{"title": f"Vị trí {t}", "text": t} for t in texts or ("Cần Excel",)]})
        assert res.status_code == 201, res.text
        sid = res.json()["session_id"]
        for j in client.get(f"/api/sessions/{sid}").json()["jds"] if confirm else []:
            assert client.patch(f"/api/sessions/{sid}/jds/{j['id']}", json={"confirmed": True}).status_code == 200
        client.settle()
        return sid

    r.session = session
    return r
