import sys
import threading
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture()
def client(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import main
    from web import runs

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

    monkeypatch.setattr(runs, "threading", types.SimpleNamespace(**{**vars(threading), "Thread": Thread}))
    with TestClient(main.app) as c:
        c.settle = settle
        yield c
