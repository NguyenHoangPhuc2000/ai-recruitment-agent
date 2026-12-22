"""
locustfile.py — test tải web app (src/main.py) với nhiều người dùng cùng lúc.

Hai kiểu người dùng:
  Browser  : mở trang, xem lại kết quả cũ, gõ sửa hồ sơ (gợi ý chức danh / kỹ năng theo từng ký tự, kiểm kỹ năng,
             kỹ năng hay đi kèm chức danh) — các API nhẹ, phải nhanh kể cả khi agent đang chạy một CV.
  Uploader : tải CV thật (cv_synth) -> chờ bước kiểm tra hồ sơ -> xác nhận -> chờ xong -> mở giải thích + tư vấn.
             Server chỉ chạy 1 lượt mỗi lúc: lượt tải lên khi máy bận nhận 429, người dùng chờ 20 s rồi thử lại.
             Thời gian trọn lượt (kể cả chờ hàng) ghi thành request giả "FULL RUN" để có p50/p95 trong báo cáo.

CHẠY (server đã bật ở :8000, từ thư mục gốc repo). Dùng 127.0.0.1, không dùng localhost: Windows thử IPv6 trước,
mỗi kết nối mới (mỗi lần tải file) bị cộng ~2 s:
  locust -f tests/load/locustfile.py --host http://127.0.0.1:8000 --headless -u 10 -r 2 -t 15m \
         --csv logs/locust/u10 --html logs/locust/u10.html
"""

import random
import time
from pathlib import Path

from locust import HttpUser, between, events, task

ROOT = Path(__file__).resolve().parents[2]
CVS = sorted((ROOT / "src" / "parsers" / "Eval" / "cv_synth" / "pdf").glob("cv_*.pdf"))[20:]  # khác 20 CV đo latency
OLD_RUNS = [p.stem for p in (ROOT / "logs" / "web_runs").glob("*.json")
            if not p.name.startswith(("session_", "batch_"))]  # cùng thư mục nhưng không phải lượt CV
TITLES = ["ke toan", "Data Analyst", "nhân viên kinh doanh", "Software Engineer", "Marketing", "Customer Service"]
SKILLS = ["python", "excel", "pyhton", "giao tiep", "sql", "tiếng anh", "photoshop", "sales"]


def typing(word):
    """Các tiền tố người dùng gõ dần (giao diện gọi gợi ý từ ký tự thứ 2)."""
    return [word[:i] for i in range(2, len(word) + 1)]


class Browser(HttpUser):
    weight = 9
    wait_time = between(1, 3)

    @task(1)
    def home(self):
        self.client.get("/")
        self.client.get("/static/app.js")
        self.client.get("/api/health")

    @task(2)
    def view_old_run(self):
        if OLD_RUNS:
            self.client.get(f"/api/runs/{random.choice(OLD_RUNS)}", name="/api/runs/[id]")

    @task(4)
    def edit_profile(self):
        title = random.choice(TITLES)
        for q in typing(title):
            self.client.get("/api/suggest", params={"kind": "title", "q": q}, name="/api/suggest?kind=title")
            time.sleep(0.1)
        self.client.get("/api/suggest/related-skills", params={"title": title}, name="/api/suggest/related-skills")
        skill = random.choice(SKILLS)
        for q in typing(skill):
            self.client.get("/api/suggest", params={"kind": "skill", "q": q}, name="/api/suggest?kind=skill")
            time.sleep(0.1)
        self.client.get("/api/suggest/check", params={"items": "|".join(random.sample(SKILLS, 4))},
                        name="/api/suggest/check")


class Uploader(HttpUser):
    fixed_count = 2  # 2 người tải CV cùng lúc -> luôn có người gặp 429 / phải chờ hàng
    wait_time = between(5, 15)

    def poll(self, run_id, want, timeout=900):
        t = time.time()
        while time.time() - t < timeout:
            run = self.client.get(f"/api/runs/{run_id}", name="/api/runs/[id] (poll)").json()
            if run["status"] in want:
                return run
            time.sleep(2)
        return None

    @task
    def full_run(self):
        cv = random.choice(CVS)
        t0 = time.perf_counter()
        n_busy = 0
        while True:
            with self.client.post("/api/runs", files={"file": (cv.name, cv.read_bytes(), "application/pdf")},
                                  catch_response=True) as r:
                if r.status_code == 429:  # máy bận: hành vi đúng, không tính là lỗi
                    r.success()
                    n_busy += 1
                    time.sleep(20)
                    continue
                if r.status_code != 202:
                    r.failure(f"{r.status_code} {r.text[:200]}")
                    return
                run_id = r.json()["run_id"]
                break
        exc = None
        run = self.poll(run_id, {"review", "done", "error"})
        if run and run["status"] == "review":
            while True:  # xác nhận cũng có thể bị 429 khi người khác đang chạy
                with self.client.post(f"/api/runs/{run_id}/confirm", json={}, catch_response=True,
                                      name="/api/runs/[id]/confirm") as r:
                    if r.status_code == 429:
                        r.success()
                        n_busy += 1
                        time.sleep(10)
                        continue
                    break
            run = self.poll(run_id, {"done", "error"})
        if not run or run["status"] != "done":
            exc = RuntimeError((run or {}).get("error") or "timeout")
        events.request.fire(request_type="AGENT", name="FULL RUN (queued)" if n_busy else "FULL RUN",  # tên ASCII: CSV của Locust ghi bằng cp1252
                            response_time=(time.perf_counter() - t0) * 1000, response_length=0, exception=exc,
                            context={})
        if exc is None:
            if run["result"]["jobs"]:
                self.client.post(f"/api/runs/{run_id}/jobs/0/explain", name="/api/runs/[id]/jobs/[i]/explain")
            self.client.post(f"/api/runs/{run_id}/career-advice", name="/api/runs/[id]/career-advice")
