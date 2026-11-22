"""
eval_live.py
-------------
Một lượt đánh giá THẬT qua API của server đang chạy (cần Postgres, Qdrant, retrieval, Ollama, như bản Docker):
  1. tạo phiên tuyển dụng, nộp một lô CV mẫu (CV demo thật, CV đa dạng, ảnh scan, CV giả mâu thuẫn / injection),
  2. đo thời gian từng CV, job xếp đầu, mức kiểm tra CV, cờ mâu thuẫn so với nhãn mong đợi,
  3. gọi /api/validate-cv cho bộ file sai và chatbot hỏi một câu.
Không đo chất lượng xếp hạng (cần nhãn người, xem eval_ablation); đây là kiểm tra tích hợp + tốc độ trên stack thật.

CHẠY (từ gốc repo):  python src/agent/Eval/eval_live.py [--base http://localhost:8010]
ĐẦU RA: src/agent/Eval/results/live_eval/{live_eval.md, live_eval.json}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
EV = ROOT / "src" / "parsers" / "Eval"
OUT = Path(__file__).parent / "results" / "live_eval"
MIME = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}


def pick() -> list:
    """[(file, nhãn mong đợi)] nhãn: rule mâu thuẫn / loại phát hiện / None (CV sạch)."""
    demo = ROOT / "demo_cvs"
    fake = EV / "fake_cv"
    out = [(demo / "01_HR-Assistant-Manager_16877897.pdf", None), (demo / "03_Staff-Accountant_21853199.pdf", None),
           (demo / "11_CV-tieng-Viet_demo.docx", None),
           (EV / "diverse_cv" / "02_vi_docx_sidebar.docx", None), (EV / "diverse_cv" / "03_en_pdf_sidebar.pdf", None),
           (EV / "complex_cv" / "02_vi_image_png.png", None), (EV / "complex_cv" / "04_vi_image_scan_jpg.jpg", None),
           (fake / "01_en_future_date.docx", "future_date"), (fake / "02_en_overlap.docx", "overlap"),
           (fake / "03_en_years_mismatch.docx", "years_mismatch"), (fake / "04_vi_prompt_injection.docx", "prompt_injection")]
    return [(f, e) for f, e in out if f.exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8010")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    B = a.base
    OUT.mkdir(parents=True, exist_ok=True)
    health = requests.get(f"{B}/api/health", timeout=10).json()
    sid = requests.post(f"{B}/api/sessions", json={"name": "Đánh giá thật", "jd_title": "Eval tích hợp"}, timeout=10).json()["session_id"]
    files = pick()
    t0 = time.time()
    r = requests.post(f"{B}/api/batches", data={"session_id": sid, "market": "vn", "top_k": 5},
                      files=[("files", (f.name, f.read_bytes(), MIME[f.suffix])) for f, _ in files], timeout=60)
    r.raise_for_status()
    bid = r.json()["batch_id"]
    print("batch", bid, len(files), "CV", flush=True)
    while True:
        b = requests.get(f"{B}/api/batches/{bid}", timeout=30).json()
        print(f"  {b['finished']}/{b['total']} sau {time.time() - t0:.0f}s", flush=True)
        if b["finished"] >= b["total"] or time.time() - t0 > 3000:
            break
        time.sleep(20)
    rows = []
    for (f, exp), br in zip(files, b["runs"]):
        run = requests.get(f"{B}/api/runs/{br['id']}", timeout=30).json()
        res = run.get("result") or {}
        integ = res.get("integrity") or {}
        rules = sorted({x.get("rule") for x in integ.get("inconsistencies") or []})
        types = sorted({t for t in integ.get("findings") or [] if t != "inconsistency"})
        got = (exp in rules or exp in types) if exp else not (rules or types)
        rows.append({"file": f.name, "status": run["status"], "error": run.get("error"), "seconds": run.get("seconds"),
                     "top_job": ((res.get("jobs") or [{}])[0].get("name")), "n_jobs": len(res.get("jobs") or []),
                     "level": integ.get("level"), "rules": rules, "guard": types, "expected": exp, "flag_ok": got,
                     "run_id": br["id"], "name": (res.get("cv") or {}).get("name")})
    sess = requests.get(f"{B}/api/sessions/{sid}", timeout=10).json()

    chat = None
    ok_run = next((x for x in rows if x["status"] == "done"), None)
    if ok_run:
        t = time.time()
        c = requests.post(f"{B}/api/runs/{ok_run['run_id']}/chat", json={"question": "Việc nào hợp nhất và còn thiếu gì?"}, timeout=300)
        chat = {"run": ok_run["file"], "http": c.status_code, "seconds": round(time.time() - t, 1), **(c.json() if c.ok else {})}

    neg = []
    for f in sorted((EV / "negative_cv").iterdir()):
        if f.suffix in MIME:
            t = time.time()
            v = requests.post(f"{B}/api/validate-cv", files={"file": (f.name, f.read_bytes(), MIME[f.suffix])}, timeout=120)
            neg.append({"file": f.name, "http": v.status_code, "code": (v.json() or {}).get("code") if v.ok else v.json().get("detail"),
                        "seconds": round(time.time() - t, 1)})

    data = {"health": health, "session": sid, "batch_seconds": round(time.time() - t0), "runs": rows, "session_runs": len(sess["runs"]),
            "chat": chat, "validate": neg}
    (OUT / "live_eval.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    secs = [r["seconds"] for r in rows if r["seconds"]]
    md = ["# Đánh giá thật qua API (stack Docker + server bản mới)", "",
          f"{len(rows)} CV trong một lô, phiên {sid} ({data['session_runs']} lượt ghi trong phiên). Tổng {data['batch_seconds']}s.", "",
          "| File | Trạng thái | Giây | Việc đứng đầu | Mức CV | Cờ mâu thuẫn | Cờ thao túng | Mong đợi | Đúng |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['file']} | {r['status']}{' ' + str(r['error'])[:60] if r['error'] else ''} | {r['seconds']} | {r['top_job']} | {r['level']} | "
                  f"{', '.join(r['rules']) or '-'} | {', '.join(r['guard']) or '-'} | {r['expected'] or 'sạch'} | {'✓' if r['flag_ok'] else '✗'} |")
    if secs:
        md += ["", f"Thời gian mỗi CV: trung vị {sorted(secs)[len(secs) // 2]}s, lớn nhất {max(secs)}s."]
    md += ["", f"Chatbot: {json.dumps(chat, ensure_ascii=False)[:600]}", "", "## /api/validate-cv trên bộ file sai", "",
           "| File | HTTP | Mã | Giây |", "|---|---|---|---|"] + [f"| {n['file']} | {n['http']} | {n['code']} | {n['seconds']} |" for n in neg]
    (OUT / "live_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
