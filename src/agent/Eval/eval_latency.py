"""
eval_latency.py
----------------
Metric hệ thống: thời gian từng bước của Agent CV -> Job chạy TRỌN LUỒNG trên N CV tổng hợp (cv_synth, nửa PDF có
chữ, nửa ảnh phải OCR), giống lượt web nhưng bỏ bước người dùng kiểm tra hồ sơ (human_review=False).
  - từng node LangGraph (stream "updates"), tổng lượt
  - 2 bước LLM viết theo yêu cầu trên web: giải thích job #1 (khi mở "Xem bằng chứng") và tư vấn nghề
Trước khi đo chạy 1 lượt nạp model (torch, bge-m3, RapidOCR, Ollama), ghi riêng cold_start.json.
Báo p50 / p95 / mean / max mỗi bước (p95 trên 20 lượt = lượt chậm thứ 2, chỉ là ước lượng thô).
Tài nguyên mỗi lượt (lấy mẫu 1 s/lần): RAM tiến trình eval (đỉnh), RAM máy còn trống (thấp nhất), GPU cả máy qua
nvidia-smi (đỉnh bộ nhớ, % dùng trung bình — gồm cả Ollama vì Ollama là tiến trình riêng).

CHẠY (từ src/, cần Postgres cv_matching + Ollama với CV2JOB_LLM):
  python -m agent.Eval.eval_latency                 # 20 CV, chạy tiếp từ runs.jsonl nếu bị ngắt
  python -m agent.Eval.eval_latency --n 5 --market vn
  python -m agent.Eval.eval_latency --report        # chỉ tổng hợp lại runs.jsonl
ĐẦU RA: agent/Eval/results/latency/{runs.jsonl, latency.json, latency.md}
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):  # console Windows cp1252 -> print tiếng Việt trong node làm hỏng lượt chạy
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
CV_DIR = _SRC / "parsers" / "Eval" / "cv_synth"
OUT = _HERE / "results" / "latency"
ON_DEMAND = ("explain_job1", "career_advice_llm")


def pick_cvs(n: int, offset: int = 0):
    """n/2 PDF + n/2 ảnh, không trùng số CV (cv_<offset>.. PDF, ảnh lấy từ sau đó) -> lặp lại được.
    offset khác -> CV khác, job gợi ý phần lớn chưa có kỹ năng trong cache (đo lại sau khi đổi code)."""
    pdfs = sorted((CV_DIR / "pdf").glob("cv_*.pdf"))
    imgs = sorted((CV_DIR / "images").glob("cv_*.png"))
    k = n // 2
    return pdfs[offset:offset + n - k] + imgs[offset + n - k:offset + n]


def pct(xs, q):
    """Nội suy tuyến tính (numpy 'linear'); 20 mẫu -> p95 nằm giữa lượt chậm thứ 1 và thứ 2."""
    xs = sorted(xs)
    if not xs:
        return None
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo), 2)


class Resources:
    """Lấy mẫu RAM / GPU trong lúc chạy 1 lượt (thread nền). Không có nvidia-smi -> bỏ các cột GPU."""

    def __init__(self, every: float = 1.0):
        import psutil

        self.proc, self.vm, self.every = psutil.Process(), psutil.virtual_memory, every
        self.rss, self.avail, self.gpu_mb, self.gpu_util = [], [], [], []
        self._stop = threading.Event()

    def _gpu(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.splitlines()
            mem, util = (float(x) for x in out[0].split(","))  # GPU đầu tiên
            self.gpu_mb.append(mem)
            self.gpu_util.append(util)
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass

    def _loop(self):
        while True:
            self.rss.append(self.proc.memory_info().rss / 2**20)
            self.avail.append(self.vm().available / 2**20)
            self._gpu()
            if self._stop.wait(self.every):
                return

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def summary(self) -> dict:
        out = {"rss_peak_mb": round(max(self.rss)), "ram_avail_min_mb": round(min(self.avail))}
        if self.gpu_mb:
            out.update(gpu_mem_peak_mb=round(max(self.gpu_mb)), gpu_util_mean=round(statistics.mean(self.gpu_util), 1))
        return out


RES_KEYS = ("rss_peak_mb", "ram_avail_min_mb", "gpu_mem_peak_mb", "gpu_util_mean")


def run_one(app, cv_file: Path, filters: dict) -> dict:
    from agent.hr_reasoning import generate

    state = {"mode": "cv_to_job", "cv_file": str(cv_file), "top_k": 5, "persist": True, "human_review": False,
             "filters": filters}
    final, steps = dict(state), {}
    with Resources() as res:
        t_all = t = time.perf_counter()
        for upd in app.stream(state, stream_mode="updates"):
            for node, out in upd.items():
                steps[node] = round(steps.get(node, 0.0) + time.perf_counter() - t, 2)  # node chạy lại (reparse) cộng dồn
                final.update(out or {})
            t = time.perf_counter()
        total = round(time.perf_counter() - t_all, 2)

    # bước LLM theo yêu cầu (web: runs.explain_job_text / runs.career_text)
    cv = final.get("parsed_cv") or {}
    jobs = final.get("final_ranking_report") or []
    vocab = list(cv.get("skills") or []) + [s for j in jobs for s in (j.get("job_skills") or [])]
    on_demand = {}
    if jobs and jobs[0].get("hr_facts"):
        t = time.perf_counter()
        r = generate("explain", jobs[0]["hr_facts"], vocab)
        on_demand["explain_job1"] = {"seconds": round(time.perf_counter() - t, 2), "source": r.get("source")}
    facts = (final.get("career_advice") or {}).get("facts")
    if facts:
        t = time.perf_counter()
        r = generate("career", facts, vocab)
        on_demand["career_advice_llm"] = {"seconds": round(time.perf_counter() - t, 2), "source": r.get("source")}
    return {"cv": f"{cv_file.parent.name}/{cv_file.name}", "llm": os.getenv("CV2JOB_LLM"), "steps": steps, "total": total, "on_demand": on_demand,
            "n_jobs": len(jobs), "resources": res.summary(), "decisions": [d.get("action") for d in final.get("agent_decisions") or []],
            "logs": [l for l in final.get("execution_logs") or [] if l.startswith(("Reranked", "Career advice"))],
            "filters": filters}


def report(rows: list) -> dict:
    warm = rows
    nodes = []
    for r in warm:
        nodes += [n for n in r["steps"] if n not in nodes]

    def stat(xs):
        return {"n": len(xs), "p50": pct(xs, .5), "p95": pct(xs, .95), "mean": round(statistics.mean(xs), 2),
                "max": round(max(xs), 2)} if xs else {"n": 0}

    steps = {n: stat([r["steps"][n] for r in warm if n in r["steps"]]) for n in nodes}
    od = {k: stat([r["on_demand"][k]["seconds"] for r in warm if k in r.get("on_demand", {})]) for k in ON_DEMAND}
    by_kind = {k: stat([r["total"] for r in warm if r["cv"].startswith(k)]) for k in ("pdf", "images")}
    cold_path = OUT / "cold_start.json"
    cold = json.loads(cold_path.read_text(encoding="utf-8"))["seconds"] if cold_path.exists() else None
    return {"llm": sorted({r.get("llm") or "?" for r in warm}), "n_warm": len(warm), "total": stat([r["total"] for r in warm]), "total_by_input": by_kind,
            "steps": steps, "on_demand": od,
            "cold_start_total": cold,
            "resources": {k: stat([r["resources"][k] for r in warm if k in r.get("resources", {})]) for k in RES_KEYS},
            "decisions": dict(Counter(a for r in warm for a in r["decisions"]))}


def write_md(s: dict, path: Path) -> None:
    def row(name, st):
        if not st.get("n"):
            return f"| {name} | 0 | | | | |"
        return f"| {name} | {st['n']} | {st['p50']:.1f} | {st['p95']:.1f} | {st['mean']:.1f} | {st['max']:.1f} |"

    warm = (f"sau khi đã nạp model; lượt nạp model: {s['cold_start_total']} s (không tính)" if s["cold_start_total"] is not None
            else "KHÔNG warm-up: lượt đầu gồm cả nạp model")
    lines = ["# Thời gian từng bước — Agent CV -> Job (trọn luồng)", "",
             f"{s['n_warm']} lượt {warm} ({s['total_by_input']['pdf'].get('n', 0)} PDF, "
             f"{s['total_by_input']['images'].get('n', 0)} ảnh OCR). LLM lõi: {', '.join(s['llm'])}. Đơn vị: giây.", "",
             "| Bước | n | p50 | p95 | mean | max |", "|---|---|---|---|---|---|"]
    lines += [row(n, st) for n, st in s["steps"].items()]
    lines += [row("**Tổng lượt**", s["total"]), row("  CV PDF", s["total_by_input"]["pdf"]),
              row("  CV ảnh (OCR)", s["total_by_input"]["images"]), "",
              "LLM viết theo yêu cầu trên web (không nằm trong lượt chạy):", "",
              "| Bước | n | p50 | p95 | mean | max |", "|---|---|---|---|---|---|"]
    lines += [row(k, s["on_demand"][k]) for k in ON_DEMAND]
    res = {k: v for k, v in s.get("resources", {}).items() if v.get("n")}
    if res:  # lượt cũ (trước khi đo tài nguyên) không có cột này
        lines += ["", "Tài nguyên mỗi lượt (MB; GPU = cả máy qua nvidia-smi, gồm Ollama; % dùng GPU trung bình):", "",
                  "| Chỉ số | n | p50 | p95 | mean | max |", "|---|---|---|---|---|---|"]
        lines += [row(k, st) for k, st in res.items()]
    acts = ", ".join(f"{k} {v}" for k, v in s["decisions"].items()) or "không có"
    lines += ["", f"Quyết định của agent trong {s['n_warm']} lượt: {acts}.",
              "", "Đo trên laptop 8 GB RAM, GPU 4 GB (Ollama + bge-m3 CPU + Postgres Docker cùng máy). "
              "RAM trống chỉ ~0,4 GB trong lúc đo -> Postgres bị đẩy ra đĩa, retrieve_jobs dao động 0,2–30 s. "
              "rank_jobs / career_advice gồm trích kỹ năng job chưa có trong cache (LLM lõi), nên giảm khi cache đầy."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", default="latency", help="thư mục con trong results/ (đo lại sau khi đổi code)")
    ap.add_argument("--market", choices=("", "vn", "intl"), default="")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--pdf-only", action="store_true", help="chỉ CV PDF có chữ (không OCR): n CV từ cv_<offset>")
    ap.add_argument("--no-warmup", action="store_true", help="bỏ lượt nạp model: CV đầu tính cả thời gian nạp")
    args = ap.parse_args()
    global OUT
    OUT = _HERE / "results" / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    runs_path = OUT / "runs.jsonl"
    filters = {"market": args.market} if args.market else {}

    if not args.report:
        done = set()
        if runs_path.exists():
            done = {json.loads(l)["cv"] for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        from agent.workflow import build_job_recommendation_agent

        app = build_job_recommendation_agent()
        cvs = (sorted((CV_DIR / "pdf").glob("cv_*.pdf"))[args.offset:args.offset + args.n] if args.pdf_only
               else pick_cvs(args.n, args.offset))
        # lượt nạp model (torch, bge-m3, OCR, Ollama) chạy riêng, không vào p50/p95; dùng CV NGOÀI bộ đo
        # (offset 0: CV đầu bộ đo -> lượt đo đầu có sẵn cache kỹ năng job, nhanh bất thường)
        if not args.no_warmup:
            warm_cv = sorted((CV_DIR / "pdf").glob("cv_*.pdf"))[args.offset - 1] if args.offset else cvs[0]
            print("[latency] nạp model bằng", warm_cv.name, flush=True)
            t = time.perf_counter()
            run_one(app, warm_cv, filters)
            (OUT / "cold_start.json").write_text(json.dumps({"cv": warm_cv.name, "seconds": round(time.perf_counter() - t, 1)}),
                                                 encoding="utf-8")
        for cv in cvs:
            key = f"{cv.parent.name}/{cv.name}"
            if key in done:
                continue
            rec = run_one(app, cv, filters)
            with runs_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[latency] {key}: {rec['total']:.1f}s  " + "  ".join(f"{k}={v:.1f}" for k, v in rec["steps"].items())
                  + "  | " + "  ".join(f"{k}={v['seconds']:.1f}" for k, v in rec["on_demand"].items()), flush=True)

    rows = [json.loads(l) for l in runs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    s = report(rows)
    (OUT / "latency.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(s, OUT / "latency.md")
    from eval_tracking import log_eval

    log_eval("eval_latency", s, vars(args), [OUT / "latency.md", OUT / "latency.json", runs_path])
    print((OUT / "latency.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
