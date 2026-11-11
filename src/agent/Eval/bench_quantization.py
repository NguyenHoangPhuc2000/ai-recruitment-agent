"""
bench_quantization.py
----------------------
Task 3 mục 1.4-1.5: bảng TRƯỚC / SAU lượng tử hoá cho LLM lõi cv2job-core (Qwen2.5-3B + QLoRA 4 nhiệm vụ, cùng một bản
merge; notebook finetune/colab_multitask_qlora.ipynb bước 8 xuất F16 rồi llama-quantize):
  FP16   (chưa nén)   -> cv2job-core-f16  (KHÔNG đo: quá sức máy demo, xem FP16_NOTE)
  Q8_0   (8-bit)      -> cv2job-core-q8
  Q4_K_M (4-bit, bản agent đang dùng) -> cv2job-core
Đo trên máy demo qua Ollama, bằng đúng lời gọi của agent cho nhiệm vụ "trích kỹ năng yêu cầu của tin tuyển dụng"
(explain._JOB_SKILLS_PROMPT_V2, JSON mode, temperature 0, num_ctx 4096) trên 40 JD có nhãn gold (eval_job_skills):
  - tốc độ sinh (token/s, ms/token) và tốc độ đọc prompt: từ eval_count / eval_duration Ollama trả, không tính lượt nạp
  - thời gian trọn một lời gọi (s): trung bình, p50, p95
  - bộ nhớ: dung lượng file, tổng bộ nhớ model khi nạp và phần nằm trên GPU (/api/ps), VRAM tăng thêm (nvidia-smi)
  - độ chính xác: Skill P / R / F1 micro so với gold (exact và soft cosine bge-m3 >= 0,72 như eval_job_skills)

CHẠY (từ src/, cần Ollama đã có 2 model, RETRIEVAL_URL cho bge-m3):
  python -m agent.Eval.bench_quantization [--n 40]
ĐẦU RA: results/quantization/{rows_<model>.jsonl (chạy dở chạy lại làm tiếp), quantization.json, quantization.md}
Giới hạn: một nhiệm vụ (trích kỹ năng job), 40 JD, một máy; nhãn gold do LLM (Claude) gán.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import requests

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.Eval.eval_job_skills import JDS, match_count, prf
from agent.explain import MATCH_THRESHOLD, MAX_JOB_CHARS, SkillMatcher, _JOB_SKILLS_PROMPT_V2, normalize_skills
from llm_client import ollama_url
from parsers.jd_parser import _extract_json

OUT = Path(__file__).resolve().parent / "results" / "quantization"
GOLD = Path(__file__).resolve().parent / "results" / "job_skills" / "gold_skills.jsonl"
# FP16 không đo: quá sức máy demo (xem FP16_NOTE), nên mốc "trước" là Q8_0
MODELS = [("Q8_0 (8-bit)", "cv2job-core-q8"), ("Q4_K_M (4-bit, đang dùng)", "cv2job-core")]
FP16_NOTE = ("**FP16 (chưa nén, file 6,18 GB) không đo được trên máy này.** Ollama báo cần 7,5 GB khi nạp, trong khi Docker có 4,3 GB RAM "
             "và GPU 4 GB: chỉ 14/37 lớp lên GPU, 3,8 GB còn lại nằm trên CPU. Thử 2026-11-11: nạp model mất 176 s, lời gọi thử đầu tiên "
             "(vài token) chưa trả sau hơn 1 phút thì dừng. Vì vậy bảng lấy Q8_0 làm mốc \"trước\".")
BASE = ollama_url().rsplit("/api/", 1)[0]


def gpu_used() -> int:
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


def call(model: str, prompt: str, **extra) -> dict:
    r = requests.post(f"{BASE}/api/generate", timeout=1800, json={
        "model": model, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0, "num_ctx": 4096}, **extra})
    r.raise_for_status()
    return r.json()


def unload_all() -> None:
    for m in requests.get(f"{BASE}/api/ps", timeout=30).json().get("models") or []:
        requests.post(f"{BASE}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=120)
    time.sleep(3)


def skills_of(response: str) -> list:
    """Như explain.extract_job_skills: bỏ trùng, tối đa 12 mục, rồi normalize_skills."""
    out, seen = [], set()
    for s in _extract_json(response).get("required_skills") or []:
        s = str(s).strip(" .;:-")
        if s and len(s) <= 60 and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return normalize_skills(out[:12])


def run_model(label: str, model: str, jobs: dict) -> dict:
    unload_all()
    before = gpu_used()
    load = call(model, "Reply with {}.")  # nạp model; lượt này không tính vào tốc độ
    ps = next((m for m in requests.get(f"{BASE}/api/ps", timeout=30).json()["models"] if m["name"].split(":")[0] == model), {})
    tags = next((m for m in requests.get(f"{BASE}/api/tags", timeout=30).json()["models"] if m["name"].split(":")[0] == model), {})
    mem = {"file_gb": round(tags.get("size", 0) / 1e9, 2), "loaded_gb": round(ps.get("size", 0) / 1e9, 2),
           "on_gpu_gb": round(ps.get("size_vram", 0) / 1e9, 2), "gpu_share": round(ps.get("size_vram", 0) / max(1, ps.get("size", 1)), 2),
           "vram_delta_mb": gpu_used() - before, "load_s": round(load.get("load_duration", 0) / 1e9, 1)}
    path = OUT / f"rows_{model}.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {r["job_id"] for r in rows}
    with path.open("a", encoding="utf-8") as f:
        for i, (jid, j) in enumerate(jobs.items(), 1):
            if jid in done:
                continue
            t = time.perf_counter()
            b = call(model, _JOB_SKILLS_PROMPT_V2.format(title=j.get("title", ""), description=(j.get("description") or "")[:MAX_JOB_CHARS]))
            row = {"job_id": jid, "wall_s": round(time.perf_counter() - t, 2), "skills": skills_of(b.get("response", "")),
                   **{k: b.get(k, 0) for k in ("eval_count", "eval_duration", "prompt_eval_count", "prompt_eval_duration")}}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  [{label}] {i}/{len(jobs)} {row['wall_s']} s, {row['eval_count']} token", flush=True)
    rows = [r for r in rows if r["job_id"] in jobs]
    out_tok, out_s = sum(r["eval_count"] for r in rows), sum(r["eval_duration"] for r in rows) / 1e9
    in_tok, in_s = sum(r["prompt_eval_count"] for r in rows), sum(r["prompt_eval_duration"] for r in rows) / 1e9
    wall = [r["wall_s"] for r in rows]
    return {"label": label, "model": model, **mem, "n": len(rows), "out_tok_s": round(out_tok / out_s, 1), "ms_per_token": round(1000 * out_s / out_tok, 1),
            "prompt_tok_s": round(in_tok / in_s, 1) if in_s else None, "call_mean_s": round(float(np.mean(wall)), 1),
            "call_p50_s": round(float(np.percentile(wall, 50)), 1), "call_p95_s": round(float(np.percentile(wall, 95)), 1),
            "pred": {r["job_id"]: r["skills"] for r in rows}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gold = {d["job_id"]: d["gold"] for d in map(json.loads, GOLD.open(encoding="utf-8"))}
    jobs = {d["job_id"]: d for d in map(json.loads, JDS.open(encoding="utf-8")) if d["job_id"] in gold}
    jobs = {k: jobs[k] for k in list(gold)[:a.n]}
    res = [run_model(label, model, jobs) for label, model in MODELS]
    unload_all()
    enc = SkillMatcher().encode  # bge-m3 đã chuẩn hoá (qua RETRIEVAL_URL nếu có)
    for r in res:
        rows = [match_count(r["pred"][jid], gold[jid], enc, MATCH_THRESHOLD) for jid in jobs]
        r["exact"], r["soft"] = prf(rows, "exact"), prf(rows, "soft")
        r.pop("pred")
    (OUT / "quantization.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    ref = res[0]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    L = ["# LLM lõi trước / sau lượng tử hoá (cv2job-core: Qwen2.5-3B + QLoRA 4 nhiệm vụ)", "",
         f"Máy đo: {gpu}, Ollama trong Docker. Nhiệm vụ: trích kỹ năng yêu cầu của tin tuyển dụng, {len(jobs)} JD có nhãn gold, "
         "đúng prompt và tham số agent dùng (JSON mode, temperature 0, num_ctx 4096). Mỗi bản chạy một lượt, không tính lượt nạp model.", "", FP16_NOTE, "",
         "| Bản | File (GB) | Bộ nhớ khi nạp (GB) | Phần trên GPU | Sinh (token/s) | ms/token | Đọc prompt (token/s) | Một lời gọi: TB / p50 / p95 (s) | F1 exact | F1 soft |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['label']} | {r['file_gb']} | {r['loaded_gb']} | {r['on_gpu_gb']} GB ({r['gpu_share']:.0%}) | {r['out_tok_s']} | {r['ms_per_token']} | "
                 f"{r['prompt_tok_s']} | {r['call_mean_s']} / {r['call_p50_s']} / {r['call_p95_s']} | {r['exact']['f1']:.3f} | {r['soft']['f1']:.3f} |")
    L += ["", f"So với {ref['label']}:", ""]
    for r in res[1:]:
        L.append(f"- **{r['label']}**: file nhỏ hơn {1 - r['file_gb'] / ref['file_gb']:.0%} ({ref['file_gb']} → {r['file_gb']} GB); "
                 f"ms/token {ref['ms_per_token']} → {r['ms_per_token']} ({ref['ms_per_token'] / r['ms_per_token']:.1f} lần nhanh hơn); "
                 f"một lời gọi {ref['call_mean_s']} → {r['call_mean_s']} s; F1 soft {ref['soft']['f1']:.3f} → {r['soft']['f1']:.3f} "
                 f"({r['soft']['f1'] - ref['soft']['f1']:+.3f}).")
    L += ["", "Cách đọc:", "",
          "- Chênh tốc độ chủ yếu do bản lớn KHÔNG VỪA GPU 4 GB (xem cột \"Phần trên GPU\"): phần còn lại chạy trên CPU. "
          "Trên GPU đủ VRAM cho cả hai bản, chênh lệch sẽ nhỏ hơn nhiều; số này là của máy demo, không phải của phép lượng tử hoá nói chung.",
          "- Chênh F1 nằm trong nhiễu: khoảng tin cậy 95% của F1 soft trên 40 JD này rộng cỡ ±0,05 (results/job_skills/job_skills.md), "
          "nên chỉ kết luận được là không thấy mất độ chính xác đo được, không kết luận được bản nào tốt hơn.",
          "- Giới hạn: một nhiệm vụ (trích kỹ năng tin tuyển dụng), 40 JD, mỗi bản một lượt, nhãn gold do LLM gán."]
    (OUT / "quantization.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
