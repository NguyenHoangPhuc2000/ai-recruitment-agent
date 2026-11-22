"""
bench_quantization.py
----------------------
Task 3 mục 1.4-1.5: bảng TRƯỚC / SAU lượng tử hoá cho LLM lõi cv2job-core (Qwen2.5-3B + QLoRA 4 nhiệm vụ, cùng một bản
merge; notebook finetune/colab_multitask_qlora.ipynb bước 8 xuất F16 rồi llama-quantize):
  FP16   (chưa nén)   -> cv2job-core-f16  (KHÔNG đo: quá sức máy demo, xem FP16_NOTE)
  Q8_0   (8-bit)      -> cv2job-core-q8
  Q4_K_M (4-bit, bản agent đang dùng) -> cv2job-core
Đo trên máy demo qua Ollama, bằng đúng lời gọi của agent cho HAI nhiệm vụ agent thật sự gọi LLM khi chạy:
  jd : trích kỹ năng yêu cầu của tin tuyển dụng (explain._JOB_SKILLS_PROMPT_V2) trên 40 JD có nhãn gold (eval_job_skills)
  cv : đọc CV thành hồ sơ (cv_parser._PROMPT + hậu xử lý của extract_fields) trên 12 CV tổng hợp có nhãn
       (diverse_cv, DOCX 1 cột, 12 nghề, 6 EN + 6 VI), chấm như bench_cv_groups
(Giải thích từng job luôn là câu mẫu từ code; tư vấn nghề chỉ gọi LLM khi đặt CV2JOB_HR_LLM, mặc định tắt -> không đo.)
Mỗi bản chạy --passes lượt (mặc định 3) trên cả hai bộ:
  - tốc độ sinh (token/s, ms/token; kèm min-max giữa các lượt) và tốc độ đọc prompt: eval_count / eval_duration của Ollama
  - thời gian trọn một lời gọi (s): trung bình, p50, p95 trên mọi lượt
  - bộ nhớ: dung lượng file, tổng bộ nhớ model khi nạp và phần nằm trên GPU (/api/ps), ĐỈNH VRAM khi sinh
    (nvidia-smi lấy mẫu mỗi 0,5 s suốt lúc chạy, trừ mức trước khi nạp)
  - độ chính xác (lượt 1; temperature 0): jd = Skill F1 exact / soft (cosine bge-m3 >= 0,72); cv = tên, chức danh, số năm, recall kỹ năng

CHẠY (từ src/, cần Ollama đã có 2 model, RETRIEVAL_URL cho bge-m3):
  python -m agent.Eval.bench_quantization [--n 40] [--passes 3]
ĐẦU RA: results/quantization/{rows_<model>.jsonl (chạy dở chạy lại làm tiếp), quantization.json, quantization.md}
Giới hạn: một máy; nhãn gold JD do LLM (Claude) gán; CV là CV tổng hợp dựng bằng mẫu; không đo ô chat (không có nhãn).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import requests

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.Eval.eval_job_skills import JDS, match_count, prf
from agent.explain import MATCH_THRESHOLD, MAX_JOB_CHARS, SkillMatcher, _JOB_SKILLS_PROMPT_V2, normalize_skills
from llm_client import ollama_url
from parsers import cv_parser as cvp
from parsers.Eval.bench_cv_groups import HERE as CV_DIR, _norm
from parsers.experience import years_of_experience
from parsers.jd_parser import _extract_json

OUT = Path(__file__).resolve().parent / "results" / "quantization"
GOLD = Path(__file__).resolve().parent / "results" / "job_skills" / "gold_skills.jsonl"
# FP16 không đo: quá sức máy demo (xem FP16_NOTE), nên mốc "trước" là Q8_0
MODELS = [("Q8_0 (8-bit)", "cv2job-core-q8"), ("Q4_K_M (4-bit, đang dùng)", "cv2job-core")]
FP16_NOTE = ("**FP16 (chưa nén, file 6,18 GB) không đo được trên máy này.** Ollama báo cần 7,5 GB khi nạp, trong khi Docker có 4,3 GB RAM "
             "và GPU 4 GB: chỉ 14/37 lớp lên GPU, 3,8 GB còn lại nằm trên CPU. Thử 2026-11-11: nạp model mất 176 s, lời gọi thử đầu tiên "
             "(vài token) chưa trả sau hơn 1 phút thì dừng. Vì vậy bảng lấy Q8_0 làm mốc \"trước\".")
BASE = ollama_url().rsplit("/api/", 1)[0]
TASKS = {"jd": "Trích kỹ năng tin tuyển dụng", "cv": "Đọc CV thành hồ sơ"}
OPTS = {"jd": {"temperature": 0, "num_ctx": 4096}, "cv": {"temperature": 0}}  # đúng options agent gửi cho từng nhiệm vụ


def gpu_used() -> int:
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()[0])


def call(model: str, prompt: str, options: dict) -> dict:
    r = requests.post(f"{BASE}/api/generate", timeout=1800, json={
        "model": model, "prompt": prompt, "stream": False, "format": "json", "options": options})
    r.raise_for_status()
    return r.json()


def unload_all() -> None:
    for m in requests.get(f"{BASE}/api/ps", timeout=30).json().get("models") or []:
        requests.post(f"{BASE}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=120)
    last = -1  # chờ VRAM nhả hẳn (Ollama gỡ model chậm hơn lời gọi trả về), không thì mức "trước khi nạp" bị tính cả model cũ
    for _ in range(30):
        time.sleep(2)
        if not requests.get(f"{BASE}/api/ps", timeout=30).json().get("models") and (now := gpu_used()) == last:
            break
        last = gpu_used()


def skills_of(response: str) -> list:
    """Như explain.extract_job_skills: bỏ trùng, tối đa 12 mục, rồi normalize_skills."""
    out, seen = [], set()
    for s in _extract_json(response).get("required_skills") or []:
        s = str(s).strip(" .;:-")
        if s and len(s) <= 60 and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return normalize_skills(out[:12])


def cv_fields(response: str, text: str) -> dict:
    """Như cv_parser.extract_fields sau lời gọi LLM: chuẩn hoá, bỏ mục không có căn cứ, số năm tính lại bằng code."""
    f = cvp._normalize_llm(_extract_json(response))
    cvp.ground_fields(f, text)
    f["years_experience"] = years_of_experience(text, f.get("years_experience"))[0]
    return f


def cv_score(f: dict, it: dict) -> dict:
    """Như bench_cv_groups.run_one."""
    got, want, y = [_norm(s) for s in f.get("skills") or []], [_norm(s) for s in it["skills"]], f.get("years_experience")
    return {"name": _norm(f.get("name")) == _norm(it["name"]),
            "title": bool(f.get("title")) and (_norm(it["title"]) in _norm(f["title"]) or _norm(f["title"]) in _norm(it["title"])),
            "years": y is not None and abs(float(y) - it["years"]) <= 1,
            "skill_recall": sum(any(w in g or g in w for g in got) for w in want) / len(want)}


def load_cvs() -> dict:
    out = {}
    for it in map(json.loads, (CV_DIR / "diverse_cv" / "labels.jsonl").read_text(encoding="utf-8").splitlines()):
        if it["layout"] == "docx_single":
            text = cvp.get_cv_text(CV_DIR / "diverse_cv" / it["file"])["text"]
            out[it["file"]] = {**it, "text": text, "prompt": cvp._PROMPT.format(
                notice=cvp.UNTRUSTED_NOTICE, cv=cvp.wrap_untrusted(text[:cvp.MAX_CV_CHARS_FOR_LLM]))}
    return out


def run_model(label: str, model: str, prompts: dict, passes: int) -> dict:
    """prompts = {task: {id: prompt}}. Trả số đo bộ nhớ + tốc độ từng nhiệm vụ + câu trả lời lượt 1."""
    unload_all()
    before = peak = gpu_used()
    stop = threading.Event()

    def watch():
        nonlocal peak
        while not stop.wait(0.5):
            peak = max(peak, gpu_used())

    threading.Thread(target=watch, daemon=True).start()
    load = call(model, "Reply with {}.", OPTS["jd"])  # nạp model; lượt này không tính vào tốc độ
    ps = next((m for m in requests.get(f"{BASE}/api/ps", timeout=30).json()["models"] if m["name"].split(":")[0] == model), {})
    tags = next((m for m in requests.get(f"{BASE}/api/tags", timeout=30).json()["models"] if m["name"].split(":")[0] == model), {})
    path = OUT / f"rows_{model}.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {(r["task"], r["id"], r["pass"]) for r in rows}
    with path.open("a", encoding="utf-8") as f:
        for p in range(passes):
            for task, items in prompts.items():
                for i, (key, prompt) in enumerate(items.items(), 1):
                    if (task, key, p) in done:
                        continue
                    t = time.perf_counter()
                    b = call(model, prompt, OPTS[task])
                    row = {"task": task, "id": key, "pass": p, "wall_s": round(time.perf_counter() - t, 2), "response": b.get("response", ""),
                           **{k: b.get(k, 0) for k in ("eval_count", "eval_duration", "prompt_eval_count", "prompt_eval_duration")}}
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    print(f"  [{label}] lượt {p + 1}/{passes} {task} {i}/{len(items)} {row['wall_s']} s, {row['eval_count']} token", flush=True)
    stop.set()
    mem = {"file_gb": round(tags.get("size", 0) / 1e9, 2), "loaded_gb": round(ps.get("size", 0) / 1e9, 2),
           "on_gpu_gb": round(ps.get("size_vram", 0) / 1e9, 2), "gpu_share": round(ps.get("size_vram", 0) / max(1, ps.get("size", 1)), 2),
           "vram_before_mb": before, "vram_peak_mb": peak, "vram_peak_delta_mb": peak - before,
           "load_s": round(load.get("load_duration", 0) / 1e9, 1)}
    mem_path = OUT / f"mem_{model}.json"
    if done and mem_path.exists():  # chạy lại trên rows có sẵn: không sinh đủ nên đỉnh VRAM lần này không dùng được, lấy số của lần đo đủ
        mem = json.loads(mem_path.read_text(encoding="utf-8"))
    else:
        mem_path.write_text(json.dumps(mem), encoding="utf-8")
    res = {"label": label, "model": model, **mem, "passes": passes, "tasks": {}, "first": {}}

    def tok_s(x):
        return sum(r["eval_count"] for r in x) / (sum(r["eval_duration"] for r in x) / 1e9)

    for task, items in prompts.items():
        rs = [r for r in rows if r["task"] == task and r["id"] in items and r["pass"] < passes]
        per_pass = [1000 / tok_s([r for r in rs if r["pass"] == p]) for p in range(passes)]
        in_s = sum(r["prompt_eval_duration"] for r in rs) / 1e9
        wall = [r["wall_s"] for r in rs]
        first = {r["id"]: r["response"] for r in rs if r["pass"] == 0}
        res["first"][task] = first
        res["tasks"][task] = {
            "n": len(items), "out_tok_s": round(tok_s(rs), 1), "ms_per_token": round(1000 / tok_s(rs), 1),
            "ms_per_token_min": round(min(per_pass), 1), "ms_per_token_max": round(max(per_pass), 1),
            "out_tok_mean": round(sum(r["eval_count"] for r in rs) / len(rs)),
            "prompt_tok_s": round(sum(r["prompt_eval_count"] for r in rs) / in_s, 1) if in_s else None,
            "call_mean_s": round(float(np.mean(wall)), 1), "call_p50_s": round(float(np.percentile(wall, 50)), 1),
            "call_p95_s": round(float(np.percentile(wall, 95)), 1),
            "changed_between_passes": len({r["id"] for r in rs if r["response"] != first[r["id"]]})}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--passes", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gold = {d["job_id"]: d["gold"] for d in map(json.loads, GOLD.open(encoding="utf-8"))}
    jobs = {d["job_id"]: d for d in map(json.loads, JDS.open(encoding="utf-8")) if d["job_id"] in gold}
    jobs = {k: jobs[k] for k in list(gold)[:a.n]}
    cvs = load_cvs()
    prompts = {"jd": {k: _JOB_SKILLS_PROMPT_V2.format(title=j.get("title", ""), description=(j.get("description") or "")[:MAX_JOB_CHARS])
                      for k, j in jobs.items()},
               "cv": {k: c["prompt"] for k, c in cvs.items()}}
    res = [run_model(label, model, prompts, a.passes) for label, model in MODELS]
    unload_all()
    enc = SkillMatcher().encode  # bge-m3 đã chuẩn hoá (qua RETRIEVAL_URL nếu có)
    for r in res:
        first = r.pop("first")
        rows = [match_count(skills_of(first["jd"][jid]), gold[jid], enc, MATCH_THRESHOLD) for jid in jobs]
        r["tasks"]["jd"].update(exact=prf(rows, "exact"), soft=prf(rows, "soft"))
        sc = [cv_score(cv_fields(first["cv"][k], c["text"]), c) for k, c in cvs.items()]
        r["tasks"]["cv"].update(name_ok=sum(x["name"] for x in sc), title_ok=sum(x["title"] for x in sc), years_ok=sum(x["years"] for x in sc),
                                skill_recall=round(float(np.mean([x["skill_recall"] for x in sc])), 3))
    (OUT / "quantization.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    ref = res[0]
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    L = ["# LLM lõi trước / sau lượng tử hoá (cv2job-core: Qwen2.5-3B + QLoRA 4 nhiệm vụ)", "",
         f"Máy đo: {gpu}, Ollama trong Docker. Hai nhiệm vụ agent thật sự gọi LLM khi chạy, đúng prompt và tham số của agent "
         f"(JSON mode, temperature 0, num_ctx 4096): trích kỹ năng tin tuyển dụng ({len(jobs)} JD có nhãn gold) và đọc CV thành hồ sơ "
         f"({len(cvs)} CV tổng hợp có nhãn, 6 EN + 6 VI). Mỗi bản chạy {a.passes} lượt trên cả hai bộ, không tính lượt nạp model. "
         "Giải thích từng job là câu mẫu từ code, tư vấn nghề mặc định cũng là câu mẫu, nên không có gì để đo.", "", FP16_NOTE, "",
         "## Bộ nhớ", "",
         "| Bản | File (GB) | Bộ nhớ khi nạp (GB) | Phần trên GPU | Đỉnh VRAM khi sinh (MB, tăng so với trước khi nạp) | Nạp model (s) |",
         "|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['label']} | {r['file_gb']} | {r['loaded_gb']} | {r['on_gpu_gb']} GB ({r['gpu_share']:.0%}) | "
                 f"{r['vram_peak_delta_mb']} (đỉnh {r['vram_peak_mb']}, trước {r['vram_before_mb']}) | {r['load_s']} |")
    for task, name in TASKS.items():
        acc = "F1 exact | F1 soft" if task == "jd" else "Tên đúng | Chức danh đúng | Số năm đúng | Recall kỹ năng"
        L += ["", f"## {name}", "",
              f"| Bản | Sinh (token/s) | ms/token (min–max {a.passes} lượt) | Token sinh TB | Đọc prompt (token/s) | Một lời gọi: TB / p50 / p95 (s) | {acc} |",
              "|---|---|---|---|---|---|" + "---|" * (acc.count("|") + 1)]
        for r in res:
            t = r["tasks"][task]
            a_ = (f"{t['exact']['f1']:.3f} | {t['soft']['f1']:.3f}" if task == "jd" else
                  f"{t['name_ok']}/{t['n']} | {t['title_ok']}/{t['n']} | {t['years_ok']}/{t['n']} | {t['skill_recall']:.3f}")
            L.append(f"| {r['label']} | {t['out_tok_s']} | {t['ms_per_token']} ({t['ms_per_token_min']}–{t['ms_per_token_max']}) | {t['out_tok_mean']} | "
                     f"{t['prompt_tok_s']} | {t['call_mean_s']} / {t['call_p50_s']} / {t['call_p95_s']} | {a_} |")
    L += ["", f"So với {ref['label']}:", ""]
    for r in res[1:]:
        L.append(f"- **{r['label']}**: file nhỏ hơn {1 - r['file_gb'] / ref['file_gb']:.0%} ({ref['file_gb']} → {r['file_gb']} GB); "
                 f"đỉnh VRAM tăng thêm {ref['vram_peak_delta_mb']} → {r['vram_peak_delta_mb']} MB.")
        for task, name in TASKS.items():
            x, y = ref["tasks"][task], r["tasks"][task]
            L.append(f"  - {name}: ms/token {x['ms_per_token']} → {y['ms_per_token']} ({x['ms_per_token'] / y['ms_per_token']:.1f} lần nhanh hơn); "
                     f"một lời gọi {x['call_mean_s']} → {y['call_mean_s']} s; số câu trả lời đổi giữa các lượt: "
                     f"{x['changed_between_passes']} và {y['changed_between_passes']} / {y['n']}.")
    L += ["", "Cách đọc:", "",
          "- Chênh tốc độ chủ yếu do bản lớn KHÔNG VỪA GPU 4 GB (xem cột \"Phần trên GPU\"): phần còn lại chạy trên CPU. "
          "Trên GPU đủ VRAM cho cả hai bản, chênh lệch sẽ nhỏ hơn nhiều; số này là của máy demo, không phải của phép lượng tử hoá nói chung.",
          "- Chênh F1 nằm trong nhiễu: khoảng tin cậy 95% của F1 soft trên 40 JD này rộng cỡ ±0,05 (results/job_skills/job_skills.md), "
          "nên chỉ kết luận được là không thấy mất độ chính xác đo được, không kết luận được bản nào tốt hơn. "
          "Bộ CV chỉ 12 file: chênh 1 file là 8 điểm phần trăm.",
          "- Đỉnh VRAM là mức của CẢ GPU (nvidia-smi) trừ mức trước khi nạp; tiến trình khác dùng GPU trong lúc đo sẽ lẫn vào.",
          "- Giới hạn: một máy; nhãn gold JD do LLM gán; CV là CV tổng hợp dựng bằng mẫu, sạch hơn CV thật; không đo ô chat (không có nhãn)."]
    (OUT / "quantization.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
