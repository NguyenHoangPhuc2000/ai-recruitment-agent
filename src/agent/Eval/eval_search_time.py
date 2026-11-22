"""
eval_search_time.py
--------------------
Số liệu vận hành trên slide 8 / 18, đo trên stack Docker đang chạy:
  - thời gian 1 lần tìm job cho 20 CV eval: Qdrant (hybrid_search, dense + sparse) vs pgvector + FTS
    (search.weighted_hybrid_search_top_k), cùng query agent (build_job_query), k = 20 như retrieve_jobs_node.
    Cả hai nhúng query qua service retrieval (RETRIEVAL_URL) -> cùng model, cùng máy. Mỗi CV đo 1 lần / hệ,
    đảo thứ tự hệ giữa các CV; 1 query làm nóng không tính. Cache Redis 600 s: CV chưa tìm trong 10 phút = không trúng cache.
  - dung lượng: model LLM (Ollama /api/tags), collection Qdrant "jobs" (RAM container + thư mục trên đĩa).

CHẠY (từ src/, stack Docker đang chạy, KHÔNG có lượt CV nào đang chạy trên web):
  RETRIEVAL_URL=http://127.0.0.1:8001 python -m agent.Eval.eval_search_time
ĐẦU RA: labeling_cv2job/qdrant/search_time.{json,md}
"""

import json
import os
import subprocess
import time
import urllib.request

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
import agent.Eval.eval_rerank as R
from agent.Eval.tune_cv2job_weights import LAB, _HERE

OUT = LAB / "qdrant"
FETCH = 20


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()


def sizes():
    tags = json.load(urllib.request.urlopen("http://127.0.0.1:11435/api/tags", timeout=10))["models"]
    coll = json.load(urllib.request.urlopen("http://127.0.0.1:6333/collections/jobs", timeout=10))["result"]
    return {"llm_models": [{"name": m["name"], "bytes": m["size"], "gb": round(m["size"] / 1e9, 2),
                            "quant": m.get("details", {}).get("quantization_level")} for m in tags],
            "qdrant_points": coll["points_count"], "qdrant_quantization": coll["config"].get("quantization_config"),
            "qdrant_container_mem": sh(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", "recruitment_qdrant"]),
            "qdrant_jobs_dir_on_disk": sh(["docker", "exec", "recruitment_qdrant", "du", "-sh", "/qdrant/storage/collections/jobs"]),
            "bge_m3_weights": sh(["docker", "exec", "cv2job_retrieval", "sh", "-c",
                                  "find /root/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots -name model.safetensors -exec stat -L -c '%s %n' {} +"]),
            "retrieval_device": json.load(urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=10)).get("device")}


def main():
    assert os.environ.get("RETRIEVAL_URL"), "đặt RETRIEVAL_URL=http://127.0.0.1:8001 (nhúng qua service, không nạp bge-m3 lần 2)"
    os.environ.pop("REDIS_URL", None)
    from qdrant_jobs import hybrid_search
    from search import weighted_hybrid_search_top_k

    from agent.job_nodes import build_job_query

    ids = set(R.load_candidates("rawtext"))
    cvs = [c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8")) if c["cv_id"] in ids]
    systems = {"pgvector": lambda q: weighted_hybrid_search_top_k(q, k=FETCH, raise_errors=True),
               "qdrant": lambda q: hybrid_search(q, k=FETCH)}
    for fn in systems.values():
        fn("warm up: registered nurse ICU")
    rows = []
    for i, c in enumerate(cvs):
        q = build_job_query(c["parsed"], c["text"])
        order = list(systems) if i % 2 == 0 else list(systems)[::-1]
        for s in order:
            t = time.perf_counter()
            n = len(systems[s](q))
            rows.append({"cv_id": c["cv_id"], "system": s, "seconds": round(time.perf_counter() - t, 3), "n_jobs": n})
            print(rows[-1], flush=True)
    summary = {}
    for s in systems:
        xs = [r["seconds"] for r in rows if r["system"] == s]
        summary[s] = {"n": len(xs), "p50": round(float(np.percentile(xs, 50)), 2),
                      "p95": round(float(np.percentile(xs, 95)), 2), "mean": round(float(np.mean(xs)), 2)}
    res = {"measured_at": time.strftime("%Y-%m-%d %H:%M"), "k": FETCH, "summary": summary, "sizes": sizes(), "runs": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "search_time.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [f"# Thời gian tìm job + dung lượng ({res['measured_at']}, stack Docker)\n",
          "| hệ | n | p50 (s) | p95 (s) | mean (s) |", "|---|---|---|---|---|"]
    md += [f"| {s} | {v['n']} | {v['p50']} | {v['p95']} | {v['mean']} |" for s, v in summary.items()]
    md += ["", "```json", json.dumps(res["sizes"], ensure_ascii=False, indent=1), "```"]
    (OUT / "search_time.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
