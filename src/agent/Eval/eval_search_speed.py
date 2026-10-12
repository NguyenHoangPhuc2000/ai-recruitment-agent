"""
eval_search_speed.py
---------------------
Đo tốc độ + chất lượng bước retrieve_jobs (search.weighted_hybrid_search_top_k, query = text CV thô, sw 0,9)
khi đổi 3 thứ:
  probes : số cụm ivfflat quét (pgvector mặc định 1; lists=94 -> chỉ quét ~1% bảng)
  terms  : cách chọn từ cho nhánh keyword — "tf" (cũ: từ lặp nhiều trong CV -> toàn từ phổ biến, OR khớp ~98% bảng)
           hoặc "idf" (từ hiếm theo bảng fts_term_df)
  scope  : nhánh keyword quét "all" (cả bảng, cũ) hay chỉ chấm điểm cho 100 ứng viên "semantic"
Chất lượng chấm bằng nhãn fit thật (3 file nhãn, 20 CV); job chưa nhãn tính là không phù hợp, kèm judged@5.
pool_fit@10 = số job phù hợp (nhãn >= 1) trong top-10 — đúng tập ứng viên agent đưa vào rerank R3.

CHẠY (từ src/, cần Postgres cv_matching + bảng fts_term_df):
  python -m agent.Eval.eval_search_speed [--write-supplement]
ĐẦU RA: agent/Eval/results/labeling_cv2job/search_speed/{search_speed.md, runs.jsonl}
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import pandas as pd

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.Eval.tune_cv2job_weights import LAB, _HERE, read_labels, write_supplement

# (probes, terms, scope); (1, "tf", "all") = cấu hình cũ
CONFIGS = [(1, "tf", "all"), (1, "idf", "all"), (1, "idf", "semantic"), (10, "idf", "semantic")]
LABEL_FILES = [LAB / "fit_labels.csv", LAB / "weights" / "fit_labels_supplement.csv",
               LAB / "rerank" / "fit_labels_rerank.csv"]


def main():
    ap = argparse.ArgumentParser(description="Tốc độ + chất lượng retrieve_jobs theo probes / cách chọn từ keyword")
    ap.add_argument("--write-supplement", action="store_true", help="tạo trang gán nhãn cho cặp top-5 chưa có nhãn")
    a = ap.parse_args()

    import search
    from embedding import encode_query

    out = LAB / "search_speed"
    out.mkdir(parents=True, exist_ok=True)
    pool = json.loads((LAB / "label_pool.json").read_text(encoding="utf-8"))
    ids = {j["jd_id"] for j in pool["jds"]}
    cvs = [c for c in map(json.loads, (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8")) if c["cv_id"] in ids]
    labels = {}
    for p in LABEL_FILES:
        labels.update(read_labels(p))

    encode_query("warm up")  # nạp model trước, để thời gian đo chỉ là search
    base = search.settings
    runs, rows = [], []
    for i, cv in enumerate(cvs, 1):
        q = cv["text"][:2000]
        for probes, terms, scope in CONFIGS:  # xen kẽ cấu hình trong từng CV -> cache Postgres công bằng giữa các cấu hình
            search.settings = dataclasses.replace(base, ivfflat_probes=probes)
            os.environ["KEYWORD_TERMS"] = terms
            t = time.perf_counter()
            res = search.weighted_hybrid_search_top_k(q, k=10, keyword_scope=scope)
            sec = time.perf_counter() - t
            ranked = [str(j["job_id"]) for j in res]
            gains = {jid: g for (cid, jid), g in labels.items() if cid == cv["cv_id"]}
            top5 = ranked[:5]
            first = next((r for r, j in enumerate(top5, 1) if gains.get(j, 0) >= 1), None)
            rows.append({"config": f"probes={probes}, {terms}, {scope}", "cv_id": cv["cv_id"], "seconds": sec,
                         "p@5": sum(gains.get(j, 0) >= 1 for j in top5) / 5,
                         "p@5_strict": sum(gains.get(j, 0) >= 2 for j in top5) / 5,
                         "mrr": 1 / first if first else 0.0,
                         "judged@5": sum(j in gains for j in top5) / 5,
                         "pool_fit@10": sum(gains.get(j, 0) >= 1 for j in ranked)})
            runs.append({"cv_id": cv["cv_id"], "query": f"p{probes}-{terms}-{scope}", "sw": 0.9,
                         "jobs": [{"job_id": str(j["job_id"]), "title": j["title"], "company": j.get("company"),
                                   "experience": j.get("experience"), "description": j.get("description")}
                                  for j in res]})
        print(f"  {i}/{len(cvs)} CV", flush=True)
    search.settings = base

    with (out / "runs.jsonl").open("w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    table = df.groupby("config", sort=False).agg(
        seconds_median=("seconds", "median"), seconds_max=("seconds", "max"), p5=("p@5", "mean"),
        p5_strict=("p@5_strict", "mean"), mrr=("mrr", "mean"), judged5=("judged@5", "mean"),
        pool_fit10=("pool_fit@10", "mean")).reset_index()
    md = [f"# Tốc độ + chất lượng retrieve_jobs ({len(cvs)} CV, {len(labels)} nhãn)\n",
          "Query = text CV thô 2000 ký tự, sw 0,9 / kw 0,1, top-10. Thời gian = 1 lần gọi search (model đã nạp, "
          "cache Postgres ấm). Job chưa nhãn tính là không phù hợp — judged@5 thấp nghĩa là cấu hình bị chấm thiệt.\n",
          table.round(3).to_markdown(index=False)]
    (out / "search_speed.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    if a.write_supplement:
        write_supplement(runs, labels, {c["cv_id"]: c for c in cvs}, 5, out, 42)


if __name__ == "__main__":
    main()
