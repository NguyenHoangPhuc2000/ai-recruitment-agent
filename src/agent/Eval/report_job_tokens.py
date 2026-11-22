"""
report_job_tokens.py
---------------------
Thống kê token (tokenizer bge-m3) của corpus JOB đang nạp vào Qdrant "jobs" (Task 2 mục 1.5: embedding & kiểm soát token).
Văn bản = đúng văn bản nhúng của chế độ whole: "title. description" (qdrant_jobs.job_points / job_sections.chunk_job),
mô hình cắt ở settings.max_seq_length.

CHẠY (từ src/, cần Postgres; tokenizer lấy từ cache HF): python -m agent.Eval.report_job_tokens
ĐẦU RA: agent/Eval/results/data_stats/{job_tokens.md, job_tokens.json, 7_job_token_hist.png}
"""

from __future__ import annotations

import json
import time

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.Eval.report_data_stats import BLUE, INK, MUTED, ORANGE, OUT, SURFACE, save, style


def main():
    import matplotlib.pyplot as plt
    from transformers import AutoTokenizer

    from config import settings
    from db import get_db_connection

    tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
    lens, srcs = [], []
    t = time.perf_counter()
    conn = get_db_connection()
    try:
        with conn.cursor(name="job_tokens") as cur:  # cursor phía server: máy 8 GB không nạp nổi 69k mô tả một lúc
            cur.execute("SELECT coalesce(source, 'linkedin'), coalesce(title, ''), coalesce(description, '') FROM job_postings;")
            while rows := cur.fetchmany(2000):
                lens += [len(x) for x in tok([f"{ti}. {d}" for _, ti, d in rows])["input_ids"]]
                srcs += [s for s, _, _ in rows]
    finally:
        conn.close()
    t_tok = time.perf_counter() - t
    n, src = np.array(lens), np.array(srcs)
    lim = settings.max_seq_length
    pct = lambda q: int(np.percentile(n, q))  # noqa: E731
    by_src = {s: {"jobs": int((src == s).sum()), "mean": round(float(n[src == s].mean()), 1),
                  "p95": int(np.percentile(n[src == s], 95)), "truncated": round(float((n[src == s] > lim).mean()), 4)}
              for s in sorted(set(src))}
    res = {"jobs": len(n), "tokens_total": int(n.sum()), "tokens_embedded": int(np.minimum(n, lim).sum()),
           "mean": round(float(n.mean()), 1), "median": pct(50), "p95": pct(95), "p99": pct(99), "max": int(n.max()),
           "max_seq_length": lim, "truncated": round(float((n > lim).mean()), 4),
           "over_512": round(float((n > 512).mean()), 4), "over_8192": round(float((n > 8192).mean()), 4),
           "by_source": by_src, "tokenize_s": round(t_tok, 1)}
    # thời gian nhúng đo thật: eval_chunking (10.450 job, GPU RTX 3050, dense + sparse 1 lượt): 66–72 ms/job
    ms_per_job = 69
    res["embed_estimate_min"] = round(len(n) * ms_per_job / 60000, 1)

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.hist(np.minimum(n, 3000), bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
    ax.axvline(lim, color=ORANGE, linewidth=2)
    ax.text(lim + 40, ax.get_ylim()[1] * 0.85, f"cắt ở {lim} token\n{res['truncated']:.1%} job bị cắt", color=INK, fontsize=9)
    ax.set_xlabel("số token / job (bge-m3; >3000 gộp vào cột cuối)", color=MUTED, fontsize=9)
    ax.set_ylabel("số job")
    style(ax, f"Độ dài job theo token bge-m3 ({len(n):,} job, trung vị {res['median']}, p95 {res['p95']})")
    save(fig, "7_job_token_hist.png")

    md = [f"# Token corpus job (bge-m3) — {len(n):,} job trong Qdrant \"jobs\"\n",
          "| chỉ số | giá trị |", "|---|---|",
          f"| tổng token (toàn văn) | {res['tokens_total']:,} |",
          f"| token thực sự nhúng (cắt ở {lim}) | {res['tokens_embedded']:,} |",
          f"| trung bình / trung vị | {res['mean']} / {res['median']} |",
          f"| p95 / p99 / max | {res['p95']} / {res['p99']} / {res['max']:,} |",
          f"| > {lim} token (bị cắt) | {res['truncated']:.1%} |",
          f"| > 512 token | {res['over_512']:.1%} |",
          f"| > 8.192 token (giới hạn bge-m3) | {res['over_8192']:.2%} |",
          f"| ước tính nhúng lại toàn bộ (GPU RTX 3050, ~{ms_per_job} ms/job dense + sparse) | ~{res['embed_estimate_min']} phút |",
          "\n## Theo nguồn\n", "| nguồn | job | token TB | p95 | bị cắt |", "|---|---|---|---|---|"]
    md += [f"| {s} | {v['jobs']:,} | {v['mean']} | {v['p95']} | {v['truncated']:.1%} |" for s, v in by_src.items()]
    md.append("\n![token](7_job_token_hist.png)")
    (OUT / "job_tokens.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "job_tokens.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
