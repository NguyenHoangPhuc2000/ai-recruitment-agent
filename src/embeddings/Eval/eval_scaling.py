"""
eval_scaling.py
----------------
#14 Tìm kiếm theo QUY MÔ dữ liệu: thời gian tìm top-10 (hybrid dense + sparse như agent, và riêng dense) khi kho Qdrant có
1k / 10k / 50k tin tuyển dụng, so với collection thật "jobs" (toàn bộ). Kho Qdrant của hệ thống chứa TIN TUYỂN DỤNG
(agent tìm việc cho CV), không chứa CV, nên "quy mô" ở đây là số tin.

Cách làm: chép N point đầu (vector dense + sparse + payload, không nhúng lại) từ "jobs" sang collection tạm scale_<N> cùng
cấu hình (ensure_collection), chờ Qdrant lập chỉ mục, đo, rồi XOÁ collection tạm. Câu truy vấn = vector của 20 tin nằm ngoài
50k tin đã chép (không cần nạp bge-m3; thời gian nhúng câu hỏi không phụ thuộc quy mô kho nên không đo ở đây).

CHẠY (từ src/, cần Qdrant):  python -m embeddings.Eval.eval_scaling
ĐẦU RA: src/embeddings/Eval/results/scaling/{scaling.json, scaling.md}
shortcut: N point đầu theo thứ tự id, không lấy mẫu ngẫu nhiên; chất lượng (nDCG) không so được giữa các kho khác nhau nên chỉ đo thời gian.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from embeddings.qdrant_jobs import COLLECTION, client, ensure_collection, search_jobs

OUT = Path(__file__).resolve().parent / "results" / "scaling"
SIZES = [1000, 10000, 50000]
N_QUERY, REPS = 20, 3


def build(qc) -> tuple:
    """Chép point sang các collection tạm; trả (câu truy vấn, giây chép của từng cỡ)."""
    from qdrant_client import models as m

    for n in SIZES:
        ensure_collection(qc, f"scale_{n}", recreate=True)
    offset, i, queries, t0, took = None, 0, [], time.perf_counter(), {}
    while len(queries) < N_QUERY:
        pts, offset = qc.scroll(COLLECTION, limit=500, offset=offset, with_payload=True, with_vectors=True)
        if not pts:
            break
        for n in SIZES:
            part = pts[:max(0, n - i)]
            if part:
                qc.upsert(f"scale_{n}", [m.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in part], wait=True)
            if i < n <= i + len(pts):
                took[n] = round(time.perf_counter() - t0, 1)
        if i + len(pts) > SIZES[-1]:  # phần vượt quá cỡ lớn nhất: dùng làm câu truy vấn
            queries += [p.vector for p in pts[max(0, SIZES[-1] - i):]][:N_QUERY - len(queries)]
        i += len(pts)
        if offset is None:
            break
    return queries, took


def wait_indexed(qc, name: str, timeout: int = 600) -> dict:
    t0 = time.perf_counter()
    while True:
        info = qc.get_collection(name)
        if str(info.status).lower().endswith("green") or time.perf_counter() - t0 > timeout:
            return {"points": info.points_count, "indexed_vectors": info.indexed_vectors_count, "status": str(info.status),
                    "wait_s": round(time.perf_counter() - t0, 1)}
        time.sleep(2)


def measure(qc, name: str, queries: list) -> dict:
    out = {}
    for label, w in (("hybrid", 0.9), ("dense", 1.0)):
        ms = []
        for rep in range(REPS + 1):  # lượt đầu làm nóng, không tính
            for q in queries:
                sp = q["sparse"]
                t = time.perf_counter()
                search_jobs(np.asarray(q["dense"], dtype=np.float32), dict(zip(sp.indices, sp.values)), k=10, pool=200,
                            dense_w=w, collection=name, qc=qc)
                if rep:
                    ms.append((time.perf_counter() - t) * 1000)
        out[label] = {"p50": round(float(np.percentile(ms, 50)), 1), "p95": round(float(np.percentile(ms, 95)), 1),
                      "mean": round(float(np.mean(ms)), 1), "n": len(ms)}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qc, rows = client(), []
    try:
        queries, took = build(qc)
        assert len(queries) == N_QUERY, f"chỉ lấy được {len(queries)} câu truy vấn (kho nhỏ hơn {SIZES[-1]} point?)"
        for name, n in [(f"scale_{n}", n) for n in SIZES] + [(COLLECTION, None)]:
            info = wait_indexed(qc, name)
            rows.append({"collection": name, "copy_s": took.get(n), **info, **measure(qc, name, queries)})
            print(rows[-1], flush=True)
    finally:
        for n in SIZES:
            if qc.collection_exists(f"scale_{n}"):
                qc.delete_collection(f"scale_{n}")
    (OUT / "scaling.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# Tìm kiếm theo quy mô kho tin tuyển dụng (Qdrant)", "",
         f"{N_QUERY} câu truy vấn x {REPS} lượt (sau 1 lượt làm nóng), top-10 từ pool 200 mỗi nhánh, cùng cấu hình collection với agent "
         "(dense 1024 chiều trên đĩa + int8 trong RAM, sparse trên đĩa). Chỉ đo thời gian Qdrant trả kết quả, không gồm nhúng câu hỏi. Đơn vị: ms.", "",
         "| Kho | Số tin | Vector đã lập chỉ mục HNSW | Hybrid p50 | Hybrid p95 | Dense p50 | Dense p95 | Chép + ghi (s) |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['collection']} | {r['points']} | {r['indexed_vectors']} | {r['hybrid']['p50']} | {r['hybrid']['p95']} | {r['dense']['p50']} | "
          f"{r['dense']['p95']} | {r['copy_s'] if r['copy_s'] is not None else '-'} |" for r in rows]
    (OUT / "scaling.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
