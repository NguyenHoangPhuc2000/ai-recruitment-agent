"""
new20_llm_labels.py
--------------------
#15 Mở rộng ground truth CV -> Job bằng nhãn LLM: thêm 20 CV thật (Resume.csv, 1 CV / ngành, KHÔNG trùng 20 CV đã có nhãn
người). Nhãn fit 0/1/2 do LLM (Claude) đọc CV + mô tả việc rồi chấm MÙ (không biết việc nào do cấu hình nào đưa ra);
đây là LLM-as-judge, không phải nhãn người, nên lưu RIÊNG (tên file không khớp glob fit_labels*.csv của eval_ablation)
và báo cáo riêng, không trộn vào bảng P@5 chính.

  pool  : đọc kết quả lô agent (top-5 cuối = V3) qua API, chạy 3 cấu hình cơ sở trên Postgres (keyword, dense, hybrid),
          gộp top-5 mỗi cấu hình thành pool, xáo, xuất gói đọc cho người / LLM chấm (judge_pack_*.txt, việc ghi J1..Jn).
  score : đọc llm_labels.csv (cv_id, job_id, label) -> P@5, MRR, nDCG@5 từng cấu hình (ngưỡng nhãn >= 1 và >= 2).

CHẠY (từ src/; pool cần app :8000 đã chạy xong lô, Postgres, RETRIEVAL_URL):
  python -m agent.Eval.new20_llm_labels pool --batch <batch_id>
  python -m agent.Eval.new20_llm_labels score
ĐẦU RA: results/labeling_cv2job/new20_llm/{pool.json, judge_pack_*.txt, llm_labels.csv, new20_llm.md}
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
from pathlib import Path

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)

HERE = Path(__file__).resolve().parent
LAB = HERE / "results" / "labeling_cv2job"
OUT = LAB / "new20_llm"
# B1, B2, V1, V3 của bảng ablation; agent = lô chạy lại với market=all (cùng kho với 3 cấu hình cơ sở), agent_vn = lô đầu
# với bộ lọc mặc định market=vn (chỉ tin VietnamWorks / ITviec) - không so trực tiếp được, giữ để tham khảo.
SYSTEMS = ["keyword", "dense", "hybrid", "agent", "agent_vn"]
K = 5


def _get(url: str) -> dict:
    return json.load(urllib.request.urlopen(url, timeout=120))


def make_pool(batch: str, base: str) -> None:
    import pandas as pd

    from search import semantic_search_top_k, weighted_hybrid_search_top_k
    from agent.job_nodes import parsed_prefix_query
    from db import get_db_connection

    picks = {p["cv_id"]: p for p in json.loads((LAB / "new20_cvs.json").read_text())}
    df = pd.read_csv(HERE.parents[1] / "db" / "Resume" / "Resume.csv")
    texts = {str(r.ID): str(r.Resume_str) for r in df.itertuples() if str(r.ID) in picks}
    cur, rng, cvs = get_db_connection().cursor(), random.Random(7), []
    for row in _get(f"{base}/api/batches/{batch}")["runs"]:
        cv_id = Path(row["filename"]).stem
        if row["status"] != "done":
            print(f"bỏ {cv_id}: {row['status']} {row.get('error')}")
            continue
        res = _get(f"{base}/api/runs/{row['id']}")["result"]
        q = parsed_prefix_query(res["cv"], texts[cv_id])
        # cùng 3 cấu hình cơ sở với make_cv2job_label_sheet.run_systems (keyword = hybrid trọng số 0/1)
        ids_of = lambda rs: [str(j["job_id"]) for j in rs]  # noqa: E731
        rankings = {"keyword": ids_of(weighted_hybrid_search_top_k(q, k=K, semantic_weight=0.0, keyword_weight=1.0)),
                    "dense": ids_of(semantic_search_top_k(q, k=K)), "hybrid": ids_of(weighted_hybrid_search_top_k(q, k=K)),
                    "agent": [str(j["id"]) for j in res["jobs"]][:K]}
        ids = sorted({j for r in rankings.values() for j in r})
        rng.shuffle(ids)
        cur.execute("select job_id, title, company, experience, description from job_postings where job_id = any(%s)", (ids,))
        jobs = {str(i): {"title": t, "company": c, "experience": e, "description": d} for i, t, c, e, d in cur.fetchall()}
        cvs.append({"cv_id": cv_id, "category": picks[cv_id]["category"], "run_id": row["id"], "parsed": res["cv"], "text": texts[cv_id],
                    "rankings": rankings, "pool": [i for i in ids if i in jobs], "jobs": jobs})
        print(f"{cv_id} {picks[cv_id]['category']}: pool {len(cvs[-1]['pool'])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pool.json").write_text(json.dumps(cvs, ensure_ascii=False, indent=1), encoding="utf-8")
    for b in range(0, len(cvs), 4):  # gói đọc: 4 CV mỗi file, việc ghi J1..Jn theo thứ tự đã xáo, không có cấu hình / thứ hạng
        L = []
        for c in cvs[b:b + 4]:
            L += [f"\n######## CV {c['cv_id']} ########", " ".join(c["text"].split())[:3200], ""]
            for n, jid in enumerate(c["pool"], 1):
                j = c["jobs"][jid]
                L += [f"--- J{n} | {j['title']} | {j['company'] or ''} | {j['experience'] or 'cấp độ không rõ'}",
                      " ".join((j["description"] or "").split())[:1100]]
        (OUT / f"judge_pack_{b // 4 + 1}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{len(cvs)} CV, {sum(len(c['pool']) for c in cvs)} cặp -> {OUT}")


def score() -> None:
    cvs = json.loads((OUT / "pool.json").read_text(encoding="utf-8"))
    lab = {(r["cv_id"], r["job_id"]): int(r["label"]) for r in csv.DictReader((OUT / "llm_labels.csv").open(encoding="utf-8"))}
    for c in cvs:  # pool_extra: việc chỉ có trong top-5 của lô market=all, chấm SAU và KHÔNG mù
        c["pool"] = c["pool"] + c.get("pool_extra", [])
    miss = [(c["cv_id"], j) for c in cvs for j in c["pool"] if (c["cv_id"], j) not in lab]
    assert not miss, f"thiếu nhãn {len(miss)} cặp, vd {miss[:3]}"
    res = {}
    for th in (1, 2):
        for s in SYSTEMS:
            p5, mrr, ndcg = [], [], []
            for c in cvs:
                r = c["rankings"][s][:K]
                g = [lab[(c["cv_id"], j)] for j in r]
                rel = [int(x >= th) for x in g]
                p5.append(sum(rel) / K)
                mrr.append(next((1 / (i + 1) for i, x in enumerate(rel) if x), 0.0))
                ideal = sorted((lab[(c["cv_id"], j)] for j in c["pool"]), reverse=True)[:K]
                dcg = lambda xs: sum((2 ** x - 1) / np.log2(i + 2) for i, x in enumerate(xs))  # noqa: E731
                ndcg.append(dcg(g) / dcg(ideal) if dcg(ideal) else 0.0)
            res[(th, s)] = {"p5": round(float(np.mean(p5)), 3), "mrr": round(float(np.mean(mrr)), 3), "ndcg5": round(float(np.mean(ndcg)), 3)}
    n = len(lab)
    dist = {v: sum(x == v for x in lab.values()) for v in (0, 1, 2)}
    name = {"keyword": "B1 keyword", "dense": "B2 bge-m3 dense", "hybrid": "V1 hybrid", "agent": "V3 agent (đa yếu tố), mọi thị trường",
            "agent_vn": "V3 agent, chỉ thị trường VN (không so trực tiếp)"}
    blind = sum("nonblind" not in r["rater"] for r in csv.DictReader((OUT / "llm_labels.csv").open(encoding="utf-8")))
    L = ["# Nhãn fit mở rộng: 20 CV mới, LLM chấm (LLM-as-judge)", "",
         f"{len(cvs)} CV thật Resume.csv (1 CV / ngành, không trùng 20 CV có nhãn người), {n} cặp CV-việc từ pool top-{K} của 4 cấu hình. "
         f"Nhãn 0/1/2 do LLM (Claude) chấm; {blind} cặp chấm mù, {n - blind} cặp (việc chỉ có trong top-5 của agent ở lô market=all) chấm sau và "
         f"KHÔNG mù. Phân bố: 0 = {dist[0]}, 1 = {dist[1]}, 2 = {dist[2]}. KHÔNG phải nhãn người; không trộn vào bảng chính. "
         "Quy ước của người chấm: CV đều là CV người Mỹ nên việc đặt tại Việt Nam tối đa 1, tin đăng bằng tiếng Việt 0.", ""]
    for th in (1, 2):
        L += [f"## Ngưỡng phù hợp: nhãn >= {th}", "", "| Cấu hình | P@5 | MRR | nDCG@5 |", "|---|---|---|---|"]
        L += [f"| {name[s]} | {res[(th, s)]['p5']} | {res[(th, s)]['mrr']} | {res[(th, s)]['ndcg5']} |" for s in SYSTEMS] + [""]
    (OUT / "new20_llm.md").write_text("\n".join(L), encoding="utf-8")
    (OUT / "new20_llm.json").write_text(json.dumps({f"{th}|{s}": v for (th, s), v in res.items()}, indent=1), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "score"])
    ap.add_argument("--batch")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    make_pool(a.batch, a.base) if a.cmd == "pool" else score()
