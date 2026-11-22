"""
make_cv2job_label_sheet.py
---------------------------
Tạo bộ nhãn "fit" thật (0/1/2) cho Agent CV -> Job bằng POOLING MÙ — cùng quy trình với
embeddings/Eval/make_label_sheet.py (JD -> CV), đổi vai: truy vấn = CV, ứng viên được gán nhãn = JOB.

  1. Dùng 24 CV (1/ngành) đã parse sẵn trong cv2job_cvs.jsonl (cùng bộ với eval CV -> Job / eval_explain).
  2. Mỗi CV chạy 4 cấu hình truy xuất trên job_postings (Postgres):
       hybrid_agent   : query của Agent (chức danh + kỹ năng + CV) — weighted hybrid min-max 0,9/0,1
       hybrid_rawtext : chỉ text CV thô (không có phần parse)       — weighted hybrid
       dense          : query của Agent — chỉ semantic (pgvector)
       keyword        : query của Agent — chỉ full-text dạng OR (hybrid với trọng số 0/1).
                        KHÔNG dùng sparse_search_top_k(): nó dùng plainto_tsquery (AND mọi từ) nên query dài
                        như một CV không khớp job nào (đã gặp: rỗng với cả 20 CV).
     Lấy top-`pool_k` (mặc định 5) mỗi cấu hình, gộp thành MỘT pool.
  3. Xáo CV và job, KHÔNG hiện cấu hình / thứ hạng / điểm / ngành.
  4. Xuất: results/labeling_cv2job/labeling.html + label_pool.json (bản đồ bí mật).

Thang: 0 = không phù hợp | 1 = phù hợp một phần (ứng viên có thể ứng tuyển, thiếu vài yêu cầu) | 2 = phù hợp tốt.
Chấm: python -m embeddings.Eval.eval_fit_labels --pool agent/Eval/results/labeling_cv2job/label_pool.json \
        --labels fit_labels_cv2job.csv --baseline hybrid_agent --ks 1 3 5 --out-dir agent/Eval/results/labeling_cv2job
(file pool giữ khoá "jd_id" = id truy vấn (CV) và cột CSV jd_id,cv_id = cv_id,job_id để dùng lại nguyên eval_fit_labels.py.)

CHẠY (từ src/, cần Postgres cv_matching):  python -m agent.Eval.make_cv2job_label_sheet --n-cvs 20
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.job_nodes import parsed_prefix_query  # query cũ của Agent lúc tạo pool (hybrid_agent)

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
sys.path.insert(0, str(_SRC / "embeddings" / "Eval"))
from category_labels import categories_for_title  # noqa: E402
from make_label_sheet import HTML_TEMPLATE  # noqa: E402

CVS_FIXTURE = _HERE / "cv2job_cvs.jsonl"
OUT_DIR = _HERE / "results" / "labeling_cv2job"


def html_template() -> str:
    """Giao diện của make_label_sheet.py, đổi nhãn: bên trái là CV (truy vấn), bên phải là job."""
    return (HTML_TEMPLATE
            .replace('<h2 id="jdh">JD</h2>', '<h2 id="jdh">CV</h2>')
            .replace("<h2>CV (ứng viên)</h2>", "<h2>Việc làm (job)</h2>")
            .replace('"JD " + (p.ji + 1)', '"CV " + (p.ji + 1)'))


def run_systems(query: str, raw: str, depth: int) -> Dict[str, List[Dict]]:
    from search import semantic_search_top_k, weighted_hybrid_search_top_k

    return {"hybrid_agent": weighted_hybrid_search_top_k(query, k=depth),
            "hybrid_rawtext": weighted_hybrid_search_top_k(raw, k=depth),
            "dense": semantic_search_top_k(query, k=depth),
            "keyword": weighted_hybrid_search_top_k(query, k=depth, semantic_weight=0.0, keyword_weight=1.0)}


def job_text(j: Dict, max_chars: int) -> str:
    head = f"{j['title']}\n{j.get('company') or ''} | {j.get('experience') or 'không rõ cấp độ'}\n\n"
    return head + (j.get("description") or "")[:max_chars]


def main():
    ap = argparse.ArgumentParser(description="Pool gán nhãn mù cho CV -> Job")
    ap.add_argument("--n-cvs", type=int, default=20)
    ap.add_argument("--pool-k", type=int, default=5)
    ap.add_argument("--depth", type=int, default=20, help="Số thứ hạng lưu mỗi cấu hình trong label_pool.json")
    ap.add_argument("--max-chars", type=int, default=6000, help="Cắt CV/JD hiển thị")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    a = ap.parse_args()
    if a.depth < a.pool_k:
        ap.error("--depth phải >= --pool-k")

    rng = random.Random(a.seed)
    cvs = [json.loads(l) for l in CVS_FIXTURE.open(encoding="utf-8")]
    cvs = rng.sample(cvs, min(a.n_cvs, len(cvs)))

    pool_json, html_items, sizes = [], [], []
    for i, cv in enumerate(cvs, 1):
        query = parsed_prefix_query(cv["parsed"], cv["text"])
        raw = cv["text"][:2000]
        res = run_systems(query, raw, a.depth)
        rankings = {s: [str(j["job_id"]) for j in jobs] for s, jobs in res.items()}
        by_id = {str(j["job_id"]): j for jobs in res.values() for j in jobs}
        pool = sorted({jid for r in rankings.values() for jid in r[: a.pool_k]})
        sizes.append(len(pool))
        pool_json.append({"jd_id": cv["cv_id"], "title": f"{cv['category']} | {cv['parsed'].get('title', '')}",
                          "cats": [cv["category"]], "rankings": rankings, "pool": pool,
                          "weak_relevant": {jid: cv["category"] in categories_for_title(by_id[jid]["title"]) for jid in pool}})
        shuffled = pool[:]
        rng.shuffle(shuffled)
        html_items.append({"jd_id": cv["cv_id"], "title": cv["parsed"].get("title") or "CV",
                           "text": cv["text"][: a.max_chars],
                           "items": [{"cv_id": jid, "text": job_text(by_id[jid], a.max_chars)} for jid in shuffled]})
        print(f"  {i}/{len(cvs)} CV {cv['category']}: pool {len(pool)} job", flush=True)
    rng.shuffle(html_items)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = f"cv2job-{a.seed}-{len(cvs)}-{a.pool_k}"
    meta = {"task": "cv_to_job", "seed": a.seed, "pool_k": a.pool_k, "depth": a.depth,
            "systems": list(pool_json[0]["rankings"]), "run_id": run_id,
            "note": "jd_id = cv_id (truy vấn), pool/cv_id trong CSV = job_id"}
    (out / "label_pool.json").write_text(json.dumps({"meta": meta, "jds": pool_json}, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    data = json.dumps(html_items, ensure_ascii=False).replace("</", "<\\/")
    html = (html_template().replace("__DATA__", data).replace("__RUNID__", run_id)
            .replace("__TITLE__", "Gán nhãn fit CV -> Job"))
    (out / "labeling.html").write_text(html, encoding="utf-8")

    total = sum(sizes)
    print(f"\nPool: {total} cặp (TB {total / len(sizes):.1f} job/CV, min {min(sizes)}, max {max(sizes)}); "
          f"ước tính ~{total * 0.5:.0f}-{total:.0f} phút nếu mỗi cặp 30-60 giây.")
    print(f"Đã lưu: {out / 'labeling.html'}\n        {out / 'label_pool.json'} (GIỮ KÍN tới khi gán xong)")


if __name__ == "__main__":
    main()
