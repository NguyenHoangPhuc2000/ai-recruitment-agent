"""
debug_search.py
-----------------
Script debug DOC LAP (khong dung agent/nodes.py) de tim nguyen nhan
Precision@K/Recall@K = 0.0000 trong eval cua workflow.py.

Cach dung:
    cd src/embeddings
    python debug_search.py <job_id>

Neu khong truyen job_id, script tu lay 1 job ngau nhien tu DB.

Script lam 3 viec:
1. Lay dung description that cua 1 job tu DB (chinh xac giong logic
   workflow.py::_sample_jobs()).
2. Chay semantic_search_top_k() TRUC TIEP voi chinh description do lam
   query (KHONG di qua jd_parser.py) -> xem self-retrieval co hoat dong
   o muc THUAN SEMANTIC khong. Neu van khong tim lai duoc chinh no o
   day, loi nam o embedding/search, khong phai o JD parser.
3. Chay weighted_hybrid_search_top_k() voi CUNG description do -> so
   sanh voi (2) de xem hybrid co lam TOT HON hay TE HON semantic thuan.
4. Mo rong k len 20/50 de kiem tra job goc co nam "gan dung" (rank 6-50)
   hay hoan toan khong lien quan (goi y bug nghiem trong hon).
"""

import sys

from db import get_db_connection
from search import semantic_search_top_k, weighted_hybrid_search_top_k


def get_job_by_id(job_id: str):
    conn = get_db_connection()
    if not conn:
        print("Khong ket noi duoc DB.")
        return None
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT job_id, title, company, description FROM job_postings WHERE job_id = %s;",
            (job_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return {"job_id": row[0], "title": row[1], "company": row[2], "description": row[3]}
    finally:
        cur.close()
        conn.close()


def get_random_job():
    conn = get_db_connection()
    if not conn:
        print("Khong ket noi duoc DB.")
        return None
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT job_id, title, company, description
            FROM job_postings
            WHERE description IS NOT NULL AND description <> ''
            ORDER BY random()
            LIMIT 1;
            """
        )
        row = cur.fetchone()
        if not row:
            return None
        return {"job_id": row[0], "title": row[1], "company": row[2], "description": row[3]}
    finally:
        cur.close()
        conn.close()


def print_results(label, results, target_job_id, score_key):
    print(f"\n--- {label} (k={len(results)}) ---")
    if not results:
        print("  (KHONG CO KET QUA NAO - ham search tra ve rong)")
        return
    found_rank = None
    for i, r in enumerate(results, start=1):
        marker = ""
        if r.get("job_id") == target_job_id:
            marker = "  <-- CHINH LA JOB GOC (target)"
            found_rank = i
        score = r.get(score_key, "N/A")
        title = (r.get("title") or "")[:60]
        print(f"  #{i:>2} job_id={str(r.get('job_id')):<15} score={str(score):<20} title={title!r}{marker}")
    if found_rank:
        print(f"  => Tim thay job goc o RANK {found_rank}/{len(results)}")
    else:
        print(f"  => KHONG tim thay job goc trong top-{len(results)}")


def main():
    if len(sys.argv) > 1:
        job = get_job_by_id(sys.argv[1])
        if not job:
            print(f"Khong tim thay job_id={sys.argv[1]!r} trong DB.")
            return
    else:
        job = get_random_job()
        if not job:
            print("Khong lay duoc job nao tu DB (DB rong hoac loi ket noi).")
            return

    target_job_id = job["job_id"]
    description = job["description"]

    print("=" * 78)
    print("JOB DUNG LAM QUERY (chinh no la dap an dung / target)")
    print("=" * 78)
    print(f"job_id : {target_job_id}")
    print(f"title  : {job['title']}")
    print(f"company: {job['company']}")
    print(f"description (500 ky tu dau):\n{description[:500]}")
    print(f"\n(Do dai description day du: {len(description)} ky tu)")

    # --- 1. Semantic thuan, k nho (5) ---
    sem_results_k5 = semantic_search_top_k(description, k=5)
    print_results("SEMANTIC SEARCH (thuan, khong keyword)", sem_results_k5, target_job_id, "distance")

    # --- 2. Hybrid, k nho (5) - dung cach nodes.py dang goi ---
    hybrid_results_k5 = weighted_hybrid_search_top_k(description, k=5)
    print_results("HYBRID SEARCH (weighted, giong nodes.py)", hybrid_results_k5, target_job_id, "hybrid_score")

    # --- 3. Mo rong k len 50 de xem job goc co "gan dung" khong ---
    sem_results_k50 = semantic_search_top_k(description, k=50)
    print_results("SEMANTIC SEARCH (mo rong k=50)", sem_results_k50, target_job_id, "distance")

    hybrid_results_k50 = weighted_hybrid_search_top_k(description, k=50)
    print_results("HYBRID SEARCH (mo rong k=50)", hybrid_results_k50, target_job_id, "hybrid_score")

    print("\n" + "=" * 78)
    print("KET LUAN NHANH:")
    print("=" * 78)
    sem_ids_50 = [r.get("job_id") for r in sem_results_k50]
    hybrid_ids_50 = [r.get("job_id") for r in hybrid_results_k50]
    if target_job_id in sem_ids_50[:5] or target_job_id in hybrid_ids_50[:5]:
        print("-> Job goc CO trong top-5 o it nhat 1 phuong phap. Kiem tra lai")
        print("   logic tinh Precision/Recall trong metrics.py hoac cach")
        print("   workflow.py doc ket qua tu state - co the loi nam o CHO KHAC,")
        print("   khong phai o search.py.")
    elif target_job_id in sem_ids_50 or target_job_id in hybrid_ids_50:
        print("-> Job goc CO xuat hien nhung o rank > 5 (xem RANK o tren).")
        print("   => Search co hoat dong nhung DO CHINH XAC THAP, hoac k=5")
        print("      qua nho so voi so luong ban ghi trong DB.")
    else:
        print("-> Job goc KHONG xuat hien ca trong top-50 cua CA HAI phuong")
        print("   phap. Day la dau hieu nghiem trong hon binh thuong:")
        print("   - Kiem tra embedding cua chinh job nay co bi NULL/hong khong")
        print("     (VD: job duoc insert truoc khi doi sang BGE-M3, embedding")
        print("     cu con sot lai tu model khac / khong normalize).")
        print("   - Kiem tra fts_tokens cua job nay co bi NULL khong (job insert")
        print("     truoc khi co trigger/backfill fts_tokens).")


if __name__ == "__main__":
    main()
