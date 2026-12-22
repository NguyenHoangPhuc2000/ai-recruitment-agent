"""
main.py
--------
Entrypoint CLI cho toàn bộ pipeline: setup database -> tải dữ liệu ->
làm sạch -> nạp vào PostgreSQL (kèm embedding) -> tìm kiếm thử.

Đây là bản gọi-qua-lại-module tương đương với việc chạy tuần tự các
cell trong notebook gốc, nhưng có thể chạy lại từng bước riêng lẻ
qua các flag dòng lệnh thay vì phải chạy lại toàn bộ notebook.

Cách dùng:
    python main.py setup-db          # tạo bảng job_postings (kèm fts_tokens cho hybrid)
    python main.py ingest            # tải + làm sạch + nạp dữ liệu
    python main.py ingest --limit 500   # nạp thử 500 bản ghi đầu
    python main.py build-index       # tạo ivfflat index sau khi đã nạp phần lớn dữ liệu
    python main.py search "python developer 3 years experience"     # mặc định = weighted
    python main.py search "python developer" --mode dense
    python main.py search "python developer" --mode rrf
    python main.py search "python developer" --mode compare   # so sánh cả 3 cách
    python main.py count             # đếm số bản ghi hiện có

GHI CHU VE LAZY IMPORT (quan trong, tranh sua nham):
    Cac module "nang" — search.py (keo theo embedding.py -> torch +
    sentence_transformers), data_loader.py, ingestion.py,
    preprocessing.py — KHONG duoc import o dau file nua, ma import
    BEN TRONG tung ham cmd_* tuong ung. Ly do: import torch/
    sentence_transformers lan dau co the mat vai chuc giay tren CPU,
    va truoc day main.py import CA 4 module nay NGAY LAP TUC cho MOI
    subcommand — nghia la chi chay `python main.py build-index` hay
    `python main.py count` (khong lien quan gi den model embedding)
    van phai cho torch import xong, wa trong nhu treo (khong co dong
    log nao trong luc cho). Debug bang cach them print truoc/sau moi
    import da xac nhan dung diem treo la dong `import search as
    search_module`. Gio moi cmd_* tu import dung thu no can, "count"
    va "build-index" (chi can `db`) se chay gan nhu ngay lap tuc.
"""

import argparse

import db


def cmd_setup_db(_args: argparse.Namespace) -> None:
    db.test_connection()
    db.create_job_postings_table()


def cmd_ingest(args: argparse.Namespace) -> None:
    # Lazy import: chi ingest moi can data_loader/ingestion/preprocessing
    # (va gian tiep torch qua preprocessing/embedding neu co dung).
    from data_loader import load_raw_job_postings
    from ingestion import insert_jobs_into_postgres_batches
    from preprocessing import add_combined_text_column, clean_job_postings

    raw_df = load_raw_job_postings()
    processed_df = clean_job_postings(raw_df)
    processed_df = add_combined_text_column(processed_df)
    insert_jobs_into_postgres_batches(
        processed_df,
        batch_size=args.batch_size,
        limit_records=args.limit,
    )


def cmd_build_index(_args: argparse.Namespace) -> None:
    # KHONG can search/torch o day - chi can db.py (thuan psycopg2/SQL).
    db.build_ivfflat_index_optimized()


def cmd_rebuild_fts(args: argparse.Namespace) -> None:
    # KHONG can search/torch o day - chi SQL.
    n = db.fts_dictionary_mismatch()
    print(f"Mau 200 dong: {n} dong fts_tokens lech dictionary 'simple'.")
    if n == 0 and not args.force:
        print("Khong can build lai (dung --force de ep).")
        return
    db.rebuild_fts_tokens()
    print(f"Sau khi build lai: {db.fts_dictionary_mismatch()} dong lech.")


def cmd_count(_args: argparse.Namespace) -> None:
    # KHONG can search/torch o day.
    db.count_job_postings()


def _print_dense_results(results: list[dict]) -> None:
    for job in results:
        print(
            f"Title: {job['title']}\n"
            f"Company: {job['company']}\n"
            f"Experience: {job['experience']}\n"
            f"Distance: {job['distance']:.4f}\n---"
        )


def _print_rrf_results(results: list[dict]) -> None:
    for job in results:
        print(
            f"Title: {job['title']}\n"
            f"Company: {job['company']}\n"
            f"Experience: {job['experience']}\n"
            f"RRF score: {job['rrf_score']:.5f}\n---"
        )


def _print_weighted_results(results: list[dict]) -> None:
    for job in results:
        print(
            f"Title: {job['title']}\n"
            f"Company: {job['company']}\n"
            f"Experience: {job['experience']}\n"
            f"Hybrid score: {job['hybrid_score']:.4f} "
            f"(in_semantic={job['in_semantic']}, in_keyword={job['in_keyword']})\n---"
        )


def cmd_search(args: argparse.Namespace) -> None:
    # Lazy import: day la subcommand DUY NHAT thuc su can search.py
    # (va gian tiep torch/sentence_transformers qua embedding.py) -
    # cho cho vao dung day, khong bat cac subcommand khac cho lay.
    from retrieval import search as search_module

    if args.mode == "dense":
        results = search_module.semantic_search_top_k(args.query, k=args.top_k)
        _print_dense_results(results)

    elif args.mode == "weighted":
        results = search_module.weighted_hybrid_search_top_k(args.query, k=args.top_k)
        _print_weighted_results(results)

    elif args.mode == "rrf":
        results = search_module.hybrid_search_top_k(args.query, k=args.top_k)
        _print_rrf_results(results)

    elif args.mode == "compare":
        print("=" * 60)
        print("1) DENSE-ONLY (semantic_search_top_k)")
        print("=" * 60)
        dense_results = search_module.semantic_search_top_k(args.query, k=args.top_k)
        _print_dense_results(dense_results)

        print()
        print("=" * 60)
        print("2) WEIGHTED HYBRID (Dense + Sparse, trọng số semantic/keyword)")
        print("=" * 60)
        weighted_results = search_module.weighted_hybrid_search_top_k(args.query, k=args.top_k)
        _print_weighted_results(weighted_results)

        print()
        print("=" * 60)
        print("3) RRF HYBRID (Dense + Sparse, Reciprocal Rank Fusion)")
        print("=" * 60)
        rrf_results = search_module.hybrid_search_top_k(args.query, k=args.top_k)
        _print_rrf_results(rrf_results)

        dense_ids = [r["job_id"] for r in dense_results]
        weighted_ids = [r["job_id"] for r in weighted_results]
        rrf_ids = [r["job_id"] for r in rrf_results]
        only_in_weighted = [jid for jid in weighted_ids if jid not in dense_ids]
        only_in_rrf = [jid for jid in rrf_ids if jid not in dense_ids]
        print(
            f"\n>>> Weighted hybrid có {len(only_in_weighted)} job KHÔNG nằm trong "
            f"Dense-only top-{args.top_k}: {only_in_weighted}"
        )
        print(
            f">>> RRF hybrid có {len(only_in_rrf)} job KHÔNG nằm trong "
            f"Dense-only top-{args.top_k}: {only_in_rrf}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CV/Job Search Pipeline (Dense + Hybrid)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_setup = subparsers.add_parser("setup-db", help="Kiểm tra kết nối và tạo bảng job_postings")
    p_setup.set_defaults(func=cmd_setup_db)

    p_ingest = subparsers.add_parser("ingest", help="Tải, làm sạch, và nạp dữ liệu vào PostgreSQL")
    p_ingest.add_argument("--batch-size", type=int, default=32)
    p_ingest.add_argument("--limit", type=int, default=None, help="Giới hạn số bản ghi (dùng để test nhanh)")
    p_ingest.set_defaults(func=cmd_ingest)

    p_index = subparsers.add_parser(
        "build-index",
        help="Tạo/tái tạo ivfflat index trên cột embedding (chạy sau khi đã nạp phần lớn dữ liệu)",
    )
    p_index.set_defaults(func=cmd_build_index)

    p_fts = subparsers.add_parser(
        "rebuild-fts", help="Build lại fts_tokens bằng dictionary 'simple' nếu đang lệch (vd dữ liệu cũ dùng 'english')")
    p_fts.add_argument("--force", action="store_true", help="Build lại kể cả khi không phát hiện lệch")
    p_fts.set_defaults(func=cmd_rebuild_fts)

    p_count = subparsers.add_parser("count", help="Đếm số bản ghi hiện có trong job_postings")
    p_count.set_defaults(func=cmd_count)

    p_search = subparsers.add_parser("search", help="Tìm kiếm top-K việc làm phù hợp")
    p_search.add_argument("query", type=str, help="Câu truy vấn (VD: mô tả CV/kỹ năng ứng viên)")
    p_search.add_argument("--top-k", type=int, default=None)
    p_search.add_argument(
        "--mode",
        choices=["dense", "weighted", "rrf", "compare"],
        default="weighted",
        help=(
            "dense = chỉ semantic/vector search; "
            "weighted = Hybrid kiểu trọng số semantic/keyword (mặc định, đúng theo notebook mới nhất); "
            "rrf = Hybrid kiểu Reciprocal Rank Fusion (lựa chọn thay thế); "
            "compare = chạy cả 3 và in kết quả song song để đối chiếu"
        ),
    )
    p_search.set_defaults(func=cmd_search)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
