"""
debug_real_groups.py
----------------------
In chi tiết từng CV thật: ngành, file PDF, danh sách JD "relevant" theo
keyword (weak label), và top-K JD mà mỗi baseline (Lexical / Semantic)
xếp hạng cao nhất — để biết CỤ THỂ CV nào khớp JD nào, CV nào bị "mồ côi"
(không có JD relevant trong pool), và 2 baseline đang match kiểu gì.

Cách dùng:
    python debug_real_groups.py --cv-sample-size 10 --jd-pool-size 50
    python debug_real_groups.py --cv-sample-size 10 --jd-pool-size 50 --skip-semantic
    python debug_real_groups.py --cv-sample-size 10 --jd-pool-size 50 --top-k 5
"""

from __future__ import annotations

import argparse

import real_config as rconfig
from real_data_loader import load_real_cvs, load_real_jds, _is_relevant_by_category


def main():
    parser = argparse.ArgumentParser(description="Debug chi tiết CV <-> JD (real-data mode)")
    parser.add_argument("--cv-sample-size", type=int, default=10)
    parser.add_argument("--jd-pool-size", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=5, help="Số JD top-rank in ra cho mỗi baseline")
    parser.add_argument("--skip-semantic", action="store_true", help="Chỉ chạy Lexical để debug nhanh")
    parser.add_argument("--seed", type=int, default=rconfig.RANDOM_SEED)
    args = parser.parse_args()

    print(f"\n{'='*100}\nĐỌC DỮ LIỆU\n{'='*100}")
    cvs = load_real_cvs(sample_size=args.cv_sample_size, seed=args.seed)
    jds = load_real_jds(pool_size=args.jd_pool_size, seed=args.seed)

    # ---- Baseline 1: Lexical ----
    from baseline1_lexical import LexicalBaseline
    lexical = LexicalBaseline(method=rconfig.LEXICAL_METHOD, use_stop_words=True)

    # ---- Baseline 2: Semantic (optional, chậm hơn) ----
    semantic = None
    if not args.skip_semantic:
        from baseline2_semantic import SemanticBaseline
        semantic = SemanticBaseline(
            device=rconfig.SEMANTIC_DEVICE,
            batch_size=rconfig.SEMANTIC_BATCH_SIZE,
        )
        if rconfig.SEMANTIC_MAX_SEQ_LENGTH:
            semantic.model.max_seq_length = rconfig.SEMANTIC_MAX_SEQ_LENGTH

    print(f"\n{'='*100}\nCHI TIẾT TỪNG CV\n{'='*100}")

    for cv in cvs:
        print(f"\n{'-'*100}")
        print(f"CV: {cv.pdf_path.name}   |   Ngành (thư mục): {cv.category}")
        print(f"Trích đoạn CV (200 ký tự đầu): {cv.text[:200].strip()}...")

        # JD relevant theo keyword (ground-truth weak label)
        relevant_jds = [jd for jd in jds if _is_relevant_by_category(jd.title, cv.category)]
        print(f"\n  >> JD 'relevant' theo keyword ngành ({len(relevant_jds)}/{len(jds)} trong pool):")
        if relevant_jds:
            for jd in relevant_jds:
                print(f"       [job_id={jd.job_id}] {jd.title}")
        else:
            print(f"       (KHÔNG có JD nào relevant trong pool -> Recall/HitRate của CV này luôn = 0)")
            print(f"       Keywords đang dùng cho ngành '{cv.category}': "
                  f"{rconfig.CATEGORY_KEYWORDS.get(cv.category, [])}")

        # ---- Xếp hạng Lexical (BM25/TF-IDF) ----
        scored_lexical = lexical.rank_group_with_scores(cv.text, jds)
        print(f"\n  >> Top-{args.top_k} JD theo Lexical ({rconfig.LEXICAL_METHOD.upper()}):")
        for jd, score in scored_lexical[: args.top_k]:
            mark = "✓ relevant" if _is_relevant_by_category(jd.title, cv.category) else ""
            print(f"       score={score:.4f}  [job_id={jd.job_id}] {jd.title}   {mark}")

        # ---- Xếp hạng Semantic (BGE-M3) ----
        if semantic is not None:
            scored_semantic = semantic.rank_group_with_scores(cv.text, jds)
            print(f"\n  >> Top-{args.top_k} JD theo Semantic (BGE-M3):")
            for jd, score in scored_semantic[: args.top_k]:
                mark = "✓ relevant" if _is_relevant_by_category(jd.title, cv.category) else ""
                print(f"       cos_sim={score:.4f}  [job_id={jd.job_id}] {jd.title}   {mark}")

    print(f"\n{'='*100}\nHẾT\n{'='*100}")


if __name__ == "__main__":
    main()
