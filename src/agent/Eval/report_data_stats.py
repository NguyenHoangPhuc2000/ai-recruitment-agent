"""
report_data_stats.py
---------------------
Số liệu + biểu đồ PNG cho báo cáo Task 2 mục 1.1 (nguồn dữ liệu), 1.3 (mất cân bằng), 1.4 (xử lý + trước/sau).

  1.1  bảng nguồn (số mẫu, định dạng, dung lượng) + tỉ lệ thiếu từng trường của job_postings
  1.3  nhãn fit 0/1/2; nguồn x ngôn ngữ corpus; ngành Resume.csv; số job phù hợp / CV so với corpus
  1.4  ngành CV: Resume.csv vs bộ đánh giá phân tầng vs tập SFT (tái lập đúng df.sample của build_sft_data, seed 7);
       judged@5 trước / sau gán nhãn bổ sung (bỏ / thêm ablation/fit_labels_supplement7.csv)

CHẠY (từ src/, cần Postgres): python -m agent.Eval.report_data_stats
ĐẦU RA: agent/Eval/results/data_stats/{data_stats.md, data_stats.json, *.png}
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import agent.nodes  # noqa: F401,E402  (sys.path cho embeddings/, parsers/)
from agent.Eval.eval_ablation import OUT as ABL, load_labels  # noqa: E402
from agent.Eval.tune_cv2job_weights import LAB, _HERE, read_labels  # noqa: E402

ROOT = _HERE.parents[2]
OUT = _HERE / "results" / "data_stats"
# palette tham chiếu dataviz (light): categorical slot 1-2, ramp xanh cho thang thứ bậc 0/1/2
BLUE, ORANGE, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"
RAMP = ["#86b6ef", "#2a78d6", "#104281"]
FIELDS = ["title", "company", "description", "location", "salary", "experience", "date_posted", "job_skills", "embedding"]


def mb(p: Path) -> str:
    return f"{p.stat().st_size / 1e6:.1f} MB" if p.exists() else "-"


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d6d5d0")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color="#ecebe7", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> str:
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)
    return name


def db_stats() -> dict:
    from db import get_db_connection

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT coalesce(source, 'linkedin'), coalesce(lang, 'en'), count(*) FROM job_postings GROUP BY 1, 2;")
            src = [{"source": s, "lang": lang, "n": n} for s, lang, n in cur.fetchall()]
            cur.execute("SELECT count(*) FROM job_postings_dup;")
            dup = cur.fetchone()[0]
            cur.execute("SELECT pg_size_pretty(pg_total_relation_size('job_postings'));")
            size = cur.fetchone()[0]
            # thiếu = NULL hoặc chuỗi rỗng (embedding / job_skills: NULL)
            sel = ", ".join(f"avg(({f} IS NULL OR {f}::text IN ('', '[]', 'null'))::int)" for f in FIELDS)
            cur.execute(f"SELECT {sel} FROM job_postings;")
            missing = dict(zip(FIELDS, (round(float(v), 4) for v in cur.fetchone())))
    finally:
        conn.close()
    return {"sources": src, "dup": dup, "size": size, "missing": missing}


def main():
    from parsers.cv_ocr.synth_cvs import RESUME_CSV

    OUT.mkdir(parents=True, exist_ok=True)
    db = db_stats()
    n_jobs = sum(r["n"] for r in db["sources"])
    labels = load_labels()
    sup7 = ABL / "fit_labels_supplement7.csv"
    before = {k: v for f in sorted(LAB.rglob("fit_labels*.csv")) if f != sup7 for k, v in read_labels(f).items()}
    cvs = [json.loads(line) for line in (_HERE / "cv2job_cvs.jsonl").open(encoding="utf-8")]
    eval_ids = {c for c, _ in labels}
    resume = pd.read_csv(RESUME_CSV).dropna(subset=["Resume_str", "Category"])
    sft = resume.sample(2000, replace=False, random_state=7)  # = build_sft_data.build_cv_parse(--n 2000 --seed 7)
    cat_all = resume["Category"].value_counts()
    cat_eval = Counter(c["category"] for c in cvs if c["cv_id"] in eval_ids)
    cat_sft = sft["Category"].value_counts()

    # ---------- 1.1 bảng nguồn ----------
    by_src = Counter()
    for r in db["sources"]:
        by_src[r["source"]] += r["n"]
    sft_dir, crawl = ROOT / "data" / "sft", ROOT / "data" / "crawl"
    nlines = lambda p: sum(1 for _ in p.open(encoding="utf-8")) if p.exists() else 0  # noqa: E731
    sources = [
        ["Online — dataset", "LinkedIn Job Postings (Kaggle)", f"{by_src['linkedin'] + db['dup']:,} → {by_src['linkedin']:,} sau gộp trùng",
         "CSV → PostgreSQL + pgvector / Qdrant", f"bảng job_postings {db['size']}"],
        ["Online — crawl", "VietnamWorks (API tìm việc công khai)", f"{by_src['vietnamworks']:,}", "JSONL → PostgreSQL + Qdrant",
         mb(crawl / "vietnamworks.jsonl")],
        ["Online — crawl", "ITviec (sitemap)", f"{by_src['itviec']:,}", "JSONL → PostgreSQL + Qdrant", mb(crawl / "itviec.jsonl")],
        ["Online — dataset", "Resume.csv (Kaggle)", f"{len(resume):,} CV, {resume['Category'].nunique()} ngành", "CSV",
         mb(Path(RESUME_CSV))],
        ["Offline — tự gán", "Nhãn fit CV–Job (0/1/2)", f"{len(labels):,} cặp, {len(eval_ids)} CV", "CSV (labeling.html)",
         f"{sum(f.stat().st_size for f in LAB.rglob('fit_labels*.csv')) / 1e3:.0f} kB"],
        ["Offline — tự gán", "Gold kỹ năng JD", f"{nlines(_HERE / 'results' / 'job_skills' / 'gold_skills.jsonl')} JD",
         "JSONL", mb(_HERE / "results" / "job_skills" / "gold_skills.jsonl")],
        ["Offline — tự tạo", "SFT cv_parse (train / val)",
         f"{nlines(sft_dir / 'cv_parse_train.jsonl'):,} / {nlines(sft_dir / 'cv_parse_val.jsonl')}", "JSONL (chat)",
         mb(sft_dir / "cv_parse_train.jsonl")],
        ["Offline — tự tạo", "SFT hr_tasks / job_skills",
         f"{nlines(sft_dir / 'hr_tasks.jsonl'):,} / {nlines(sft_dir / 'job_skills_jobs.jsonl'):,}", "JSONL (chat)",
         mb(sft_dir / "hr_tasks.jsonl")],
    ]

    # ---------- 1.3 số liệu ----------
    lab_cnt = Counter(labels.values())
    pos = Counter(c for (c, _), g in labels.items() if g >= 1)
    pos_strict = Counter(c for (c, _), g in labels.items() if g >= 2)
    lang_cnt = Counter()
    for r in db["sources"]:
        lang_cnt[r["lang"]] += r["n"]

    # ---------- biểu đồ ----------
    figs = []
    fig, ax = plt.subplots(figsize=(6, 3.4))
    names = ["0 · không phù hợp", "1 · phù hợp một phần", "2 · rất phù hợp"]
    vals = [lab_cnt[g] for g in (0, 1, 2)]
    ax.bar(names, vals, color=RAMP, width=0.55, edgecolor=SURFACE, linewidth=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 6, f"{v} ({v / sum(vals):.0%})", ha="center", color=INK, fontsize=9)
    ax.set_ylabel("số cặp CV–job")
    style(ax, f"Phân bố nhãn fit ({sum(vals):,} cặp, {len(eval_ids)} CV)")
    figs.append(save(fig, "1_label_distribution.png"))

    fig, ax = plt.subplots(figsize=(7, 2.9))
    order = sorted(by_src, key=by_src.get)
    for lang, color, off in (("en", BLUE, None), ("vi", ORANGE, "en")):
        w = [sum(r["n"] for r in db["sources"] if r["source"] == s and r["lang"] == lang) for s in order]
        left = [sum(r["n"] for r in db["sources"] if r["source"] == s and r["lang"] == off) for s in order] if off else 0
        ax.barh(order, w, left=left, color=color, height=0.5, edgecolor=SURFACE, linewidth=2, label=f"tiếng {'Anh' if lang == 'en' else 'Việt'}")
    for i, s in enumerate(order):
        ax.text(by_src[s] + n_jobs * 0.01, i, f"{by_src[s]:,} ({by_src[s] / n_jobs:.1%})", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, n_jobs * 1.18)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax, f"Corpus job theo nguồn × ngôn ngữ ({n_jobs:,} job sau gộp trùng)")
    figs.append(save(fig, "2_corpus_source_lang.png"))

    cats = list(cat_all.index)  # nhiều -> ít
    fig, axes = plt.subplots(1, 3, figsize=(11, 6.2), sharey=True)
    for ax, (title, s) in zip(axes, [("Resume.csv (gốc)", cat_all), ("SFT cv_parse (ngẫu nhiên)", cat_sft),
                                     ("Bộ đánh giá (phân tầng)", pd.Series(cat_eval))]):
        share = [100 * s.get(c, 0) / s.sum() for c in cats]
        ax.barh(cats[::-1], share[::-1], color=BLUE, height=0.65, edgecolor=SURFACE, linewidth=1)
        nz = [v for v in s.reindex(cats).fillna(0) if v > 0]
        style(ax, f"{title}\nn = {int(s.sum()):,} · max/min {max(nz) / min(nz):.1f}×")
        ax.title.set_fontsize(10)
        ax.set_xlabel("% mẫu", color=MUTED, fontsize=9)
    fig.suptitle("Phân bố ngành CV: trước vs sau lấy mẫu phân tầng", x=0.01, ha="left", fontsize=13, color=INK)
    figs.append(save(fig, "3_cv_category_before_after.png"))

    # judged@5 trước / sau gán nhãn bổ sung (top-5 đã lưu của B1 / B2 / V1)
    bm = {r["cv_id"]: [j["job_id"] for j in r["jobs"][:5]] for r in map(json.loads, (ABL / "bm25_runs.jsonl").open(encoding="utf-8"))}
    runs = {}
    for r in map(json.loads, (ABL / "runs.jsonl").open(encoding="utf-8")):
        if r["query"] == "rawtext":
            runs.setdefault(r["sw"], {})[r["cv_id"]] = [j["job_id"] for j in r["jobs"][:5]]
    tops = {"B1 BM25": bm, "B2 bge-m3": runs[1.0], "V1 hybrid": runs[0.9]}
    judged = {m: {tag: sum((c, j) in lab for c, js in t.items() for j in js) / sum(len(js) for js in t.values())
                  for tag, lab in (("trước", before), ("sau", labels))} for m, t in tops.items()}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    xs = range(len(tops))
    for k, (tag, color) in enumerate((("trước", BLUE), ("sau", ORANGE))):
        v = [judged[m][tag] for m in tops]
        ax.bar([x + (k - 0.5) * 0.34 for x in xs], v, width=0.32, color=color, edgecolor=SURFACE, linewidth=2,
               label=f"{tag} gán bổ sung ({len(before if tag == 'trước' else labels):,} nhãn)")
        for x, y in zip(xs, v):
            ax.text(x + (k - 0.5) * 0.34, y + 0.02, f"{y:.2f}", ha="center", color=INK, fontsize=9)
    ax.set_xticks(list(xs), list(tops))
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("judged@5")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    style(ax, "Tỉ lệ top-5 có nhãn: trước vs sau gán bổ sung")
    figs.append(save(fig, "4_judged_before_after.png"))

    # ---------- markdown ----------
    pct = lambda v, n: f"{v:,} ({v / n:.1%})"  # noqa: E731
    imb = lambda s: max(s) / min(s)  # noqa: E731
    md = ["# Số liệu dữ liệu — Task 2 mục 1.1 / 1.3 / 1.4\n",
          "## 1.1 Nguồn dữ liệu\n",
          pd.DataFrame(sources, columns=["Loại", "Nguồn", "Số mẫu", "Định dạng", "Dung lượng"]).to_markdown(index=False),
          "\nTrường của job_postings: " + ", ".join(f"`{f}`" for f in
                                                     ["job_id", "title", "company", "experience", "description", "location",
                                                      "salary", "date_posted", "url", "source", "lang", "job_skills", "embedding (1024)"]),
          "\n### Tỉ lệ thiếu từng trường (job_postings)\n",
          pd.DataFrame([{"trường": f, "thiếu": f"{v:.1%}"} for f, v in db["missing"].items()]).to_markdown(index=False),
          "\n## 1.3 Thống kê mô tả & mất cân bằng\n",
          f"![nhãn]({figs[0]})\n",
          f"- **Nhãn fit:** 0 = {pct(lab_cnt[0], len(labels))}, 1 = {pct(lab_cnt[1], len(labels))}, "
          f"2 = {pct(lab_cnt[2], len(labels))} → lớn nhất / nhỏ nhất = {imb(vals):.2f}×: **cân bằng** (do pooling top-K của nhiều hệ thống, "
          "không phải phân bố tự nhiên).",
          f"- **Job phù hợp / CV:** trung vị {int(pd.Series(pos).median())} job nhãn ≥ 1 và {int(pd.Series(pos_strict).median())} job nhãn 2 "
          f"trên {n_jobs:,} job → ≈ {pd.Series(pos).median() / n_jobs:.3%} corpus (cận dưới — chỉ đếm job đã nhãn). "
          "Mất cân bằng dương/âm cực đoan → dùng metric xếp hạng (P@K, nDCG, MRR), không dùng accuracy.",
          f"\n![nguồn]({figs[1]})\n",
          f"- **Nguồn:** LinkedIn {pct(by_src['linkedin'], n_jobs)}, VietnamWorks {pct(by_src['vietnamworks'], n_jobs)}, "
          f"ITviec {pct(by_src['itviec'], n_jobs)}.",
          f"- **Ngôn ngữ:** tiếng Anh {pct(lang_cnt['en'], n_jobs)}, tiếng Việt {pct(lang_cnt['vi'], n_jobs)}.",
          f"- **Ngành CV (Resume.csv):** {cat_all.index[0]} {cat_all.iloc[0]} CV vs {cat_all.index[-1]} {cat_all.iloc[-1]} CV "
          f"→ lệch {cat_all.iloc[0] / cat_all.iloc[-1]:.1f}×; {len(cat_all)} ngành.",
          "\n### Chia tập\n",
          pd.DataFrame([
              ["SFT cv_parse (Qwen2.5-3B QLoRA)", "1.800 train / 200 val", "test thật: 60 CV ảnh OCR (seed 42, tách khỏi seed 7 của train)"],
              ["Rerank đa yếu tố (trọng số)", f"leave-one-CV-out: {len(eval_ids) - 1} CV chọn trọng số / 1 CV chấm", f"{len(eval_ids)} vòng"],
              ["Retrieval (BM25, bge-m3, hybrid)", "không huấn luyện", f"toàn bộ {len(eval_ids)} CV là tập test"],
              ["Trích metadata JD", "jds.jsonl (dev)", "jds_holdout.jsonl (holdout)"],
          ], columns=["Thành phần", "Train / chọn tham số", "Test"]).to_markdown(index=False),
          "\nKhông chia 70/15/15 cho retrieval: chỉ 20 CV có nhãn, tách thêm tập val sẽ còn quá ít để đo; LOO dùng hết dữ liệu mà "
          "vẫn không chấm trên CV đã dùng để chọn trọng số.",
          "\n## 1.4 Xử lý mất cân bằng & kết quả trước / sau\n",
          pd.DataFrame([
              ["Ngành CV lệch", "Lấy mẫu phân tầng: 1 CV / ngành cho bộ đánh giá",
               f"max/min {cat_all.iloc[0] / cat_all.iloc[-1]:.1f}× → 1.0× ({len(cat_eval)}/{len(cat_all)} ngành)"],
              ["Ngôn ngữ / nguồn (94% LinkedIn tiếng Anh)", "Crawl thêm VietnamWorks + ITviec; lọc theo lang / market trong payload Qdrant",
               f"job VN 0 → {by_src['vietnamworks'] + by_src['itviec']:,} ({(by_src['vietnamworks'] + by_src['itviec']) / n_jobs:.1%})"],
              [f"Dương/âm cực đoan (≈ {pd.Series(pos).median() / n_jobs:.3%} job phù hợp / CV)", "Retrieval 2 tầng (hybrid → rerank); metric xếp hạng; "
               "phân loại cặp dùng AUC + ngưỡng LOCO, so với đoán lớp đa số", "matching acc 0,797 vs đa số 0,667 (AUC 0,818)"],
              ["Thiên lệch pooling khi gán nhãn", "Gán nhãn bổ sung mọi cặp chưa nhãn trong top-K của mọi hệ thống",
               f"judged@5 BM25 {judged['B1 BM25']['trước']:.2f} → {judged['B1 BM25']['sau']:.2f}"],
              ["CV OCR nhiễu (dữ liệu SFT)", "Data augmentation: chèn nhiễu OCR vào 50% mẫu (`ocr_noise`)",
               "Skill F1 60 CV ảnh thật 0,776 → 0,938 (base → fine-tune có augmentation; chưa tách riêng hiệu ứng augmentation)"],
              ["Nhãn 0/1/2", "Không cần (đã cân bằng, max/min " + f"{imb(vals):.2f}×)", "—"],
          ], columns=["Mất cân bằng", "Giải pháp", "Trước → sau"]).to_markdown(index=False),
          "\nSMOTE / focal loss / class weight không áp dụng: retrieval và rerank không huấn luyện bộ phân loại có hàm loss; "
          "phần có huấn luyện (SFT) là sinh văn bản JSON, không có lớp.",
          f"\nTập SFT lấy mẫu ngẫu nhiên nên **vẫn thừa hưởng lệch ngành** (max/min {cat_sft.max() / cat_sft.min():.1f}×) — "
          "chưa xử lý; nếu cần: lấy mẫu phân tầng theo ngành trong build_sft_data.",
          f"\n![ngành]({figs[2]})\n", f"![judged]({figs[3]})\n"]
    (OUT / "data_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "data_stats.json").write_text(json.dumps({
        "db": db, "labels": dict(lab_cnt), "n_labels_before": len(before), "pos_per_cv": dict(pos),
        "cat_resume": cat_all.to_dict(), "cat_sft": cat_sft.to_dict(), "cat_eval": dict(cat_eval), "judged": judged,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
