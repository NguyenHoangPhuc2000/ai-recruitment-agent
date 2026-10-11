"""
make_label_sheet.py
--------------------
Tạo bộ nhãn "fit" thật (0/1/2) bằng POOLING MÙ cho khoảng 30 JD.

Quy trình
  1. Chọn N JD (mặc định 30) từ nửa TEST của vector_db_tuning.py (cùng seed / cùng split),
     chia đều theo ngành (round-robin) để không bị IT áp đảo.
  2. Với mỗi JD chạy các cấu hình: dense, hybrid_new (min-max 0,95/0,05), hybrid_old (1/(1+d)),
     bm25 và (tùy chọn) rerank. Lấy top-K (mặc định 10) mỗi cấu hình, gộp thành MỘT pool.
  3. Xáo thứ tự JD và CV trong pool, KHÔNG hiển thị tên cấu hình, thứ hạng, điểm số hay ngành của CV
     (ngành sẽ làm lộ weak label) -> người gán nhãn không thiên về cấu hình nào.
  4. Xuất:
        results/labeling/labeling.html   giao diện gán nhãn (mở bằng trình duyệt, tự lưu, xuất/nhập CSV)
        results/labeling/label_pool.json bản đồ bí mật: JD, pool, thứ hạng từng cấu hình (cho eval_fit_labels.py)

Thang điểm: 0 = không phù hợp | 1 = phù hợp một phần (đáng phỏng vấn nếu thiếu người) | 2 = phù hợp tốt.

CHẠY (từ src/embeddings/)
  python Eval/make_label_sheet.py --model bge-m3 --jd-source pg
  python Eval/make_label_sheet.py --model bge-m3 --jd-source pg --reranker BAAI/bge-reranker-v2-m3
  python Eval/make_label_sheet.py --n-jds 30 --pool-k 10 --jd-source csv --jd-csv jds.csv

Lưu ý: dùng cùng --seed / --max-jds-per-category / --jd-source với vector_db_tuning.py để split TEST khớp.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

_HERE = Path(__file__).resolve().parent
for p in (str(_HERE), str(_HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import embedding_benchmark as eb  # noqa: E402
import vector_db_tuning as vt  # noqa: E402

DEFAULT_LABEL_DIR = eb.DEFAULT_OUT_DIR / "labeling"

HTML_TEMPLATE = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>Gán nhãn fit JD-CV</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:light dark}
body{margin:0;font:14px/1.5 system-ui,sans-serif;display:flex;flex-direction:column;height:100vh}
header{padding:8px 14px;border-bottom:1px solid #8885;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header .grow{flex:1}
main{flex:1;display:grid;grid-template-columns:1fr 1fr;min-height:0}
section{overflow:auto;padding:12px 16px;border-right:1px solid #8885}
section h2{margin:0 0 6px;font-size:15px;position:sticky;top:0;background:Canvas;padding:4px 0}
pre{white-space:pre-wrap;word-break:break-word;font:13px/1.5 system-ui,sans-serif;margin:0}
footer{padding:10px 14px;border-top:1px solid #8885;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button{font:inherit;padding:6px 14px;border:1px solid #8888;border-radius:6px;cursor:pointer;background:ButtonFace;color:ButtonText}
button.sel{background:#2563eb;color:#fff;border-color:#2563eb}
.hint{opacity:.7;font-size:12px}
progress{width:160px}
</style></head><body>
<header>
  <b>__TITLE__</b><span id="prog"></span><progress id="bar" value="0" max="1"></progress>
  <span class="grow"></span>
  <button id="imp">Nhập CSV</button><button id="exp">Xuất CSV</button>
  <input type="file" id="file" accept=".csv" hidden>
</header>
<main>
  <section><h2 id="jdh">JD</h2><pre id="jd"></pre></section>
  <section><h2>CV (ứng viên)</h2><pre id="cv"></pre></section>
</main>
<footer>
  <button id="prev">&larr; Trước</button>
  <button class="lb" data-v="0">0 Không phù hợp</button>
  <button class="lb" data-v="1">1 Một phần</button>
  <button class="lb" data-v="2">2 Phù hợp tốt</button>
  <button id="next">Sau &rarr;</button>
  <button id="nu">Chưa gán kế tiếp (N)</button>
  <span class="hint">Phím: 0/1/2 gán và sang cặp kế, &larr;/&rarr; di chuyển, N = cặp chưa gán. Tự lưu trong trình duyệt; nhớ bấm Xuất CSV.</span>
</footer>
<script>
const DATA = __DATA__;
const KEY = "fitlabels:__RUNID__";
const pairs = [];
DATA.forEach((j, ji) => j.items.forEach((it, ii) => pairs.push({ji, ii})));
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
let pos = 0;
const $ = id => document.getElementById(id);
const keyOf = p => DATA[p.ji].jd_id + "\t" + DATA[p.ji].items[p.ii].cv_id;
function save() { try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {} }
function render() {
  const p = pairs[pos], j = DATA[p.ji], it = j.items[p.ii];
  $("jdh").textContent = "JD " + (p.ji + 1) + "/" + DATA.length + ": " + j.title;
  $("jd").textContent = j.text;
  $("cv").textContent = it.text;
  document.querySelectorAll("section").forEach(s => s.scrollTop = 0);
  const done = pairs.filter(q => labels[keyOf(q)] !== undefined).length;
  $("prog").textContent = "Cặp " + (pos + 1) + "/" + pairs.length + " | đã gán " + done;
  $("bar").max = pairs.length; $("bar").value = done;
  const cur = labels[keyOf(p)];
  document.querySelectorAll(".lb").forEach(b => b.classList.toggle("sel", String(cur) === b.dataset.v));
}
function go(d) { pos = Math.max(0, Math.min(pairs.length - 1, pos + d)); render(); }
function setLabel(v) { labels[keyOf(pairs[pos])] = v; save(); if (pos < pairs.length - 1) pos++; render(); }
function nextUnlabeled() {
  for (let k = 1; k <= pairs.length; k++) {
    const i = (pos + k) % pairs.length;
    if (labels[keyOf(pairs[i])] === undefined) { pos = i; render(); return; }
  }
  alert("Đã gán nhãn hết.");
}
document.querySelectorAll(".lb").forEach(b => b.onclick = () => setLabel(Number(b.dataset.v)));
$("prev").onclick = () => go(-1); $("next").onclick = () => go(1); $("nu").onclick = nextUnlabeled;
document.addEventListener("keydown", e => {
  if (e.key === "0" || e.key === "1" || e.key === "2") setLabel(Number(e.key));
  else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "ArrowRight") go(1);
  else if (e.key === "n" || e.key === "N") nextUnlabeled();
});
const esc = s => '"' + String(s).replace(/"/g, '""') + '"';
$("exp").onclick = () => {
  const rows = ["jd_id,cv_id,label"];
  pairs.forEach(p => {
    const v = labels[keyOf(p)];
    rows.push(esc(DATA[p.ji].jd_id) + "," + esc(DATA[p.ji].items[p.ii].cv_id) + "," + (v === undefined ? "" : v));
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\n")], {type: "text/csv"}));
  a.download = "fit_labels.csv"; a.click();
};
function parseCSV(t) {
  const rows = []; let r = [], f = "", q = false;
  for (let i = 0; i < t.length; i++) {
    const c = t[i];
    if (q) { if (c === '"') { if (t[i + 1] === '"') { f += '"'; i++; } else q = false; } else f += c; }
    else if (c === '"') q = true;
    else if (c === ",") { r.push(f); f = ""; }
    else if (c === "\n" || c === "\r") { if (c === "\r" && t[i + 1] === "\n") i++; r.push(f); f = ""; rows.push(r); r = []; }
    else f += c;
  }
  if (f !== "" || r.length) { r.push(f); rows.push(r); }
  return rows;
}
$("imp").onclick = () => $("file").click();
$("file").onchange = e => {
  const fl = e.target.files[0]; if (!fl) return;
  const rd = new FileReader();
  rd.onload = () => {
    let n = 0;
    parseCSV(String(rd.result).replace(/^\uFEFF/, "")).slice(1).forEach(r => {
      if (r.length >= 3 && ["0", "1", "2"].includes(r[2].trim())) { labels[r[0] + "\t" + r[1]] = Number(r[2]); n++; }
    });
    save(); render(); alert("Đã nhập " + n + " nhãn.");
  };
  rd.readAsText(fl, "utf-8");
};
render();
</script></body></html>
"""


def pick_jds(jd, candidates, n: int, seed: int) -> List[int]:
    """Round-robin theo ngành đầu tiên của JD để cân bằng ngành."""
    rng = random.Random(seed)
    by_cat: Dict[str, List[int]] = {}
    for i in candidates:
        by_cat.setdefault(sorted(jd.at[i, "cats"])[0], []).append(int(i))
    for v in by_cat.values():
        rng.shuffle(v)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    out: List[int] = []
    while len(out) < n and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(out) < n:
                out.append(by_cat[c].pop())
    return out


def main():
    ap = argparse.ArgumentParser(description="Tạo pool gán nhãn mù cho đánh giá fit JD-CV")
    ap.add_argument("--model", default="bge-m3", choices=list(eb.MODEL_REGISTRY))
    ap.add_argument("--cv-csv", default=str(eb.DEFAULT_CV_CSV))
    ap.add_argument("--jd-source", choices=["pg", "csv"], default="pg")
    ap.add_argument("--jd-csv", default=None)
    ap.add_argument("--max-jds-per-category", type=int, default=20)
    ap.add_argument("--split", choices=["test", "dev", "all"], default="test",
                    help="Lấy JD từ nửa nào của split trong vector_db_tuning.py (mặc định: test)")
    ap.add_argument("--n-jds", type=int, default=30)
    ap.add_argument("--pool-k", type=int, default=10, help="Lấy top-K của mỗi cấu hình đưa vào pool")
    ap.add_argument("--depth", type=int, default=50, help="Số thứ hạng lưu lại mỗi cấu hình trong label_pool.json")
    ap.add_argument("--sw", type=float, default=0.95, help="Trọng số semantic của hybrid_new")
    ap.add_argument("--old-sw", type=float, default=0.8, help="Trọng số semantic của hybrid_old (1/(1+d))")
    ap.add_argument("--pool-size", type=int, default=100, help="candidate pool của công thức app")
    ap.add_argument("--reranker", default=None, help="vd BAAI/bge-reranker-v2-m3 (thêm cấu hình 'rerank')")
    ap.add_argument("--rerank-top", type=int, default=50)
    ap.add_argument("--max-cv-chars", type=int, default=8000, help="Cắt CV hiển thị trong giao diện")
    ap.add_argument("--chunk-words", type=int, default=200)
    ap.add_argument("--chunk-stride", type=int, default=150)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(DEFAULT_LABEL_DIR))
    ap.add_argument("--cache-dir", default=str(eb.DEFAULT_CACHE_DIR))
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    if args.jd_source == "csv" and not args.jd_csv:
        ap.error("--jd-source csv cần --jd-csv")
    if args.depth < args.pool_k:
        ap.error("--depth phải >= --pool-k")

    # ---- dữ liệu: giống hệt vector_db_tuning.py để split khớp ------------------------
    cv = eb.load_cvs(Path(args.cv_csv), None, args.seed)
    jd = eb.load_jds(args.jd_source, Path(args.jd_csv) if args.jd_csv else None,
                     args.max_jds_per_category, args.seed)
    rel = eb.relevant_sets(jd, cv)
    keep = [i for i, r in enumerate(rel) if r]
    jd = jd.iloc[keep].reset_index(drop=True)
    cv_ids, n_docs = cv["ID"].tolist(), len(cv)
    dev, test = vt.split_idx(len(jd), args.seed)
    cand = {"test": test, "dev": dev, "all": np.arange(len(jd))}[args.split]
    picked = pick_jds(jd, cand, args.n_jds, args.seed)
    print(f"CV={n_docs} JD={len(jd)} -> chọn {len(picked)} JD từ split '{args.split}'")

    # ---- điểm số các cấu hình --------------------------------------------------------
    enc = eb.build_encoder(args.model, args.device, args.batch_size)
    cache_dir, use_cache = Path(args.cache_dir), not args.no_cache
    P, _ = eb.embed_corpus(enc, args.model, cv, "full", args.chunk_words, args.chunk_stride, cache_dir, use_cache)
    Q, _ = eb.embed_queries(enc, args.model, jd, cache_dir, use_cache)  # cùng khóa cache với tuning
    Qs = Q[picked]
    sub_text = jd["text"].iloc[picked].tolist()
    S_dense = Qs @ P.T
    S_bm25 = vt.bm25_scores(cv["Resume_str"].tolist(), sub_text)
    systems: Dict[str, np.ndarray] = {
        "dense": S_dense,
        "hybrid_new": vt.app_weighted_scores(S_dense, S_bm25, args.sw, round(1 - args.sw, 4), args.pool_size, "minmax"),
        "hybrid_old": vt.app_weighted_scores(S_dense, S_bm25, args.old_sw, round(1 - args.old_sw, 4), args.pool_size, "inv"),
        "bm25": S_bm25,
    }
    if args.reranker:
        import gc

        del enc
        gc.collect()
        from sentence_transformers import CrossEncoder

        ce = CrossEncoder(args.reranker, device=args.device, max_length=512)
        S_rr = np.full_like(S_dense, -1e9, dtype=np.float32)
        for r in range(len(picked)):
            print(f"    rerank {r + 1}/{len(picked)}", flush=True)
            top = np.argsort(-systems["hybrid_new"][r])[: args.rerank_top]
            pairs = [(sub_text[r][:2000], cv["Resume_str"].iloc[j][:2000]) for j in top]
            S_rr[r, top] = ce.predict(pairs, batch_size=max(1, min(args.batch_size, 8)), show_progress_bar=False)
        systems["rerank"] = S_rr

    # ---- pool + bản đồ bí mật -----------------------------------------------------------
    rng = random.Random(args.seed)
    cv_cat = dict(zip(cv["ID"], cv["Category"]))
    cv_text = dict(zip(cv["ID"], cv["Resume_str"]))
    pool_json, html_jds, sizes = [], [], []
    for r, ji in enumerate(picked):
        rankings = {name: [cv_ids[j] for j in np.argsort(-S[r])[: args.depth]] for name, S in systems.items()}
        pool = sorted({c for ranks in rankings.values() for c in ranks[: args.pool_k]})
        sizes.append(len(pool))
        cats = sorted(jd.at[ji, "cats"])
        pool_json.append({
            "jd_id": str(jd.at[ji, "job_id"]), "title": str(jd.at[ji, "title"]), "cats": cats,
            "rankings": rankings, "pool": pool,
            "weak_relevant": {c: cv_cat[c] in set(cats) for c in pool},
        })
        shuffled = pool[:]
        rng.shuffle(shuffled)
        html_jds.append({"jd_id": str(jd.at[ji, "job_id"]), "title": str(jd.at[ji, "title"]),
                         "text": str(jd.at[ji, "text"]),
                         "items": [{"cv_id": c, "text": cv_text[c][: args.max_cv_chars]} for c in shuffled]})
    rng.shuffle(html_jds)  # thứ tự JD cũng ngẫu nhiên

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = f"{args.model}-{args.seed}-{len(picked)}-{args.pool_k}"
    meta = {"model": args.model, "seed": args.seed, "split": args.split, "pool_k": args.pool_k,
            "depth": args.depth, "systems": list(systems), "sw": args.sw, "old_sw": args.old_sw,
            "pool_size": args.pool_size, "run_id": run_id}
    (out / "label_pool.json").write_text(
        json.dumps({"meta": meta, "jds": pool_json}, ensure_ascii=False, indent=1), encoding="utf-8")
    data = json.dumps(html_jds, ensure_ascii=False).replace("</", "<\\/")
    html = (HTML_TEMPLATE.replace("__DATA__", data).replace("__RUNID__", run_id)
            .replace("__TITLE__", "Gán nhãn fit JD-CV"))
    (out / "labeling.html").write_text(html, encoding="utf-8")

    total = sum(sizes)
    print(f"\nPool: {total} cặp (TB {np.mean(sizes):.1f} CV/JD, min {min(sizes)}, max {max(sizes)}); "
          f"cấu hình: {', '.join(systems)}")
    print(f"Ước tính ~{total * 0.5:.0f}-{total:.0f} phút nếu mỗi cặp 30-60 giây.")
    print(f"Đã lưu: {out / 'labeling.html'}\n        {out / 'label_pool.json'} (GIỮ KÍN cho tới khi gán xong)")
    print("Bước tiếp: mở labeling.html, gán nhãn, bấm 'Xuất CSV' -> chạy eval_fit_labels.py --labels fit_labels.csv")


if __name__ == "__main__":
    main()
