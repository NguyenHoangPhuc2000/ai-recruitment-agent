"""
eval_human_rating.py
---------------------
Người chấm tay GIẢI THÍCH và TƯ VẤN NGHỀ của agent (đề: Explainable AI) — số người đánh giá cho paper.

Dữ liệu: đúng text agent sinh bằng LLM lõi cv2job-core trong eval_core_llm (results/core_llm/rows_cv2job-core.jsonl):
20 CV (chọn ngẫu nhiên, seed cố định, trong 24 CV Resume.csv) x top-5 job = 100 giải thích + 20 tư vấn nghề.
Người chấm KHÔNG thấy nguồn (LLM hay câu mẫu dự phòng); thứ tự CV xáo trộn.

Thang chấm (1 = kém, 2 = tạm, 3 = tốt):
  giải thích : dung = đúng với CV + JD (kỹ năng "có" thật có trong CV, "thiếu" thật là JD cần mà CV không có)
               ich   = giúp ứng viên hiểu vì sao hợp / chưa hợp
               bia   = có nói điều không có trong CV / JD (có / không)
  tư vấn     : dung = phù hợp với CV và các job được gợi ý
               ich   = cụ thể, làm theo được (kỹ năng nên học, bước tiếp theo)
               bia   = như trên

CHẠY (từ src/, không cần DB / Ollama):
  python -m agent.Eval.eval_human_rating --make                 # -> results/human_rating/rating.html (mở bằng trình duyệt)
  python -m agent.Eval.eval_human_rating --score ratings_A.csv [ratings_B.csv ...]
      nhiều người chấm -> trung bình theo mục + độ đồng thuận (tỉ lệ trùng, weighted kappa 2 người đầu)
ĐẦU RA: results/human_rating/{rating.html, items.json, human_rating.md, human_rating.json}
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

_HERE = Path(__file__).resolve().parent
OUT = _HERE / "results" / "human_rating"
ROWS = _HERE / "results" / "core_llm" / "rows_cv2job-core.jsonl"
N_CV, SEED = 20, 20261015


def make_items(rows_path: Path = ROWS) -> List[Dict]:
    from agent.Eval.eval_explain import load_pairs

    pairs = {p["cv"]["cv_id"]: p for p in load_pairs()}
    rows = [r for r in map(json.loads, rows_path.open(encoding="utf-8"))]
    cv_ids = sorted({r["cv_id"] for r in rows})
    rng = random.Random(SEED)
    pick = rng.sample(cv_ids, N_CV)
    items = []
    for cid in pick:
        p = pairs[cid]
        cv = p["cv"]["parsed"]
        jobs = {j["job_id"]: j for j in p["jobs"]}
        cv_view = {"title": cv.get("title") or "", "years": cv.get("years_experience"), "education": cv.get("education") or "",
                   "skills": cv.get("skills") or [], "text": p["cv"]["text"][:3000]}
        group = {"cv_id": cid, "cv": cv_view, "explain": [], "career": None}
        for r in rows:
            if r["cv_id"] != cid:
                continue
            if r["task"] == "explain":
                j = jobs[r["job_id"]]
                group["explain"].append({"id": f"ex:{cid}:{r['job_id']}", "job_title": j.get("title", ""),
                                         "company": j.get("company") or "", "level": j.get("experience") or "",
                                         "jd": (j.get("description") or "")[:2500], "job_skills": r["job_skills"],
                                         "text": r["text"], "source": "llm" if r["ok"] else "template"})
            else:
                group["career"] = {"id": f"ca:{cid}", "jobs": [jobs[j]["title"] for j in jobs], "text": r["text"],
                                   "source": "llm" if r["ok"] else "template"}
        items.append(group)
    return items


_HTML = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chấm giải thích CV2Job</title><style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e3e2dc;--acc:#2f5d8a;--ok:#2e7d4f}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--fg:#ecebe6;--mut:#9b9a94;--card:#21211f;--line:#34332f;--acc:#7fb0e0;--ok:#6cc08f}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
main{max-width:1100px;margin:0 auto;padding:16px}
.cv{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:28px}
.item{border-top:1px solid var(--line);padding:12px 0}.item.done .q{opacity:.75}
details summary{cursor:pointer;color:var(--acc)} pre{white-space:pre-wrap;font:13px/1.45 ui-monospace,monospace;max-height:260px;overflow:auto;background:var(--bg);padding:8px;border-radius:6px}
.out{background:var(--bg);border-left:3px solid var(--acc);padding:8px 12px;margin:8px 0}
.q{display:flex;gap:18px;flex-wrap:wrap;margin-top:6px}.q label{white-space:nowrap}.mut{color:var(--mut);font-size:13px}
button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
input[type=text]{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
.tag{display:inline-block;font-size:12px;padding:1px 7px;border:1px solid var(--line);border-radius:10px;margin:2px}
</style></head><body>
<header><b>Chấm giải thích &amp; tư vấn nghề</b><span id="prog" class="mut"></span>
<label>Người chấm <input type="text" id="rater" size="10"></label>
<button id="dl">Tải CSV</button><span class="mut">Kết quả tự lưu trong trình duyệt này.</span></header>
<main><div class="cv mut" style="font-size:14px">
<b>Cách chấm</b> (1 = kém, 2 = tạm, 3 = tốt). <b>Đúng</b>: khớp với CV và JD — kỹ năng nói "đã có" thật có trong CV, "còn thiếu" thật là JD cần mà CV không thể hiện.
<b>Hữu ích</b>: giúp ứng viên hiểu vì sao hợp / chưa hợp, hoặc biết nên làm gì tiếp. <b>Bịa</b>: có nêu thông tin không có trong CV / JD.
Đọc CV một lần ở đầu mỗi nhóm; mở JD khi cần kiểm tra.</div><div id="app"></div></main>
<script>
const DATA=__DATA__, KEY="__KEY__";
let st={};try{st=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}prog()};
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const ids=[];
function q(id,kind){ids.push(id);const v=st[id]||{};const r=(k,lab)=>`<span>${lab}: `+[1,2,3].map(n=>`<label><input type="radio" name="${id}|${k}" value="${n}" ${v[k]==n?"checked":""}> ${n}</label>`).join(" ")+`</span>`;
 return `<div class="q">${r("dung","Đúng")}${r("ich","Hữu ích")}<span>Bịa: <label><input type="radio" name="${id}|bia" value="0" ${v.bia==="0"?"checked":""}> không</label> <label><input type="radio" name="${id}|bia" value="1" ${v.bia==="1"?"checked":""}> có</label></span>
 <input type="text" placeholder="ghi chú" name="${id}|note" value="${esc(v.note||"")}" size="30"></div>`}
let h="";DATA.forEach((g,gi)=>{const c=g.cv;
 h+=`<section class="cv"><h3>CV ${gi+1}/${DATA.length}: ${esc(c.title)} <span class="mut">· ${esc(c.years??"?")} năm · ${esc(c.education)}</span></h3>
 <div>${c.skills.map(s=>`<span class="tag">${esc(s)}</span>`).join("")}</div><details><summary>Toàn văn CV</summary><pre>${esc(c.text)}</pre></details>`;
 g.explain.forEach((e,i)=>{h+=`<div class="item" data-id="${e.id}"><b>Job ${i+1}: ${esc(e.job_title)}</b> <span class="mut">${esc(e.company)} · ${esc(e.level)}</span>
  <div class="mut">Yêu cầu agent trích từ JD: ${e.job_skills.map(esc).join(", ")}</div><details><summary>JD</summary><pre>${esc(e.jd)}</pre></details>
  <div class="out">${esc(e.text)}</div>${q(e.id)}</div>`});
 if(g.career){const ca=g.career;h+=`<div class="item" data-id="${ca.id}"><b>Tư vấn nghề cho CV này</b> <span class="mut">(dựa trên 5 job: ${ca.jobs.map(esc).join("; ")})</span>
  <div class="out">${esc(ca.text)}</div>${q(ca.id)}</div>`}
 h+=`</section>`});
document.getElementById("app").innerHTML=h;
document.getElementById("rater").value=st._rater||"";
document.getElementById("rater").oninput=e=>{st._rater=e.target.value;save()};
document.addEventListener("change",e=>{const [id,k]=(e.target.name||"").split("|");if(!k)return;(st[id]=st[id]||{})[k]=e.target.value;save()});
document.addEventListener("input",e=>{const [id,k]=(e.target.name||"").split("|");if(k!=="note")return;(st[id]=st[id]||{}).note=e.target.value;save()});
function done(id){const v=st[id]||{};return v.dung&&v.ich&&v.bia!==undefined}
function prog(){const n=ids.filter(done).length;document.getElementById("prog").textContent=`${n}/${ids.length} mục`;
 document.querySelectorAll(".item").forEach(d=>d.classList.toggle("done",!!done(d.dataset.id)))}
prog();
document.getElementById("dl").onclick=()=>{const rows=[["item_id","rater","dung","ich","bia","note"]];
 ids.forEach(id=>{const v=st[id]||{};rows.push([id,st._rater||"",v.dung||"",v.ich||"",v.bia??"",(v.note||"").replace(/"/g,'""')])});
 const csv=rows.map(r=>r.map(x=>`"${x}"`).join(",")).join("\\n");
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\\ufeff"+csv],{type:"text/csv"}));
 a.download=`ratings_${(st._rater||"rater").replace(/\\W+/g,"_")}.csv`;a.click()};
</script></body></html>"""


def make(rows_path: Path = ROWS) -> None:
    items = make_items(rows_path)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    page_items = [{**g, "explain": [{k: v for k, v in e.items() if k != "source"} for e in g["explain"]],
                   "career": {k: v for k, v in g["career"].items() if k != "source"} if g["career"] else None}
                  for g in items]  # người chấm không thấy nguồn
    data = json.dumps(page_items, ensure_ascii=False).replace("</", "<\\/")
    # khoá lưu theo thư mục: mã mục giống nhau giữa v1/v2/v3, chung khoá thì trang tự điền điểm bản cũ
    html = _HTML.replace("__KEY__", f"cv2job-human-rating-{OUT.name}").replace("__DATA__", data)
    (OUT / "rating.html").write_text(html, encoding="utf-8")
    n_ex = sum(len(g["explain"]) for g in items)
    print(f"{len(items)} CV, {n_ex} giải thích + {sum(1 for g in items if g['career'])} tư vấn -> {OUT / 'rating.html'}")


def read_ratings(path: Path) -> Dict[str, Dict]:
    out = {}
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        if r["dung"] and r["ich"] and r["bia"] != "":
            out[r["item_id"]] = {"dung": int(r["dung"]), "ich": int(r["ich"]), "bia": int(r["bia"]), "rater": r["rater"]}
    return out


def _ci(vals_by_cv: Dict[str, List[float]], n_boot: int = 2000) -> List[float]:
    ids, rng = list(vals_by_cv), np.random.default_rng(0)
    flat = lambda sel: [v for i in sel for v in vals_by_cv[ids[i]]]  # noqa: E731
    boots = [np.mean(flat(rng.choice(len(ids), len(ids)))) for _ in range(n_boot)]
    return [round(float(np.mean(flat(range(len(ids))))), 3), round(float(np.percentile(boots, 2.5)), 3),
            round(float(np.percentile(boots, 97.5)), 3)]


def weighted_kappa(a: List[int], b: List[int], k: int = 3) -> float:
    """Cohen's kappa trọng số bậc hai cho thang 1..k."""
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x - 1, y - 1] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / max(1, O.sum())
    return float(1 - (W * O).sum() / max(1e-9, (W * E).sum()))


def score(paths: List[Path], llm_judge: bool = False) -> None:
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    source = {e["id"]: e["source"] for g in items for e in g["explain"]}
    source.update({g["career"]["id"]: g["career"]["source"] for g in items if g["career"]})
    raters = [read_ratings(p) for p in paths]
    # trung bình giữa người chấm cho từng mục
    merged: Dict[str, Dict[str, float]] = {}
    for iid in source:
        got = [r[iid] for r in raters if iid in r]
        if got:
            merged[iid] = {k: float(np.mean([g[k] for g in got])) for k in ("dung", "ich", "bia")}
    names = [next(iter(r.values()))["rater"] if r else p.stem for r, p in zip(raters, paths)]
    res = {"n_raters": len(paths), "raters": names, "llm_judge": llm_judge, "n_items_rated": len(merged),
           "n_items": len(source), "by_task": {}}
    for task, pre in (("explain", "ex:"), ("career", "ca:")):
        rows = {k: v for k, v in merged.items() if k.startswith(pre)}
        by_cv: Dict[str, Dict[str, List[float]]] = {}
        for iid, v in rows.items():
            cid = iid.split(":")[1]
            for k, x in v.items():
                by_cv.setdefault(k, {}).setdefault(cid, []).append(x)
            by_cv.setdefault("good", {}).setdefault(cid, []).append(float(v["dung"] >= 2.5 and v["ich"] >= 2.5))
        res["by_task"][task] = {"n": len(rows), **{k: _ci(v) for k, v in by_cv.items()},
                                "llm_share": round(np.mean([source[i] == "llm" for i in rows]), 3) if rows else None}
    if len(raters) >= 2:
        common = sorted(set(raters[0]) & set(raters[1]))
        res["agreement"] = {k: {"exact": round(float(np.mean([raters[0][i][k] == raters[1][i][k] for i in common])), 3),
                                "kappa_w": round(weighted_kappa([raters[0][i][k] for i in common],
                                                                [raters[1][i][k] for i in common]), 3)}
                            for k in ("dung", "ich")} | {"n_common": len(common)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "human_rating.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    who = "giám khảo LLM (LLM-as-judge)" if llm_judge else "người chấm"
    md = [f"# {'LLM-as-judge' if llm_judge else 'Chấm tay'}: giải thích + tư vấn nghề (cv2job-core)\n",
          f"{res['n_raters']} {who}: {', '.join(names)}. "
          f"{res['n_items_rated']}/{res['n_items']} mục. Thang 1–3; bia = tỉ lệ mục có thông "
          "tin bịa; good = tỉ lệ mục đúng ≥ 2,5 và hữu ích ≥ 2,5 (trung bình người chấm). CI 95% bootstrap theo CV.\n",
          "| nhiệm vụ | n | đúng | hữu ích | bịa | good |", "|---|---|---|---|---|---|"]
    for t, v in res["by_task"].items():
        if v["n"]:
            f = lambda m: f"{v[m][0]:.2f} [{v[m][1]:.2f}; {v[m][2]:.2f}]"  # noqa: E731
            md.append(f"| {t} | {v['n']} | {f('dung')} | {f('ich')} | {f('bia')} | {f('good')} |")
    if "agreement" in res:
        a = res["agreement"]
        md.append(f"\nĐồng thuận {names[0]} vs {names[1]} ({a['n_common']} mục): đúng exact {a['dung']['exact']:.2f}, κw "
                  f"{a['dung']['kappa_w']:.2f}; hữu ích exact {a['ich']['exact']:.2f}, κw {a['ich']['kappa_w']:.2f}.")
    (OUT / "human_rating.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    from eval_tracking import log_eval

    log_eval("eval_human_rating", res, {"files": " ".join(p.name for p in paths)}, [OUT / "human_rating.md"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--rows", type=Path, default=ROWS, help="rows của eval_core_llm (vd rows_cv2job-core_v2.jsonl)")
    ap.add_argument("--out", type=Path, default=None, help="thư mục ra (mặc định results/human_rating)")
    ap.add_argument("--score", nargs="+", type=Path)
    ap.add_argument("--llm-judge", action="store_true", help="file chấm do LLM tạo (LLM-as-judge), không phải người")
    a = ap.parse_args()
    global OUT
    OUT = a.out or OUT
    if a.make:
        make(a.rows)
    if a.score:
        score(a.score, a.llm_judge)


if __name__ == "__main__":
    main()
