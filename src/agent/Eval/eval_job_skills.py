"""
eval_job_skills.py
-------------------
Skill Extraction P / R / F1 phía JOB: bước trích kỹ năng job của agent (explain.extract_job_skills + normalize_skills,
đúng thứ rank_jobs / giải thích dùng) so với nhãn gold trên 40 JD thật (20 LinkedIn + 10 itviec + 10 vietnamworks — 40
JD đầu của mẫu eval_job_metadata, seed cố định).

Nhãn (results/job_skills/gold_skills.jsonl): Claude gán, đọc nguyên văn JD đã cắt MAX_JOB_CHARS (đúng phần model thấy),
KHÔNG xem output model. Gold = thứ ứng viên phải CÓ: kỹ năng, công cụ, chứng chỉ, giấy phép, bằng cấp, ngoại ngữ ghi là
yêu cầu. Bỏ: mục "preferred / plus / ưu tiên / lợi thế", phẩm chất chung (trung thực, chủ động), thể lực, tuổi, giới tính,
số năm kinh nghiệm. Gold viết bằng cụm tiếng Anh (như prompt yêu cầu model). Lý do loại trừ ghi ở cột note.

So khớp 1-1 (tham lam theo độ giống giảm dần), một cặp (dự đoán, gold) khớp khi:
  exact : giống nhau sau chuẩn hoá (chữ thường, bỏ dấu câu, bỏ đuôi "skills/experience/...")
  soft  : exact, HOẶC cosine bge-m3 >= ngưỡng (mặc định 0,72 = MATCH_THRESHOLD agent dùng để so kỹ năng job với CV)
  P = khớp / số dự đoán, R = khớp / số gold, F1 micro (cộng dồn cả 40 JD) + macro (trung bình theo JD), CI 95% bootstrap JD.
Model chỉ trả tối đa 12 mục -> JD có > 12 gold không thể đạt R = 1 (báo kèm "R trần").

CHẠY (từ src/, cần Ollama; không cần Postgres):
  python -m agent.Eval.eval_job_skills [--models cv2job-core qwen2.5:3b qwen3:4b] [--thr 0.72]
ĐẦU RA: agent/Eval/results/job_skills/{pred_<model>.jsonl (cache), job_skills.md, job_skills.json}
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.explain import MATCH_THRESHOLD, extract_job_skills, normalize_skills, skills_label

OUT = Path(__file__).resolve().parent / "results" / "job_skills"
JDS = Path(__file__).resolve().parents[2] / "embeddings" / "Eval" / "results" / "job_metadata" / "jds.jsonl"
MAX_ITEMS = 12  # extract_job_skills cắt 12 mục


def norm(s: str) -> str:
    s = normalize_skills([s])[0].lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w+#/ ]", " ", s)).strip()


def predictions(jobs: Dict[str, Dict], model: str) -> Dict[str, List[str]]:
    path = OUT / f"pred_{skills_label(model).replace(':', '_').replace('@', '_')}.jsonl"
    cache = {d["job_id"]: d["skills"] for d in map(json.loads, path.open(encoding="utf-8"))} if path.exists() else {}
    with path.open("a", encoding="utf-8") as f:
        for i, (jid, j) in enumerate(jobs.items(), 1):
            if jid in cache:
                continue
            skills, _, sec = extract_job_skills(j, model)
            cache[jid] = normalize_skills(skills)
            f.write(json.dumps({"job_id": jid, "skills": cache[jid], "sec": round(sec, 2)}, ensure_ascii=False) + "\n")
            print(f"  [{model}] {i}/{len(jobs)} {sec:.1f}s", flush=True)
    return {k: normalize_skills(v) for k, v in cache.items()}  # cache cũ -> áp luật chuẩn hoá hiện tại


def match_count(pred: List[str], gold: List[str], enc, thr: float) -> Dict[str, int]:
    """Số cặp khớp 1-1: exact và soft (exact hoặc cosine >= thr)."""
    pn, gn = [norm(p) for p in pred], [norm(g) for g in gold]
    out = {"n_pred": len(pred), "n_gold": len(gold)}
    exact = np.array([[float(p == g) for g in gn] for p in pn]) if pred and gold else np.zeros((len(pred), len(gold)))
    sims = (enc(pred) @ enc(gold).T) if pred and gold else np.zeros((len(pred), len(gold)))
    for name, S in (("exact", exact), ("soft", np.maximum(exact * 2, np.where(sims >= thr, sims, 0)))):
        S, m = S.copy(), 0
        while S.size and S.max() > 0:  # tham lam: cặp giống nhất trước, mỗi mục dùng 1 lần
            i, j = np.unravel_index(S.argmax(), S.shape)
            S[i, :], S[:, j], m = 0, 0, m + 1
        out[name] = m
    return out


def prf(rows: List[Dict], key: str) -> Dict[str, float]:
    tp, npred, ngold = sum(r[key] for r in rows), sum(r["n_pred"] for r in rows), sum(r["n_gold"] for r in rows)
    p, r = tp / max(1, npred), tp / max(1, ngold)
    per = [(2 * x[key] / max(1, x["n_pred"] + x["n_gold"])) for x in rows]
    return {"p": p, "r": r, "f1": 2 * p * r / max(1e-9, p + r), "macro_f1": float(np.mean(per))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cv2job-core", "qwen2.5:3b", "qwen3:4b"])
    ap.add_argument("--thr", type=float, default=MATCH_THRESHOLD)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()

    gold = {d["job_id"]: d["gold"] for d in map(json.loads, (OUT / "gold_skills.jsonl").open(encoding="utf-8"))}
    jobs = {d["job_id"]: d for d in map(json.loads, JDS.open(encoding="utf-8")) if d["job_id"] in gold}
    assert len(jobs) == len(gold), "gold có job_id không nằm trong jds.jsonl"
    jobs = {k: jobs[k] for k in gold}
    preds = {m: predictions(jobs, m) for m in a.models}

    from embedding import get_model  # bge-m3 dùng chung với agent

    model, vec = get_model(), {}

    def enc(phrases: List[str]) -> np.ndarray:
        miss = [p for p in dict.fromkeys(phrases) if p not in vec]
        if miss:
            for p, v in zip(miss, model.encode(miss, normalize_embeddings=True, show_progress_bar=False)):
                vec[p] = v
        return np.array([vec[p] for p in phrases], dtype=np.float32)

    src = {jid: (j.get("source") or "linkedin") for jid, j in jobs.items()}
    r_ceiling = sum(min(MAX_ITEMS, len(g)) for g in gold.values()) / sum(len(g) for g in gold.values())
    table, per_job = [], {}
    rng = np.random.RandomState(42)
    ids = list(gold)
    boot = rng.randint(0, len(ids), size=(a.bootstrap, len(ids)))
    for m in a.models:
        rows = [{"job_id": jid, "source": src[jid], **match_count(preds[m][jid], gold[jid], enc, a.thr)} for jid in ids]
        per_job[m] = rows
        for key in ("exact", "soft"):
            for subset, rs in (("all", rows), ("linkedin", [r for r in rows if r["source"] == "linkedin"]),
                               ("vn", [r for r in rows if r["source"] != "linkedin"])):
                s = prf(rs, key)
                row = {"name": f"{m}/{key}/{subset}", "model": m, "match": key, "subset": subset, "n_jd": len(rs),
                       **{k: round(v, 3) for k, v in s.items()}}
                if subset == "all":
                    f1s = [prf([rows[i] for i in b], key)["f1"] for b in boot]
                    row["f1_ci"] = [round(float(x), 3) for x in np.percentile(f1s, [2.5, 97.5])]
                table.append(row)

    (OUT / "job_skills.json").write_text(json.dumps({"n_jd": len(ids), "thr": a.thr, "r_ceiling": round(r_ceiling, 3),
                                                     "table": table, "per_job": per_job}, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    md = ["# Skill Extraction P / R / F1 — kỹ năng JOB (40 JD thật, nhãn gold)\n",
          f"{len(ids)} JD (20 LinkedIn + 20 VN), {sum(len(g) for g in gold.values())} mục gold. Đầu ra = "
          "`extract_job_skills` + `normalize_skills` như agent. exact: trùng sau chuẩn hoá; soft: exact hoặc cosine "
          f"bge-m3 ≥ {a.thr}. Khớp 1-1. F1 micro (cộng dồn), macro = trung bình F1 từng JD; CI 95% bootstrap theo JD. "
          f"Model trả tối đa {MAX_ITEMS} mục -> R trần {r_ceiling:.3f}.\n",
          "| model | khớp | tập | n JD | P | R | **F1** | CI F1 | macro F1 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        ci = f"[{r['f1_ci'][0]:.2f}, {r['f1_ci'][1]:.2f}]" if "f1_ci" in r else ""
        md.append(f"| {r['model']} | {r['match']} | {r['subset']} | {r['n_jd']} | {r['p']:.3f} | {r['r']:.3f} | "
                  f"**{r['f1']:.3f}** | {ci} | {r['macro_f1']:.3f} |")
    (OUT / "job_skills.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    from eval_tracking import log_eval

    log_eval("eval_job_skills", {"table": table, "r_ceiling": r_ceiling}, vars(a),
             [OUT / "job_skills.md", OUT / "gold_skills.jsonl"])


if __name__ == "__main__":
    main()
