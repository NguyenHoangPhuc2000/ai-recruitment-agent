"""
tune_skill_match.py
--------------------
Chọn NGƯỠNG so khớp kỹ năng (cosine bge-m3 trong agent/explain.SkillMatcher, đang 0,72) và thử BỘ LỌC mục không
phải kỹ năng ("5 years experience", "High work ethic") bằng NHÃN FIT THẬT — thông qua chất lượng rerank:
độ phủ kỹ năng là một yếu tố của rerank R2/R3, nên ngưỡng tốt hơn -> xếp hạng tốt hơn.

Offline: kỹ năng job lấy từ cache (data/cache/job_skills.jsonl / DB), cross-encoder + ứng viên từ
labeling_cv2job/rerank/features.jsonl + weights/runs.jsonl. Trọng số rerank CỐ ĐỊNH như trong Agent
(R3: ce 0,5 / skill 1 / exp 0,5; R2: hybrid 1 / skill 1 / exp 0,5), số năm KN tính bằng code.

CHẠY (từ src/):  python -m agent.Eval.tune_skill_match
ĐẦU RA: labeling_cv2job/rerank/skill_match.{json,md}
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import agent.nodes  # noqa: F401
from agent.Eval.eval_rerank import LAB, K, _z, cv_years, load_candidates, load_features, metrics, read_labels
from agent.explain import DEFAULT_MODEL, SkillMatcher, _load_cache, cv_phrases, filter_requirements
from agent.rerank import exp_fit

THRESHOLDS = [0.65, 0.70, 0.72, 0.75, 0.78, 0.80, 0.85, 9.0]  # 9.0 = chỉ khớp nguyên văn


def main():
    ap = argparse.ArgumentParser(description="Chọn ngưỡng so khớp kỹ năng bằng nhãn fit thật")
    ap.add_argument("--labels", nargs="+", default=[str(LAB / "fit_labels.csv"),
                                                    str(LAB / "weights" / "fit_labels_supplement.csv"),
                                                    str(LAB / "rerank" / "fit_labels_rerank.csv")])
    a = ap.parse_args()
    labels = read_labels(a.labels)
    cands, feats = load_candidates(), load_features()
    cache = _load_cache()
    jskills = {(cid, j["job_id"]): cache.get(f"{DEFAULT_MODEL}|{j['job_id']}", [])
               for cid, c in cands.items() for j in c["jobs"]}

    matcher = SkillMatcher()
    phrases = sorted({p for c in cands.values() for p in cv_phrases(c["cv"]["parsed"])} |
                     {s for v in jskills.values() for s in v})
    emb = dict(zip(phrases, matcher.encode(phrases)))

    rows, examples = [], {}
    for filt in (False, True):
        for th in THRESHOLDS:
            matcher.threshold = th
            per = {"R2": [], "R3": []}
            n_match, n_req = [], []
            for cid, c in cands.items():
                cvp, text = cv_phrases(c["cv"]["parsed"]), c["cv"]["text"]
                cov = []
                for j in c["jobs"]:
                    req = jskills[(cid, j["job_id"])]
                    req = filter_requirements(req) if filt else req
                    m = matcher.match(req, cvp, text, emb)
                    n = len(m["matched"]) + len(m["missing"])
                    cov.append(len(m["matched"]) / n if n else 0.5)
                    n_match.append(len(m["matched"]))
                    n_req.append(n)
                    if filt and th == 0.72 and any("christian" in s.lower() for s, _ in m["matched"]):
                        examples["0.72"] = m["matched"]
                    if filt and th == 0.80 and j["title"].startswith("Strategic Partnerships"):
                        examples["0.80 Strategic Partnerships"] = m["matched"]
                years = cv_years(c)
                f = {"hybrid": _z(np.arange(len(c["jobs"]), 0, -1, dtype=float)),
                     "ce": _z(np.array([feats.get((cid, j["job_id"]), {}).get("ce", 0.0) for j in c["jobs"]])),
                     "skill": _z(np.array(cov)),
                     "exp": _z(np.array([exp_fit(years, j.get("experience")) for j in c["jobs"]]))}
                for name, w in (("R2", {"hybrid": 1, "skill": 1, "exp": .5}), ("R3", {"ce": .5, "skill": 1, "exp": .5})):
                    score = sum(w[k] * f[k] for k in w)
                    ranked = [c["jobs"][i]["job_id"] for i in np.argsort(-score, kind="stable")[:K]]
                    per[name].append(metrics(ranked, cid, labels, 1))
            for name, ms in per.items():
                rows.append({"filter": filt, "threshold": "literal" if th > 1 else th, "rerank": name,
                             **{m: np.mean([x[m] for x in ms]) for m in ("p@5", "mrr", "ndcg@5", "judged@5")},
                             "matched/job": np.mean(n_match), "requirements/job": np.mean(n_req)})
    df = pd.DataFrame(rows)
    out = LAB / "rerank"
    df.to_json(out / "skill_match.json", orient="records", force_ascii=False, indent=1)
    md = ["# Ngưỡng so khớp kỹ năng (chọn qua chất lượng rerank, nhãn fit thật)\n"]
    for name, g in df.groupby("rerank"):
        md.append(f"\n## {name}\n\n" + g.drop(columns="rerank").round(3).to_markdown(index=False))
    md.append("\n\n## Ví dụ khớp\n\n" + "\n".join(f"- {k}: {v}" for k, v in examples.items()))
    (out / "skill_match.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print("\nVí dụ:", json.dumps(examples, ensure_ascii=False)[:800])


if __name__ == "__main__":
    main()
