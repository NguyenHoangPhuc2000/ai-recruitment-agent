"""
probe_rerank_evidence.py
-------------------------
Thử: cross-encoder (bge-reranker-v2-m3, đã có trong cache HF) chấm cặp (kỹ năng JD, từng dòng CV) có tách được các cặp
SkillMatcher báo "chưa thấy" NHẦM khỏi kỹ năng thật sự không có không? Dùng bộ false_missing_cases.json và kết quả
results/false_missing/false_missing.json (chạy eval_false_missing trước). Điểm của một kỹ năng = max trên các dòng CV.

Chỉ là phép thử trên bộ tổng hợp (cặp do LLM viết); KHÔNG nối vào agent.

CHẠY (từ src/):  python -m agent.Eval.probe_rerank_evidence
ĐẦU RA: results/false_missing/rerank_probe.{json,md}
"""

from __future__ import annotations

import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "false_missing"


def main():
    from sentence_transformers import CrossEncoder

    from agent.Eval.eval_false_missing import cv_text

    cases = json.loads((HERE / "false_missing_cases.json").read_text(encoding="utf-8"))
    rows = json.loads((OUT / "false_missing.json").read_text(encoding="utf-8"))["rows"]
    todo = [r for r in rows if not r["found"]]  # cặp có nhãn "có" bị báo chưa thấy + kỹ năng không có
    lines = {c["id"]: [ln for ln in cv_text(c).split("\n") if ln not in ("Experience", "Education")] for c in cases}
    pairs = [(r["skill"], ln) for r in todo for ln in lines[r["cv"]]]
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu", max_length=128)
    t0 = time.perf_counter()
    scores = iter(ce.predict(pairs, batch_size=32))
    sec = time.perf_counter() - t0
    for r in todo:
        best = max(((float(next(scores)), ln) for ln in lines[r["cv"]]))
        r["ce"], r["ce_line"] = round(best[0], 3), best[1]
        r["ce_right_line"] = (best[1] == r["line"]) if r["truth"] else None
    pos, neg = [r for r in todo if r["truth"]], [r for r in todo if not r["truth"]]
    sweep = []
    for th in sorted({r["ce"] for r in todo}, reverse=True):
        sweep.append({"threshold": th, "recovered": sum(r["ce"] >= th for r in pos), "false_present": sum(r["ce"] >= th for r in neg)})
    best_at = lambda k: max((s for s in sweep if s["false_present"] <= k), key=lambda s: s["recovered"], default=None)  # noqa: E731
    auc = sum((p["ce"] > n["ce"]) + 0.5 * (p["ce"] == n["ce"]) for p in pos for n in neg) / (len(pos) * len(neg))
    kinds = {k: {"n": len(xs), "median_ce": sorted(x["ce"] for x in xs)[len(xs) // 2]}
             for k in dict.fromkeys(r["kind"] for r in todo) for xs in [[r for r in todo if r["kind"] == k]]}
    d = {"model": "BAAI/bge-reranker-v2-m3", "n_missed_present": len(pos), "n_absent": len(neg), "n_pairs": len(pairs),
         "seconds": round(sec, 1), "seconds_per_cv": round(sec / len(cases), 1), "auc": round(auc, 3),
         "best_at_false_present": {k: best_at(k) for k in (0, 1, 3, 6)}, "by_kind": kinds,
         "right_line_rate": round(sum(bool(r["ce_right_line"]) for r in pos) / len(pos), 3), "rows": todo}
    (OUT / "rerank_probe.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# Thử cross-encoder chấm (kỹ năng JD, dòng CV)", "",
         f"{d['model']}, CPU. {len(pos)} cặp có trong CV đang bị báo \"chưa thấy\", {len(neg)} kỹ năng không có. "
         f"{len(pairs)} cặp chấm trong {d['seconds']} s ({d['seconds_per_cv']} s/CV).", "",
         f"- AUC tách \"có\" khỏi \"không có\": **{d['auc']}**",
         f"- Dòng điểm cao nhất đúng là dòng chứng minh: {d['right_line_rate']:.0%} số cặp \"có\"", "",
         "| Cho phép báo \"đã có\" nhầm tối đa | Ngưỡng | Cứu được | Báo \"đã có\" nhầm |", "|---|---|---|---|"]
    L += [f"| {k}/{len(neg)} | {s['threshold']} | {s['recovered']}/{len(pos)} | {s['false_present']} |" for k, s in d["best_at_false_present"].items() if s]
    L += ["", "| Kiểu | Số | Trung vị điểm |", "|---|---|---|"] + [f"| {k} | {v['n']} | {v['median_ce']} |" for k, v in kinds.items()]
    L += ["", "## Kỹ năng KHÔNG có được điểm cao nhất", "", "| Điểm | CV | Kỹ năng | Dòng CV |", "|---|---|---|---|"]
    L += [f"| {r['ce']} | {r['cv']} | {r['skill']} | {r['ce_line']} |" for r in sorted(neg, key=lambda r: -r["ce"])[:10]]
    L += ["", "## Cặp CÓ được điểm thấp nhất", "", "| Điểm | Kiểu | Kỹ năng | Dòng chứng minh |", "|---|---|---|---|"]
    L += [f"| {r['ce']} | {r['kind']} | {r['skill']} | {r['line']} |" for r in sorted(pos, key=lambda r: r["ce"])[:15]]
    (OUT / "rerank_probe.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
