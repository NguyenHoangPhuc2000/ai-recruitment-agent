"""
tune_sentence_match.py
-----------------------
Xuất các mục "còn thiếu" (rows eval_core_llm) kèm câu CV gần nghĩa nhất + cosine, sắp theo cosine giảm dần, để chấm tay /
nhờ LLM chấm "câu này có chứng minh kỹ năng không" rồi chọn explain.SENT_THRESHOLD. Cũng đo thời gian encode thêm.

CHẠY (từ src/, cần bge-m3):  python -m agent.Eval.tune_sentence_match [--rows rows.jsonl] [--min 0.60]
ĐẦU RA: results/core_llm/sentence_match_candidates.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.Eval.eval_explain import load_pairs
from agent.explain import SkillMatcher, cv_sentences

OUT = Path(__file__).resolve().parent / "results" / "core_llm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=OUT / "rows_cv2job-core_v3.jsonl")
    ap.add_argument("--min", type=float, default=0.60)
    a = ap.parse_args()
    rows = [r for r in map(json.loads, a.rows.open(encoding="utf-8")) if r["task"] == "explain"]
    pairs = {p["cv"]["cv_id"]: p for p in load_pairs()}
    m, out, enc_s = SkillMatcher(), [], 0.0
    for cv_id in dict.fromkeys(r["cv_id"] for r in rows):
        sents = cv_sentences(pairs[cv_id]["cv"]["text"])
        miss = list(dict.fromkeys(s for r in rows if r["cv_id"] == cv_id for s in r.get("missing_skills") or []))
        if not (sents and miss):
            continue
        t0 = time.perf_counter()
        v = m.encode(sents + miss)
        enc_s += time.perf_counter() - t0
        sims = v[len(sents):] @ v[:len(sents)].T
        for i, s in enumerate(miss):
            j = int(sims[i].argmax())
            if sims[i, j] >= a.min:
                out.append({"cv_id": cv_id, "skill": s, "cos": round(float(sims[i, j]), 3), "sentence": sents[j]})
    out.sort(key=lambda d: -d["cos"])
    (OUT / "sentence_match_candidates.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(out)} ứng viên >= {a.min}; encode tổng {enc_s:.1f}s")
    for d in out[:40]:
        print(d["cos"], "|", d["skill"], "<-", d["sentence"][:90])


if __name__ == "__main__":
    main()
