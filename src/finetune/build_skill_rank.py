"""Bộ chấm "cụm này là kiến thức / công cụ hay nhiệm vụ / phẩm chất" để xếp yêu cầu của tin (agent/explain.rank_missing):
hồi quy logistic trên vector bge-m3 của các cụm có nhãn người trong SkillSpan train (knowledge = 1, skill = 0).

  python -m finetune.build_skill_rank      -> src/agent/skill_rank.json   (encode ~4.300 cụm: khoảng 5 phút trên CPU)
"""
from __future__ import annotations

import json

import numpy as np

import agent.graph.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.explain import SKILL_RANK, SkillMatcher
from finetune.build_data_v2 import BENCH, bio_spans, detok


def load_phrases():
    out = []
    for r in map(json.loads, (BENCH / "skillspan" / "train.json").open(encoding="utf-8")):
        for tag, y in (("tags_knowledge", 1), ("tags_skill", 0)):
            out += [(" ".join(detok(s).split()), y) for s in bio_spans(r["tokens"], r[tag])]
    return [(s, y) for s, y in out if s]


def fit(X: np.ndarray, y) -> None:
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=1, max_iter=1000).fit(X, y)
    SKILL_RANK.write_text(json.dumps({"w": [round(float(v), 5) for v in m.coef_[0]], "b": round(float(m.intercept_[0]), 5)}),
                          encoding="utf-8")


def main() -> None:
    rows = load_phrases()
    uniq, matcher = sorted({s for s, _ in rows}, key=len), SkillMatcher()
    vec = {}
    for i in range(0, len(uniq), 64):
        vec.update(zip(uniq[i:i + 64], matcher._encode_raw(uniq[i:i + 64])))
        print(f"\r{len(vec)}/{len(uniq)}", end="", flush=True)
    fit(np.stack([vec[s] for s, _ in rows]), [y for _, y in rows])


if __name__ == "__main__":
    main()
