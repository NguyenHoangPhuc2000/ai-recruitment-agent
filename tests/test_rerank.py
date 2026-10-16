"""
test_rerank.py — điểm rerank của Agent (agent/rerank.combine) xếp giống eval_rerank.rank_ids, không cần model/DB.
"""

import numpy as np

from agent.rerank import WEIGHTS, combine, zscore


def test_combine_matches_eval_ranking():
    skill = np.array([0.2, 0.9, 0.5, 0.5, 0.1])
    exp = np.array([1.0, 0.0, 0.5, 1.0, 0.8])
    hybrid = np.arange(5, 0, -1, dtype=float)  # job đã sắp theo hybrid_score
    score = combine({"hybrid": hybrid, "skill": skill, "exp": exp})
    # eval_rerank.cv_matrix: z-score từng yếu tố rồi cộng theo trọng số
    ref = WEIGHTS["hybrid"] * zscore(hybrid) + WEIGHTS["skill"] * zscore(skill) + WEIGHTS["exp"] * zscore(exp)
    assert np.allclose(score, ref)
    assert list(np.argsort(-score, kind="stable"))[0] == 1  # độ phủ kỹ năng cao kéo job #2 lên đầu
