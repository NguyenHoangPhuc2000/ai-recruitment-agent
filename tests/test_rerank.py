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


def test_seniority_penalty_only_for_real_internships():
    from agent.rerank import seniority_penalty

    assert seniority_penalty("Marketing Intern", "Internship", 6) == (0.25, True)
    assert seniority_penalty("Marketing Intern", "Internship", 2) == (0.0, False)  # CV ít năm: không phạt
    assert seniority_penalty("Marketing Intern", "Internship", None) == (0.0, False)
    # chuỗi con "intern" không phải thực tập
    assert seniority_penalty("International Sales Manager", "Mid-Senior level", 8) == (0.0, False)
    assert seniority_penalty("Internal Auditor", "Associate", 8) == (0.0, False)


def test_generic_semantic_evidence_is_blocked():
    from agent.explain import _has_specific_evidence

    assert not _has_specific_evidence("Customer service")  # cụm hai từ trong danh sách chung
    assert not _has_specific_evidence("communication skills")
    assert not _has_specific_evidence("")
    assert _has_specific_evidence("Python development")
    assert _has_specific_evidence("negotiate pricing")
