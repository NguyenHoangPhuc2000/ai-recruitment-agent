"""
rerank.py
----------
Rerank đa yếu tố cho Agent CV -> Job (cấu hình R2_multifactor / R3_agent trong agent/Eval/eval_rerank.py):

    điểm = 1 · z(thứ hạng hybrid) + 2 · z(độ phủ kỹ năng) + 0 · z(khớp cấp độ)

  - thứ hạng hybrid: vị trí trong danh sách search (n .. 1), giống eval_rerank.cv_matrix
  - độ phủ kỹ năng : số yêu cầu của job mà CV đáp ứng / tổng (agent/explain.py: LLM lõi trích, bge-m3 so khớp)
  - khớp cấp độ    : số năm KN của CV so với Internship / Entry / Associate / Mid-Senior / Director / Executive;
                     vẫn tính và lưu (rerank_exp) nhưng trọng số 0
  z = chuẩn hoá z-score trong danh sách ứng viên của MỘT CV. Trọng số chọn leave-one-CV-out (20/20 fold cùng chọn).
  Không dùng cross-encoder: CE một mình không giúp (V2_ce nDCG@5 0,598 < hybrid 0,619) và tốn VRAM / thời gian.

Ablation (20 CV, 1028 nhãn fit, top-10 -> top-5, labeling_cv2job/ablation/ablation.md): P@5 0,92, nDCG@5 0,679
(cấu hình cũ CE 0,5 + kỹ năng 1 + cấp độ 0,5: 0,90 / 0,657).
"""

from __future__ import annotations

import re
from typing import Dict, Optional

import numpy as np

WEIGHTS = {"hybrid": 1.0, "skill": 2.0, "exp": 0.0}
# Khoảng số năm kinh nghiệm hợp lý cho từng cấp độ job (cột job_postings.experience, LinkedIn).
LEVEL_YEARS = {"internship": (0, 1), "entry level": (0, 2), "associate": (1, 5), "mid-senior level": (3, 15),
               "director": (8, 40), "executive": (10, 40)}


def exp_fit(years, level) -> float:
    """1 nếu số năm KN nằm trong khoảng của cấp độ job, giảm 0,2/năm khi lệch; 0,5 nếu không rõ."""
    rng = LEVEL_YEARS.get(str(level or "").strip().lower())
    try:
        y = float(years)
    except (TypeError, ValueError):
        return 0.5
    if not rng:
        return 0.5
    lo, hi = rng
    dist = lo - y if y < lo else (y - hi if y > hi else 0)
    return max(0.0, 1 - 0.2 * dist)


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


def combine(features: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Tổng có trọng số các yếu tố đã z-score; yếu tố thiếu (None) bị bỏ qua."""
    weights = weights or WEIGHTS
    total = np.zeros(len(next(iter(v for v in features.values() if v is not None))))
    for k, w in weights.items():
        if features.get(k) is not None:
            total += w * zscore(np.asarray(features[k], dtype=float))
    return total


# nguyên từ: chuỗi con "intern" bắt nhầm "International Sales Manager", "Internal Auditor"
_INTERN = re.compile(r"\bintern(?:ship)?s?\b", re.I)


def is_internship(job_title: str, job_experience: str = "") -> bool:
    """Job có phải internship không, dựa trên tiêu đề và cấp độ."""
    return bool(_INTERN.search(f"{job_title} {job_experience}"))


def seniority_penalty(job_title: str, job_experience: str, candidate_years: float | None) -> tuple[float, bool]:
    """Penalty nhẹ khi internship thấp hơn mức kinh nghiệm của CV (>= 5 năm).

    Trả về (penalty, mismatch). Không loại job, chỉ hạ thứ hạng.
    """
    if candidate_years is None or candidate_years < 5 or not is_internship(job_title, job_experience):
        return 0.0, False
    return 0.25, True
