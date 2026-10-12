"""
rerank.py
----------
Rerank đa yếu tố cho Agent CV -> Job (cấu hình R3 trong agent/Eval/eval_rerank.py):

    điểm = 0,5 · z(cross-encoder) + 1,0 · z(độ phủ kỹ năng) + 0,5 · z(khớp cấp độ)

  - cross-encoder : BAAI/bge-reranker-v2-m3 trên (CV 2000 ký tự, title + mô tả job 2000 ký tự), max_length 512
  - độ phủ kỹ năng: số yêu cầu của job mà CV đáp ứng / tổng (agent/explain.py: qwen2.5:3b trích, bge-m3 so khớp)
  - khớp cấp độ    : số năm KN của CV so với Internship / Entry / Associate / Mid-Senior / Director / Executive
  z = chuẩn hoá z-score trong danh sách ứng viên của MỘT CV. Trọng số chọn leave-one-CV-out trên nhãn fit thật.

Nhãn fit thật (20 CV, 437 nhãn, top-10 -> top-5): so với giữ thứ tự hybrid,
P@5 0,83 -> 0,89 (+0,06 [+0,01; +0,12]), MRR 0,835 -> 0,975 (+0,14 [+0,04; +0,26]), Hit@5 0,95 -> 1,00.
Chi tiết: vault 03-Data-Pipeline/Rerank-CV2Job.md. (Số trên đo với kỹ năng qwen3:4b; agent nay dùng qwen2.5:3b,
top-5 cuối P@5 0,91 -> 0,92, nDCG@5 0,669 -> 0,654, không khác biệt có ý nghĩa — search_speed/skill_model_rerank.md.)
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np

WEIGHTS = {"ce": 0.5, "skill": 1.0, "exp": 0.5}
CE_MODEL = "BAAI/bge-reranker-v2-m3"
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


def job_text(job: Dict) -> str:
    return f"{job.get('title', '')}. {(job.get('description') or '')[:2000]}"


@lru_cache(maxsize=1)
def _cross_encoder():
    """GPU fp16 nếu được; thiếu VRAM (đang chung GPU với Ollama) thì CPU. Env CV2JOB_RERANK_DEVICE=cpu|cuda để ép."""
    import torch
    from sentence_transformers import CrossEncoder

    want = os.getenv("CV2JOB_RERANK_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if want == "cuda":
        try:
            return CrossEncoder(CE_MODEL, max_length=512, device="cuda", model_kwargs={"torch_dtype": torch.float16})
        except Exception as e:  # thường là CUDA OOM
            print(f"[rerank] cross-encoder không lên được GPU ({type(e).__name__}) — dùng CPU")
            torch.cuda.empty_cache()
    return CrossEncoder(CE_MODEL, max_length=512, device="cpu")


def ce_scores(cv_text: str, jobs: List[Dict]) -> np.ndarray:
    pairs = [(cv_text[:2000], job_text(j)) for j in jobs]
    return np.asarray(_cross_encoder().predict(pairs, batch_size=4, show_progress_bar=False), dtype=float)


def combine(features: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Tổng có trọng số các yếu tố đã z-score; yếu tố thiếu (None) bị bỏ qua."""
    weights = weights or WEIGHTS
    total = np.zeros(len(next(iter(v for v in features.values() if v is not None))))
    for k, w in weights.items():
        if features.get(k) is not None:
            total += w * zscore(np.asarray(features[k], dtype=float))
    return total
