"""Nhiệm vụ 3 của LLM lõi: chấm mức phù hợp CV–JD (benchmark cnamuangtoun/resume-job-description-fit).
Dùng chung cho dữ liệu SFT (finetune/build_sft_data.py) và lúc chạy (xếp hạng lô CV), nên prompt chỉ ở đây."""
from __future__ import annotations

from typing import Dict, Tuple

LABELS = ("No Fit", "Potential Fit", "Good Fit")  # đúng chuỗi nhãn của benchmark; chỉ số = điểm 0/1/2
MAX_CV_CHARS, MAX_JD_CHARS = 8000, 3000          # v5: giữ trọn ~85% CV của benchmark; prompt vừa MAX_LEN 3072 khi train

FIT_PROMPT = """Decide how well this candidate fits the job.
"Good Fit": meets the main requirements. "Potential Fit": meets some requirements, could grow into the role.
"No Fit": different field or misses most requirements.
Return ONLY JSON: {{"fit": "No Fit" | "Potential Fit" | "Good Fit"}}

Job description:
{jd}

Candidate CV:
{cv}

JSON:"""


def fit_prompt(cv_text: str, jd_text: str) -> str:
    return FIT_PROMPT.format(jd=(jd_text or "")[:MAX_JD_CHARS], cv=(cv_text or "")[:MAX_CV_CHARS])


def parse_fit(out: Dict) -> int:
    """JSON của model -> 0/1/2; nhãn lạ hoặc thiếu -> -1 (không đoán)."""
    label = str((out or {}).get("fit", "")).strip().lower()
    return next((i for i, l in enumerate(LABELS) if l.lower() == label), -1)


def predict_fit(cv_text: str, jd_text: str, model: str | None = None) -> Tuple[int, float]:
    """(điểm 0/1/2 hoặc -1, giây)."""
    from agent.explain import DEFAULT_MODEL, llm_json

    out, _, sec = llm_json(fit_prompt(cv_text, jd_text), model or DEFAULT_MODEL)
    return parse_fit(out), sec
