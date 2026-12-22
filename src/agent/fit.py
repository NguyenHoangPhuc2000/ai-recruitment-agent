"""Nhiệm vụ 3 của LLM lõi: chấm mức phù hợp CV–JD (benchmark cnamuangtoun/resume-job-description-fit).
Dùng chung cho dữ liệu SFT (finetune/build_sft_data.py) và lúc chạy (xếp hạng lô CV), nên prompt chỉ ở đây."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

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


_LABEL_TOKENS = {"No": 0, "Pot": 1, "Potential": 1, "Good": 2}  # token đầu của từng nhãn (tokenizer Qwen2.5)


def label_probs(logprobs: Optional[List[Dict]]) -> Optional[List[float]]:
    """Logprobs của Ollama -> [P(No), P(Potential), P(Good)] tại token đầu của nhãn; không thấy nhãn -> None."""
    step = next((x for x in logprobs or [] if x["token"] in _LABEL_TOKENS), None)
    if step is None:
        return None
    p = [0.0, 0.0, 0.0]
    for alt in step["top_logprobs"]:
        if alt["token"] in _LABEL_TOKENS:
            p[_LABEL_TOKENS[alt["token"]]] += math.exp(alt["logprob"])
    return p


def p_fit(probs: Optional[List[float]]) -> Optional[float]:
    """P(Fit) = 1 - P(No Fit), chuẩn hoá trên 3 nhãn (Potential + Good gộp thành Fit)."""
    return 1 - probs[0] / sum(probs) if probs and sum(probs) else None


# Mốc chọn trên val (683 cặp, 28 JD); tỉ lệ CV thật sự hợp: < 20% -> 0,20; 20-80% -> 0,61; >= 80% -> 0,80.
# Một mốc 50% bỏ sót 30% CV hợp, mốc 20% còn 14%. Test (chấm một lần, 1.759 cặp, 71 JD): 0,24 / 0,60 / 0,71, mốc 20% sót 15%.
BAND_CUTS = (0.2, 0.8)
BANDS = ("Ít khả năng", "Cần xem", "Nên đọc trước")


def fit_band(label: Optional[int], p: Optional[float]) -> Optional[int]:
    """Nhóm 0/1/2 (tên ở BANDS) theo P(Fit); không có xác suất (lượt cũ) thì theo nhãn No / Potential / Good; None = chưa chấm."""
    return sum(p >= c for c in BAND_CUTS) if p is not None else label


def predict_fit_probs(cv_text: str, jd_text: str, model: str | None = None) -> Tuple[Optional[List[float]], int, float]:
    """([P(No), P(Potential), P(Good)] hoặc None, nhãn 0/1/2 hoặc -1, giây).
    shortcut: chỉ Ollama trả logprobs dạng này; LLM_BACKEND=openai cho None, cần ánh xạ thêm khi dùng vLLM."""
    from agent.explain import _TIMEOUT, DEFAULT_MODEL
    from llm_client import generate
    from parsers.jd_parser import _extract_json

    model = model or DEFAULT_MODEL
    payload = {"model": model, "prompt": fit_prompt(cv_text, jd_text), "stream": False, "format": "json",
               "logprobs": True, "top_logprobs": 20, "options": {"temperature": 0, "num_ctx": 4096}}
    if model.startswith("qwen3"):
        payload["think"] = False
    t0 = time.perf_counter()
    body = generate(payload, _TIMEOUT)
    return label_probs(body.get("logprobs")), parse_fit(_extract_json(body.get("response", ""))), time.perf_counter() - t0
