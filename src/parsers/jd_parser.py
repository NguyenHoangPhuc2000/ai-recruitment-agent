"""
jd_parser.py
-------------
BASELINE — implement thật cho việc parse JD thô (raw text) thành JSON
có cấu trúc, thay thế phần mock cứng trong agent/nodes.py::jd_parsing_node.

Output PHẢI giữ đúng shape mà jd_parsing_node/agent/state.py đang mong đợi
(xem vault 02-Modules/Parsers-module.md):

    {
        "required_skills": [str, ...],
        "min_experience": int,
        "education": str
    }

Chiến lược:
1. Gọi Local LLM (Ollama, endpoint LOCAL_LLM_URL) với prompt yêu cầu
   trả về đúng JSON theo shape trên — khớp định hướng đã ghi trong
   01-Architecture/LangGraph-Agent-Architecture.md (LOCAL_LLM_URL đã
   khai báo nhưng chưa từng được gọi thật).
2. Nếu LLM không phản hồi được (Ollama chưa chạy, timeout, JSON lỗi),
   fallback về một bộ trích xuất rule-based đơn giản (regex/keyword)
   để node KHÔNG BAO GIỜ crash toàn bộ agent — baseline ưu tiên "chạy
   được end-to-end", chấp nhận chất lượng parse thấp hơn khi fallback.

Đây là baseline đầu tiên: chưa xử lý few-shot, chưa validate schema
bằng Pydantic, chưa retry — những phần này để lại cho vòng lặp sau.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List

import requests

LOCAL_LLM_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")  # Docker: host.docker.internal
LOCAL_LLM_MODEL = "qwen2.5:3b"  # doi tu qwen2.5:latest (7b, 5.1GB) -> 3b (~2GB)
                                 # vi GPU chi co 4GB VRAM, ban 7b bi Ollama chia
                                 # 55%/45% CPU/GPU (xem 'ollama ps') -> cham bat
                                 # thuong. Ban 3b fit gon GPU, chay nhanh hon nhieu.
LLM_TIMEOUT_SECONDS = 120  # tang tu 60 -> 120: khi GPU nho (4GB) bi chia se
                           # voi BGE-M3/Ollama tranh chap VRAM, Ollama co the
                           # phai swap CPU/GPU hoac load lai model, 60s khong du

_PROMPT_TEMPLATE = """Bạn là một hệ thống trích xuất thông tin tuyển dụng.
Đọc mô tả công việc (JD) dưới đây và trả về DUY NHẤT một JSON object
hợp lệ (không thêm giải thích, không markdown fence), theo đúng schema:

{{
  "required_skills": [danh sách chuỗi các kỹ năng/công nghệ bắt buộc],
  "min_experience": số nguyên năm kinh nghiệm tối thiểu (0 nếu JD không nêu rõ),
  "education": chuỗi mô tả trình độ học vấn yêu cầu (VD: "Bachelor", "Master", "Not specified")
}}

JD:
\"\"\"
{jd_text}
\"\"\"

JSON:"""

# Fallback rule-based: danh sách kỹ năng phổ biến để dò trong JD khi LLM
# không khả dụng. Không đầy đủ — chỉ đủ để baseline không trả rỗng.
_KNOWN_SKILLS = [
    "Python", "Java", "JavaScript", "TypeScript", "Go", "Rust", "C++", "C#",
    "Docker", "Kubernetes", "AWS", "GCP", "Azure",
    "PyTorch", "TensorFlow", "Scikit-learn",
    "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis",
    "FastAPI", "Django", "Flask", "React", "Vue", "Node.js",
    "LangChain", "LangGraph", "RAG", "NLP",
]

_EXPERIENCE_PATTERNS = [
    re.compile(r"(\d+)\s*\+?\s*(?:năm|years?)\s*(?:kinh nghiệm|experience)?", re.IGNORECASE),
]

_EDUCATION_KEYWORDS = {
    "master": "Master",
    "thạc sĩ": "Master",
    "phd": "PhD",
    "tiến sĩ": "PhD",
    "bachelor": "Bachelor",
    "cử nhân": "Bachelor",
    "đại học": "Bachelor",
}


def _fallback_parse(jd_text: str) -> Dict[str, Any]:
    """Trích xuất rule-based đơn giản, dùng khi LLM không khả dụng."""
    text_lower = jd_text.lower()

    skills = [s for s in _KNOWN_SKILLS if s.lower() in text_lower]

    min_experience = 0
    for pattern in _EXPERIENCE_PATTERNS:
        match = pattern.search(jd_text)
        if match:
            min_experience = int(match.group(1))
            break

    education = "Not specified"
    for keyword, label in _EDUCATION_KEYWORDS.items():
        if keyword in text_lower:
            education = label
            break

    return {
        "required_skills": skills,
        "min_experience": min_experience,
        "education": education,
    }


def _validate_shape(data: Any) -> Dict[str, Any]:
    """Đảm bảo output luôn đúng shape kỳ vọng, kể cả khi LLM trả về
    JSON hợp lệ nhưng thiếu/sai kiểu field."""
    if not isinstance(data, dict):
        raise ValueError("LLM output is not a JSON object")

    required_skills = data.get("required_skills", [])
    if not isinstance(required_skills, list):
        required_skills = []
    required_skills = [str(s) for s in required_skills]

    min_experience = data.get("min_experience", 0)
    try:
        min_experience = int(min_experience)
    except (TypeError, ValueError):
        min_experience = 0

    education = data.get("education", "Not specified")
    if not isinstance(education, str) or not education.strip():
        education = "Not specified"

    return {
        "required_skills": required_skills,
        "min_experience": min_experience,
        "education": education,
    }


def _extract_json(raw_text: str) -> Dict[str, Any]:
    """Ollama/local LLM đôi khi bọc JSON trong markdown fence hoặc thêm
    text thừa trước/sau — cố gắng cắt ra đúng khối JSON đầu tiên."""
    raw_text = raw_text.strip()
    # Bỏ markdown fence nếu có
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    # Lấy đoạn từ dấu { đầu tiên đến dấu } cuối cùng
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in LLM output")

    return json.loads(raw_text[start : end + 1])


def parse_jd(jd_text: str) -> Dict[str, Any]:
    """Entry point chính — gọi từ agent/nodes.py::jd_parsing_node.

    Trả về dict đúng shape {"required_skills", "min_experience", "education"}.
    Không bao giờ raise ra ngoài — luôn fallback về rule-based khi có lỗi,
    để node của LangGraph không sập toàn bộ workflow.

    LOG RO RANG (them sau khi phat hien log cu "Parsed JD via jd_parser.py
    (LLM/fallback)" mo ho, khong biet lan nao that su dung LLM): moi lan
    goi in ra 1 trong 2 dong ro rang - [jd_parser][LLM_OK] hoac
    [jd_parser][FALLBACK] - kem thoi gian goi LLM (giay) de de doi chieu
    voi LLM_TIMEOUT_SECONDS khi debug.
    """
    if not jd_text or not jd_text.strip():
        return {"required_skills": [], "min_experience": 0, "education": "Not specified"}

    start_time = time.perf_counter()
    try:
        response = requests.post(
            LOCAL_LLM_URL,
            json={
                "model": LOCAL_LLM_MODEL,
                "prompt": _PROMPT_TEMPLATE.format(jd_text=jd_text.strip()),
                "stream": False,
                "format": "json",
            },
            timeout=LLM_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        raw_output = response.json().get("response", "")
        parsed = _extract_json(raw_output)
        result = _validate_shape(parsed)
        elapsed = time.perf_counter() - start_time
        print(f"[jd_parser][LLM_OK] Model '{LOCAL_LLM_MODEL}' tra loi thanh cong sau {elapsed:.1f}s.")
        return result
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        print(
            f"[jd_parser][FALLBACK] LLM parse that bai sau {elapsed:.1f}s "
            f"(loi: {type(e).__name__}: {e}), dung fallback rule-based."
        )
        return _fallback_parse(jd_text)


if __name__ == "__main__":
    sample_jd = "Tuyển lập trình viên Python 2 năm kinh nghiệm, biết Docker và PyTorch. Yêu cầu bằng Cử nhân."
    print(json.dumps(parse_jd(sample_jd), ensure_ascii=False, indent=2))
