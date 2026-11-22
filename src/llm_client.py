"""
llm_client.py
--------------
Một chỗ gọi LLM cho cả agent (cv_parser, trích kỹ năng job, giải thích, tư vấn). Nhận payload kiểu Ollama
/api/generate, trả body kiểu Ollama ({"response", "prompt_eval_count", "eval_count"}) -> code gọi không đổi.

  LLM_BACKEND=ollama (mặc định): POST OLLAMA_URL (http://localhost:11434/api/generate)
  LLM_BACKEND=openai           : POST {LLM_BASE_URL}/v1/chat/completions — server kiểu OpenAI, vd vLLM:
      vllm serve <model đã merge LoRA> --served-model-name cv2job-core cv-parser --quantization awq|bitsandbytes
    (tên model trong payload phải trùng --served-model-name). format "json" -> response_format json_object.
    Kiểm được không cần vLLM: Ollama cũng có /v1/chat/completions (LLM_BASE_URL=http://localhost:11434).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator

import requests


def backend() -> str:
    return os.getenv("LLM_BACKEND", "ollama").lower()


def ollama_url() -> str:
    return os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")


def _openai_request(payload: Dict[str, Any], stream: bool) -> Dict[str, Any]:
    opts = payload.get("options") or {}
    body = {"model": payload["model"], "messages": [{"role": "user", "content": payload["prompt"]}],
            "temperature": opts.get("temperature", 0), "stream": stream}
    if payload.get("format") == "json":
        body["response_format"] = {"type": "json_object"}
    if "num_predict" in opts:
        body["max_tokens"] = opts["num_predict"]
    if payload.get("think") is False:  # Qwen3: tắt thinking (vLLM chat template)
        body["chat_template_kwargs"] = {"enable_thinking": False}
    base = os.getenv("LLM_BASE_URL", "http://localhost:8001").rstrip("/")
    headers = {"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"} if os.getenv("LLM_API_KEY") else {}
    return {"url": f"{base}/v1/chat/completions", "json": body, "headers": headers}


def generate_stream(payload: Dict[str, Any], timeout: float) -> Iterator[str]:
    """Từng đoạn text khi mô hình sinh ra (cùng payload với generate)."""
    if backend() != "openai":
        with requests.post(ollama_url(), json={**payload, "stream": True}, timeout=timeout, stream=True) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line and (piece := json.loads(line).get("response")):
                    yield piece
        return
    with requests.post(**_openai_request(payload, True), timeout=timeout, stream=True) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: ") or line == "data: [DONE]":
                continue
            if piece := (json.loads(line[6:])["choices"][0].get("delta") or {}).get("content"):
                yield piece


def generate(payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    if backend() != "openai":
        r = requests.post(ollama_url(), json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    r = requests.post(**_openai_request(payload, False), timeout=timeout)
    r.raise_for_status()
    out = r.json()
    usage = out.get("usage") or {}
    return {"response": out["choices"][0]["message"].get("content") or "",
            "prompt_eval_count": usage.get("prompt_tokens", 0), "eval_count": usage.get("completion_tokens", 0)}
