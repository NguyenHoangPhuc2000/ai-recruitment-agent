from __future__ import annotations
import json
import os
import time
from typing import Any, Dict, Iterator

import requests

MAX_JSON_TOKENS = 1024
RETRY_SECONDS = 5


def backend() -> str:
    return os.getenv("LLM_BACKEND", "ollama").lower()


def ollama_url() -> str:
    return os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")  # "localhost" trên Windows chậm thêm ~2 s mỗi lần gọi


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


def _post_ollama(payload: Dict[str, Any], timeout: float, stream: bool = False) -> requests.Response:
    r = requests.post(ollama_url(), json=payload, timeout=timeout, stream=stream)
    if r.status_code >= 500:  # tiến trình model sập (vd GPU hết bộ nhớ): Ollama nạp lại ở lần gọi sau
        r.close()
        time.sleep(RETRY_SECONDS)
        r = requests.post(ollama_url(), json=payload, timeout=timeout, stream=stream)
    return r


def generate_stream(payload: Dict[str, Any], timeout: float) -> Iterator[str]:
    """Từng đoạn text khi mô hình sinh ra (cùng payload với generate)."""
    if backend() != "openai":
        with _post_ollama({**payload, "stream": True}, timeout, stream=True) as r:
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


def _close_list(text: str) -> str:
    """JSON bị cắt giữa danh sách cuối -> giữ các mục đã sinh trọn vẹn; không sửa được thì trả nguyên văn."""
    fixed = text[:text.rfind('",') + 1] + "]}"
    try:
        json.loads(fixed)
    except ValueError:
        return text
    return fixed


def generate(payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    if payload.get("format") == "json":  # model có lúc lặp một cụm mãi tới hết timeout -> chặn số token
        payload = {**payload, "options": {"num_predict": MAX_JSON_TOKENS, **(payload.get("options") or {})}}
    out = _generate(payload, timeout)
    if payload.get("format") == "json" and out.pop("done_reason", None) == "length":
        out["response"] = _close_list(out["response"])
    return out


def _generate(payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    if backend() != "openai":
        r = _post_ollama(payload, timeout)
        r.raise_for_status()
        return r.json()
    r = requests.post(**_openai_request(payload, False), timeout=timeout)
    r.raise_for_status()
    out = r.json()
    usage = out.get("usage") or {}
    return {"response": out["choices"][0]["message"].get("content") or "", "done_reason": out["choices"][0].get("finish_reason"),
            "prompt_eval_count": usage.get("prompt_tokens", 0), "eval_count": usage.get("completion_tokens", 0)}
