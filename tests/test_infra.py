"""redis_cache (cache tìm job) và llm_client (Ollama / server kiểu OpenAI như vLLM) — không cần Redis, Ollama hay vLLM."""

import llm_client
import redis_cache


class FakeRedis:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def set(self, k, v, ex=None):
        self.d[k] = v

    def scan_iter(self, pattern, count=None):
        return [k for k in self.d if k.startswith(pattern.rstrip("*"))]

    def delete(self, *keys):
        for k in keys:
            self.d.pop(k, None)
        return len(keys)


def test_cache_passthrough_without_redis(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    calls = []
    assert redis_cache.cached("search", ["q"], lambda: calls.append(1) or [1]) == [1]
    assert redis_cache.cached("search", ["q"], lambda: calls.append(1) or [1]) == [1]
    assert len(calls) == 2  # không có Redis -> không cache, luôn gọi hàm


def test_cache_hit_and_clear(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://fake")
    monkeypatch.setattr(redis_cache, "_client", FakeRedis())
    monkeypatch.setattr(redis_cache, "_disabled", False)
    calls = []

    def fn():
        calls.append(1)
        return [{"job_id": "a", "score": 0.5}]

    first = redis_cache.cached("search", ["q", 10, None], fn)
    second = redis_cache.cached("search", ["q", 10, None], fn)
    assert first == second == [{"job_id": "a", "score": 0.5}] and len(calls) == 1
    redis_cache.cached("search", ["q", 5, None], fn)  # tham số khác -> khoá khác
    assert len(calls) == 2
    assert redis_cache.clear("search") == 2
    redis_cache.cached("search", ["q", 10, None], fn)
    assert len(calls) == 3


class _Resp:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_llm_client_openai_mapping(monkeypatch):
    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.update(url=url, body=json)
        return _Resp({"choices": [{"message": {"content": '{"a": 1}'}}],
                      "usage": {"prompt_tokens": 7, "completion_tokens": 3}})

    monkeypatch.setenv("LLM_BACKEND", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "http://vllm:8000/")
    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    out = llm_client.generate({"model": "cv2job-core", "prompt": "hi", "format": "json", "think": False,
                               "options": {"temperature": 0, "num_ctx": 4096}}, 5)
    assert sent["url"] == "http://vllm:8000/v1/chat/completions"
    assert sent["body"]["model"] == "cv2job-core" and sent["body"]["messages"] == [{"role": "user", "content": "hi"}]
    assert sent["body"]["response_format"] == {"type": "json_object"}
    assert sent["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert out == {"response": '{"a": 1}', "prompt_eval_count": 7, "eval_count": 3}


def test_llm_client_ollama_default(monkeypatch):
    sent = {}

    def fake_post(url, json=None, timeout=None):
        sent.update(url=url, body=json)
        return _Resp({"response": "{}", "prompt_eval_count": 1, "eval_count": 1})

    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434/api/generate")
    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    payload = {"model": "m", "prompt": "p", "format": "json"}
    assert llm_client.generate(payload, 5)["response"] == "{}"
    assert sent == {"url": "http://ollama:11434/api/generate", "body": payload}
