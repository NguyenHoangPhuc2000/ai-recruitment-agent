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
    status_code = 200

    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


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

    def fake_post(url, json=None, timeout=None, stream=False):
        sent.update(url=url, body=json)
        return _Resp({"response": "{}", "prompt_eval_count": 1, "eval_count": 1})

    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434/api/generate")
    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    payload = {"model": "m", "prompt": "p", "format": "json"}
    assert llm_client.generate(payload, 5)["response"] == "{}"
    assert sent == {"url": "http://ollama:11434/api/generate", "body": {**payload, "options": {"num_predict": llm_client.MAX_JSON_TOKENS}}}


def test_llm_client_retries_crash_and_closes_cut_json(monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None, stream=False):
        calls.append(json)
        r = _Resp({"response": '{"name": "A", "skills": ["SQL", "SAP", "SA', "done_reason": "length"})
        r.status_code = 500 if len(calls) == 1 else 200
        return r

    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    out = llm_client.generate({"model": "m", "prompt": "p", "format": "json", "options": {"num_predict": 50}}, 5)
    assert len(calls) == 2 and calls[0]["options"]["num_predict"] == 50  # nơi gọi tự đặt thì giữ
    assert out["response"] == '{"name": "A", "skills": ["SQL", "SAP"]}'
    assert llm_client._close_list('{"title": "Data An') == '{"title": "Data An'  # không cắt giữa danh sách: để nơi gọi xử lý


def test_llm_client_stream_retries_crash(monkeypatch):
    calls = []

    def fake_post(url, json=None, timeout=None, stream=False):
        calls.append(stream)
        r = _Resp(None)
        r.status_code = 500 if len(calls) == 1 else 200
        r.iter_lines = lambda: iter([b'{"response": "Xin "}', b'{"response": "ch\\u00e0o"}', b'{"response": "", "done": true}'])
        return r

    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    assert list(llm_client.generate_stream({"model": "m", "prompt": "p"}, 5)) == ["Xin ", "chào"]
    assert calls == [True, True]


def test_refresh_metadata_sets_and_deletes(monkeypatch):
    """Point metadata cũ -> set_payload theo luật mới + delete_payload khoá luật mới không còn trả (vd "contract" sai)."""
    import sys
    from pathlib import Path

    import pytest

    pytest.importorskip("qdrant_client")
    sys.path.append(str(Path(__file__).resolve().parents[1] / "src" / "embeddings"))
    from retrieval import qdrant_jobs
    from job_sections import META_VERSION

    class P:
        def __init__(self, i, jid):
            self.id, self.payload = i, {"job_id": jid}

    class FakeQC:
        ops = []

        def create_payload_index(self, *a, **k):
            pass

        def scroll(self, collection, scroll_filter=None, limit=None, offset=None, **k):
            return [P(1, "a"), P(2, "gone")], None

        def batch_update_points(self, collection, ops, wait=True):
            FakeQC.ops += ops

    monkeypatch.setattr(qdrant_jobs, "client", lambda: FakeQC())
    monkeypatch.setattr(qdrant_jobs, "_jobs_from_db", lambda ids: [
        {"job_id": "a", "title": "Accountant", "description": "Strong contract negotiation skills.", "source": None}])
    st = qdrant_jobs.refresh_metadata("jobs")
    assert st == {"points": 1, "jobs": 1, "missing_in_pg": 1, "keys_deleted": st["keys_deleted"]}
    set_op, del_op = FakeQC.ops
    assert set_op.set_payload.points == [1] and set_op.set_payload.payload["meta_version"] == META_VERSION
    assert "employment_type" in del_op.delete_payload.keys and "employment_type" not in set_op.set_payload.payload
