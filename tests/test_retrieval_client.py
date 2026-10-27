"""
test_retrieval_client.py — có RETRIEVAL_URL thì qdrant_jobs gọi service retrieval qua HTTP (không nạp bge-m3, không
cần Qdrant / Postgres); không có thì không gọi HTTP.
"""

import sys
from pathlib import Path

import pytest

# cuối sys.path: src/embeddings/main.py không được che src/main.py của test_api
sys.path.append(str(Path(__file__).resolve().parents[1] / "src" / "embeddings"))

import qdrant_jobs  # noqa: E402
import retrieval_client  # noqa: E402


class _Resp:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


@pytest.fixture()
def calls(monkeypatch):
    seen = []

    def fake_post(url, json, timeout):
        seen.append((url, json))
        return _Resp({"/search": [{"job_id": "7", "title": "Nurse"}], "/jobs/sync": {"n": 2},
                      "/jobs/delete": {"n": 1}}[url.split(":8001")[1]])

    monkeypatch.setenv("RETRIEVAL_URL", "http://retrieval:8001/")
    monkeypatch.setattr(retrieval_client._session, "post", fake_post)
    return seen


def test_search_sync_delete_go_through_service(calls):
    assert qdrant_jobs.hybrid_search("nurse", k=5, filters={"market": "vn"}) == [{"job_id": "7", "title": "Nurse"}]
    assert qdrant_jobs.sync_jobs([1, 2]) == 2
    qdrant_jobs.delete_jobs([3])
    assert calls == [
        ("http://retrieval:8001/search", {"query": "nurse", "k": 5, "filters": {"market": "vn"}, "collection": "jobs"}),
        ("http://retrieval:8001/jobs/sync", {"job_ids": ["1", "2"], "collection": "jobs"}),
        ("http://retrieval:8001/jobs/delete", {"job_ids": ["3"], "collection": "jobs"}),
    ]


def test_search_and_embed_one_call(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_URL", "http://retrieval:8001/")
    seen, reply = [], {}
    monkeypatch.setattr(retrieval_client._session, "post", lambda url, json, timeout: seen.append(json) or _Resp(reply["v"]))
    reply["v"] = {"jobs": [{"job_id": "7"}], "vectors": [[0.6, 0.8], [1.0, 0.0]]}
    jobs, vecs = qdrant_jobs.search_and_embed("nurse", k=5, texts=["ICU", "BLS"])
    assert jobs == [{"job_id": "7"}] and vecs.shape == (2, 2) and seen[-1]["embed"] == ["ICU", "BLS"]
    reply["v"] = [{"job_id": "7"}]  # service cũ bỏ qua "embed" -> người gọi tự encode
    assert qdrant_jobs.search_and_embed("nurse", texts=["ICU"]) == ([{"job_id": "7"}], None)
    assert len(seen) == 2


def test_no_url_means_local(monkeypatch):
    monkeypatch.delenv("RETRIEVAL_URL", raising=False)
    assert retrieval_client.url() is None
    assert qdrant_jobs.sync_jobs([]) == 0  # đường local, không gọi HTTP


def test_admin_crawl_goes_to_ingestion_service(monkeypatch):
    from web import admin

    sent = []

    def fake_post(url, json, timeout):
        sent.append((url, json))
        r = _Resp({"detail": "Đang có việc crawl chạy."} if len(sent) > 1 else {"id": "abc", "kind": "crawl"})
        r.status_code = 409 if len(sent) > 1 else 202
        return r

    monkeypatch.setenv("INGESTION_URL", "http://ingestion:8002")
    monkeypatch.setattr(admin.requests, "post", fake_post)
    assert admin.start_crawl(5) == {"id": "abc", "kind": "crawl"}
    with pytest.raises(RuntimeError, match="crawl"):  # main.py đổi thành HTTP 409 như việc chạy tại chỗ
        admin.start_crawl(5)
    assert sent[0] == ("http://ingestion:8002/crawl", {"limit": 5})
