"""The HTTP API against a fake model: request and response shapes, errors."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from reranker.engine import Settings, Stats
from reranker.server import make_handler, sigmoid


class FakeReranker:
    """Scores a text by how many times it contains the query."""

    device = "CPU"
    broken = False

    def __init__(self):
        self.settings = Settings(max_texts=4)
        self.stats = Stats()

    def score(self, query, texts):
        return [float(t.count(query)) - 1.0 for t in texts]


@pytest.fixture(scope="module")
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeReranker()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def call(url, path, body=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read()) if "json" in r.headers["Content-Type"] else r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_health_and_info(url):
    assert call(url, "/health") == (200, {"status": "ok", "device": "CPU"})
    status, info = call(url, "/info")
    assert status == 200 and info["model_id"] == "hindsight-ai/hs-rerank-1" and info["max_input_length"] == 1024


def test_tei_rerank_sorts_and_applies_sigmoid(url):
    status, out = call(url, "/rerank", {"query": "cat", "texts": ["dog", "cat cat", "cat"], "return_text": False})
    assert status == 200
    assert [r["index"] for r in out] == [1, 2, 0]
    assert out[0]["score"] == pytest.approx(sigmoid(1.0)) and out[2]["score"] == pytest.approx(sigmoid(-1.0))
    assert "text" not in out[0]


def test_tei_raw_scores_and_text(url):
    _, out = call(url, "/rerank", {"query": "cat", "texts": ["dog", "cat"], "raw_scores": True, "return_text": True})
    assert out == [{"index": 1, "score": 0.0, "text": "cat"}, {"index": 0, "score": -1.0, "text": "dog"}]


def test_tei_empty_texts(url):
    assert call(url, "/rerank", {"query": "cat", "texts": []}) == (200, [])


@pytest.mark.parametrize("path", ["/v1/rerank", "/v2/rerank"])
def test_cohere_rerank(url, path):
    body = {"model": "x", "query": "cat", "documents": ["dog", {"text": "cat cat"}, "cat"], "top_n": 2}
    status, out = call(url, path, body)
    assert status == 200 and out["model"] == "hindsight-ai/hs-rerank-1"
    assert [r["index"] for r in out["results"]] == [1, 2]
    assert out["results"][0]["relevance_score"] == pytest.approx(sigmoid(1.0))


def test_errors(url):
    assert call(url, "/rerank", {"texts": ["a"]})[0] == 422
    assert call(url, "/rerank", {"query": "a", "texts": "b"})[0] == 422
    assert call(url, "/rerank", {"query": "a", "texts": [1]})[0] == 422
    assert call(url, "/rerank", {"query": "a", "texts": ["b"] * 5})[0] == 413
    assert call(url, "/rerank", b"{not json")[0] == 400
    assert call(url, "/nope", {})[0] == 404
    assert call(url, "/nope")[0] == 404


def test_metrics(url):
    status, text = call(url, "/metrics")
    assert status == 200 and "reranker_requests_total" in text and "reranker_gpu 0" in text


def test_sigmoid_is_stable():
    assert sigmoid(0) == 0.5 and sigmoid(-800) == 0.0 and sigmoid(800) == 1.0


def test_health_fails_after_a_gpu_fault():
    fake = FakeReranker()
    fake.settings.exit_on_fault = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(fake))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    assert call(base, "/health")[0] == 200
    fake.broken = True
    assert call(base, "/health") == (503, {"status": "gpu fault", "device": "CPU"})
    server.shutdown()
