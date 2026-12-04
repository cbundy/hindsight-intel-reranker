"""HTTP API: TEI's /rerank (what Hindsight's ``tei`` provider calls) and Cohere's /v1/rerank."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .engine import Reranker, Settings

log = logging.getLogger("reranker")
MAX_BODY_BYTES = 32 * 1024 * 1024


class BadRequest(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def _strings(value, name: str, limit: int) -> list[str]:
    if not isinstance(value, list):
        raise BadRequest(422, f"'{name}' must be a list")
    if len(value) > limit:
        raise BadRequest(413, f"'{name}' has {len(value)} entries; the limit is {limit} (RERANKER_MAX_TEXTS)")
    out = []
    for item in value:
        if isinstance(item, dict):  # Cohere also accepts {"text": ...}
            item = item.get("text")
        if not isinstance(item, str):
            raise BadRequest(422, f"every entry of '{name}' must be a string")
        out.append(item)
    return out


def _query(body: dict) -> str:
    if not isinstance(body, dict) or not isinstance(body.get("query"), str):
        raise BadRequest(422, "'query' must be a string")
    return body["query"]


def tei_rerank(reranker: Reranker, body: dict) -> list[dict]:
    """TEI: {"query", "texts", "raw_scores"?, "return_text"?} -> [{"index", "score"}], best first."""
    query = _query(body)
    texts = _strings(body.get("texts"), "texts", reranker.settings.max_texts)
    scores = reranker.score(query, texts)
    if not body.get("raw_scores"):
        scores = [sigmoid(s) for s in scores]
    results = [{"index": i, "score": s} for i, s in enumerate(scores)]
    if body.get("return_text"):
        for r in results:
            r["text"] = texts[r["index"]]
    return sorted(results, key=lambda r: r["score"], reverse=True)


def cohere_rerank(reranker: Reranker, body: dict) -> dict:
    """Cohere: {"query", "documents", "top_n"?, "return_documents"?} -> {"results": [...]}."""
    query = _query(body)
    documents = _strings(body.get("documents"), "documents", reranker.settings.max_texts)
    scores = [sigmoid(s) for s in reranker.score(query, documents)]
    results = [{"index": i, "relevance_score": s} for i, s in enumerate(scores)]
    if body.get("return_documents"):
        for r in results:
            r["document"] = {"text": documents[r["index"]]}
    results.sort(key=lambda r: r["relevance_score"], reverse=True)
    top_n = body.get("top_n")
    if isinstance(top_n, int) and top_n > 0:
        results = results[:top_n]
    return {"results": results, "model": reranker.settings.model_id}


def metrics_text(reranker: Reranker) -> str:
    s = reranker.stats
    with s.lock:
        rows = [
            ("reranker_requests_total", "counter", "Rerank requests served", s.requests),
            ("reranker_pairs_total", "counter", "Query and document pairs scored", s.pairs),
            ("reranker_tokens_total", "counter", "Tokens scored, before padding", s.tokens),
            ("reranker_seconds_total", "counter", "Time spent tokenizing and scoring", s.seconds),
            ("reranker_errors_total", "counter", "Rerank requests that failed in the model", s.errors),
            (
                "reranker_gpu",
                "gauge",
                "1 when the model runs on the Intel GPU, 0 on CPU",
                int(reranker.device == "GPU"),
            ),
        ]
    return "".join(f"# HELP {n} {h}\n# TYPE {n} {t}\n{n} {v}\n" for n, t, h, v in rows)


def make_handler(reranker: Reranker):
    settings = reranker.settings
    info = {
        "model_id": settings.model_id,
        "model_sha": settings.model_revision,
        "model_type": {"reranker": {}},
        "max_input_length": settings.max_tokens,
        "max_client_batch_size": settings.max_texts,
        "device": reranker.device,
        "gpu_shapes": settings.gpu_shapes if reranker.device == "GPU" else None,
        "version": __version__,
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"hindsight-intel-reranker/{__version__}"

        def log_message(self, *args):  # requests are logged by the engine
            pass

        def _send(self, status: int, body, content_type: str = "application/json"):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                if reranker.broken:
                    self._send(503, {"status": "gpu fault", "device": reranker.device})
                else:
                    self._send(200, {"status": "ok", "device": reranker.device})
            elif path == "/info":
                self._send(200, info)
            elif path == "/metrics":
                self._send(200, metrics_text(reranker), "text/plain; version=0.0.4")
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            routes = {"/rerank": tei_rerank, "/v1/rerank": cohere_rerank, "/v2/rerank": cohere_rerank}
            if path not in routes:
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY_BYTES:
                    self.close_connection = True
                    raise BadRequest(413, "request body too large")
                try:
                    body = json.loads(self.rfile.read(length))
                except ValueError as exc:
                    raise BadRequest(400, f"invalid JSON: {exc}") from exc
                self._send(200, routes[path](reranker, body))
            except BadRequest as exc:
                self._send(exc.status, {"error": str(exc)})
            except Exception as exc:  # the model failed; say so instead of dropping the connection
                log.exception("rerank failed")
                self._send(500, {"error": repr(exc)})
                if reranker.broken and settings.exit_on_fault:
                    log.error("GPU fault: exiting so the container is restarted")
                    threading.Timer(0.5, os._exit, [70]).start()

    return Handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings.from_env()
    reranker = Reranker(settings)  # loads the model and compiles the GPU graphs before listening
    server = ThreadingHTTPServer((settings.host, settings.port), make_handler(reranker))
    server.daemon_threads = True
    log.info("listening on %s:%d", settings.host, settings.port)
    server.serve_forever()
