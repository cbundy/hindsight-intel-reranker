"""Model loading, batching and scoring.

The model's ONNX file runs in the OpenVINO runtime, on an Intel GPU or on CPU. The GPU only gets a fixed set of input shapes
(``batch_size`` rows, sequence length from ``buckets``), because OpenVINO compiles one
graph per shape and compiling is slow; each shape is compiled once, at startup.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger("reranker")

MODEL_FILES = ("onnx/model.onnx", "tokenizer.json")


def _env(name: str, default: str) -> str:
    return os.environ.get(f"RERANKER_{name}", default)


@dataclass
class Settings:
    model_id: str = "hindsight-ai/hs-rerank-1"
    model_revision: str = "6bc7caf42bfcd5873ed76309cd0785cb1f550f51"
    model_dir: str = "/models"
    device: str = "AUTO"  # AUTO, GPU or CPU
    precision: str = "FP16"  # GPU inference precision: FP16 or FP32
    openvino_device: str = "GPU"  # OpenVINO device name, e.g. GPU.1 for a second GPU
    batch_size: int = 16
    # Each bucket is one compiled GPU graph holding its own copy of the weights
    # (about 240 MB of GPU memory for hs-rerank-1), so there are few of them.
    buckets: tuple[int, ...] = (96, 160, 256, 512, 1024)
    cpu_threads: int = 0  # 0 = let OpenVINO decide
    batch_timeout: float = 10.0  # a GPU forward pass slower than this counts as a GPU fault; 0 disables
    exit_on_fault: bool = True  # leave the process after a GPU fault, so it is restarted
    cache_dir: str = ""  # OpenVINO model cache; off by default (over 100 MB per GPU graph)
    max_texts: int = 1024
    host: str = "0.0.0.0"
    port: int = 8080

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        buckets = tuple(sorted({int(b) for b in _env("BUCKETS", ",".join(map(str, d.buckets))).split(",")}))
        s = cls(
            model_id=_env("MODEL_ID", d.model_id),
            model_revision=_env("MODEL_REVISION", d.model_revision),
            model_dir=_env("MODEL_DIR", d.model_dir),
            device=_env("DEVICE", d.device).upper(),
            precision=_env("PRECISION", d.precision).upper(),
            openvino_device=_env("OPENVINO_DEVICE", d.openvino_device),
            batch_size=int(_env("BATCH_SIZE", str(d.batch_size))),
            buckets=buckets,
            cpu_threads=int(_env("CPU_THREADS", str(d.cpu_threads))),
            batch_timeout=float(_env("BATCH_TIMEOUT", str(d.batch_timeout))),
            exit_on_fault=_env("EXIT_ON_FAULT", "true").lower() in ("1", "true", "yes"),
            cache_dir=_env("CACHE_DIR", d.cache_dir),
            max_texts=int(_env("MAX_TEXTS", str(d.max_texts))),
            host=_env("HOST", d.host),
            port=int(_env("PORT", str(d.port))),
        )
        if s.precision not in ("FP16", "FP32"):
            raise ValueError(f"RERANKER_PRECISION must be FP16 or FP32, not {s.precision!r}")
        if s.device not in ("AUTO", "GPU", "CPU"):
            raise ValueError(f"RERANKER_DEVICE must be AUTO, GPU or CPU, not {s.device!r}")
        if s.batch_size < 1 or not s.buckets or s.buckets[0] < 8:
            raise ValueError("RERANKER_BATCH_SIZE must be >= 1 and every RERANKER_BUCKETS entry >= 8")
        return s

    @property
    def max_tokens(self) -> int:
        return self.buckets[-1]


def fetch_model(model_id: str, revision: str, model_dir: str) -> Path:
    """Make sure the model's ONNX file and tokenizer are in ``model_dir``; download what is missing."""
    root = Path(model_dir)
    for name in MODEL_FILES:
        dest = root / name
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{model_id}/resolve/{revision}/{name}"
        log.info("downloading %s", url)
        part = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(dest)
    return root


def plan_batches(
    lengths: list[int], batch_size: int, buckets: tuple[int, ...] | None
) -> list[tuple[list[int], int, int]]:
    """Group pairs into forward passes, longest first, so similar lengths share a batch.

    Returns ``(indices, sequence_length, rows)`` per pass. With ``buckets`` (GPU) the
    sequence length is rounded up to a bucket and ``rows`` is always ``batch_size``;
    without (CPU) each pass is exactly as wide and as tall as its pairs.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    plan = []
    for start in range(0, len(order), batch_size):
        window = order[start : start + batch_size]
        longest = lengths[window[0]]
        if buckets:
            plan.append((window, next(b for b in buckets if b >= longest), batch_size))
        else:
            plan.append((window, longest, len(window)))
    return plan


@dataclass
class Stats:
    requests: int = 0
    pairs: int = 0
    tokens: int = 0
    seconds: float = 0.0
    errors: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class GpuFault(RuntimeError):
    """The GPU stopped working. Nothing in this process can be trusted to fix it."""


class Reranker:
    """Scores (query, document) pairs. One inference at a time."""

    def __init__(self, settings: Settings):
        import openvino as ov
        from tokenizers import Tokenizer

        self.settings = settings
        self.stats = Stats()
        self.broken = False  # set when the GPU faults; /health then fails and the server exits
        self._lock = threading.Lock()
        root = fetch_model(settings.model_id, settings.model_revision, settings.model_dir)
        self._tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        # A pair that is too long loses the end of its document, never the query.
        self._tokenizer.enable_truncation(max_length=settings.max_tokens, strategy="only_second")
        self._tokenizer.no_padding()

        self._core = ov.Core()
        if settings.cache_dir:
            os.makedirs(settings.cache_dir, exist_ok=True)
            self._core.set_property({"CACHE_DIR": settings.cache_dir})
        self._model = self._core.read_model(str(root / "onnx/model.onnx"))
        self._inputs = [i.get_any_name() for i in self._model.inputs]
        self._compiled: dict = {}  # (rows, seq) on the GPU, None for the one dynamic CPU graph
        log.info("openvino %s; devices %s", ov.__version__, self._core.available_devices)

        self.device = "CPU"
        if settings.device in ("AUTO", "GPU"):
            try:
                if settings.openvino_device.split(".")[0] not in self._core.available_devices:
                    raise RuntimeError(f"OpenVINO sees no {settings.openvino_device} device")
                self.device = "GPU"
                self._warm_up()
            except Exception as exc:
                if settings.device == "GPU":
                    raise RuntimeError(f"RERANKER_DEVICE=GPU but the Intel GPU could not be used: {exc}") from exc
                log.warning("no usable Intel GPU (%s); falling back to CPU", exc)
                self._compiled.clear()
                self.device = "CPU"
        if self.device == "CPU":
            self._graph(None)
        log.info("ready: model %s@%s on %s", settings.model_id, settings.model_revision[:12], self.device)

    def _graph(self, shape: tuple[int, int] | None):
        """The compiled graph and its infer request for one input shape, compiled on first use."""
        if shape not in self._compiled:
            started = time.perf_counter()
            if shape is None:
                config = {"PERFORMANCE_HINT": "LATENCY"}
                if self.settings.cpu_threads:
                    config["INFERENCE_NUM_THREADS"] = self.settings.cpu_threads
                compiled = self._core.compile_model(self._model, "CPU", config)
            else:
                model = self._model.clone()
                model.reshape({name: list(shape) for name in self._inputs})
                config = {
                    "PERFORMANCE_HINT": "LATENCY",
                    "INFERENCE_PRECISION_HINT": {"FP16": "f16", "FP32": "f32"}[self.settings.precision],
                }
                compiled = self._core.compile_model(model, self.settings.openvino_device, config)
                log.info("compiled GPU shape %s in %.1fs", shape, time.perf_counter() - started)
            self._compiled[shape] = (compiled, compiled.create_infer_request())
        return self._compiled[shape]

    def _warm_up(self) -> None:
        """Compile every GPU shape now, one after another, instead of during a request."""
        for seq in self.settings.buckets:
            ones = np.ones((self.settings.batch_size, seq), dtype=np.int64)
            out = self._run(ones, ones)
            if not np.all(np.isfinite(out)):
                raise RuntimeError(f"model returned non-finite scores for shape {ones.shape}")

    def _run(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        compiled, request = self._graph(ids.shape if self.device == "GPU" else None)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        started = time.perf_counter()
        out = request.infer({k: v for k, v in feed.items() if k in self._inputs})[compiled.output(0)]
        took = time.perf_counter() - started
        limit = self.settings.batch_timeout
        if self.device == "GPU" and limit and took > limit:
            # Seen before a GPU context died: passes that normally take a fraction of a
            # second suddenly took many seconds, then every one failed.
            raise GpuFault(f"one forward pass took {took:.1f}s (limit {limit:.0f}s, RERANKER_BATCH_TIMEOUT)")
        out = np.asarray(out, dtype=np.float64).reshape(ids.shape[0], -1)
        if out.shape[1] == 1:
            return out[:, 0]
        if out.shape[1] == 2:  # [irrelevant, relevant] heads: log-odds of "relevant"
            return out[:, 1] - out[:, 0]
        raise RuntimeError(f"model returned {out.shape[1]} values per pair; expected 1 or 2")

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Raw relevance logits, one per text, in the order given."""
        if not texts:
            return []
        started = time.perf_counter()
        encodings = self._tokenizer.encode_batch([(query, text) for text in texts])
        lengths = [len(e.ids) for e in encodings]
        buckets = self.settings.buckets if self.device == "GPU" else None
        scores = [0.0] * len(texts)
        try:
            with self._lock:
                for window, seq, rows in plan_batches(lengths, self.settings.batch_size, buckets):
                    ids = np.zeros((rows, seq), dtype=np.int64)
                    mask = np.zeros((rows, seq), dtype=np.int64)
                    for row, i in enumerate(window):
                        ids[row, : lengths[i]] = encodings[i].ids
                        mask[row, : lengths[i]] = 1
                    if rows > len(window):  # fill a fixed-size batch with copies of its first row
                        ids[len(window) :] = ids[0]
                        mask[len(window) :] = mask[0]
                    out = self._run(ids, mask)
                    for row, i in enumerate(window):
                        scores[i] = float(out[row])
        except Exception:
            with self.stats.lock:
                self.stats.errors += 1
            if self.device == "GPU":
                # A failed GPU inference does not heal: the context is gone, and a process
                # that keeps holding it has taken its whole node down with it.
                self.broken = True
            raise
        elapsed = time.perf_counter() - started
        with self.stats.lock:
            self.stats.requests += 1
            self.stats.pairs += len(texts)
            self.stats.tokens += sum(lengths)
            self.stats.seconds += elapsed
        log.info("reranked %d pairs (%d tokens) on %s in %.3fs", len(texts), sum(lengths), self.device, elapsed)
        return scores
