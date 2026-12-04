"""Model loading, batching and scoring.

The model runs in ONNX Runtime: through the OpenVINO execution provider on an Intel
GPU, or the plain CPU provider. The GPU only gets a fixed set of input shapes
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
    buckets: tuple[int, ...] = (64, 96, 128, 192, 256, 384, 512, 768, 1024)
    cpu_threads: int = 0  # 0 = let ONNX Runtime decide
    cache_dir: str = "/cache"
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
            cache_dir=_env("CACHE_DIR", d.cache_dir),
            max_texts=int(_env("MAX_TEXTS", str(d.max_texts))),
            host=_env("HOST", d.host),
            port=int(_env("PORT", str(d.port))),
        )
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


class Reranker:
    """Scores (query, document) pairs. One inference at a time."""

    def __init__(self, settings: Settings):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.settings = settings
        self.stats = Stats()
        self._lock = threading.Lock()
        root = fetch_model(settings.model_id, settings.model_revision, settings.model_dir)
        self._tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        # A pair that is too long loses the end of its document, never the query.
        self._tokenizer.enable_truncation(max_length=settings.max_tokens, strategy="only_second")
        self._tokenizer.no_padding()
        model_path = str(root / "onnx/model.onnx")

        self.device = "CPU"
        self._session = None
        if settings.device in ("AUTO", "GPU"):
            try:
                self._session = self._gpu_session(ort, model_path)
                self.device = "GPU"
                self._warm_up()
            except Exception as exc:
                if settings.device == "GPU":
                    raise RuntimeError(f"RERANKER_DEVICE=GPU but the Intel GPU could not be used: {exc}") from exc
                log.warning("no usable Intel GPU (%s); falling back to CPU", exc)
                self._session = None
                self.device = "CPU"
        if self._session is None:
            self._session = self._cpu_session(ort, model_path)
        self._inputs = {i.name for i in self._session.get_inputs()}
        log.info("ready: model %s@%s on %s", settings.model_id, settings.model_revision[:12], self.device)

    def _options(self, ort):
        so = ort.SessionOptions()
        if self.settings.cpu_threads:
            so.intra_op_num_threads = self.settings.cpu_threads
        so.inter_op_num_threads = 1
        # Idle worker threads otherwise spin between ops and burn a CPU quota.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return so

    def _cpu_session(self, ort, model_path):
        return ort.InferenceSession(model_path, sess_options=self._options(ort), providers=["CPUExecutionProvider"])

    def _gpu_session(self, ort, model_path):
        if "OpenVINOExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("this onnxruntime build has no OpenVINO execution provider")
        opts = {"device_type": self.settings.openvino_device, "precision": self.settings.precision}
        if self.settings.cache_dir:
            os.makedirs(self.settings.cache_dir, exist_ok=True)
            opts["cache_dir"] = self.settings.cache_dir
        session = ort.InferenceSession(
            model_path, sess_options=self._options(ort), providers=[("OpenVINOExecutionProvider", opts)]
        )
        if "OpenVINOExecutionProvider" not in session.get_providers():
            raise RuntimeError(f"OpenVINO provider not active (got {session.get_providers()})")
        return session

    def _warm_up(self) -> None:
        """Compile every GPU shape now, one after another, instead of during a request."""
        self._inputs = {i.name for i in self._session.get_inputs()}
        for seq in self.settings.buckets:
            started = time.perf_counter()
            ones = np.ones((self.settings.batch_size, seq), dtype=np.int64)
            out = self._run(ones, ones)
            if not np.all(np.isfinite(out)):
                raise RuntimeError(f"model returned non-finite scores for shape {ones.shape}")
            log.info("compiled GPU shape %s in %.1fs", ones.shape, time.perf_counter() - started)

    def _run(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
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
            raise
        elapsed = time.perf_counter() - started
        with self.stats.lock:
            self.stats.requests += 1
            self.stats.pairs += len(texts)
            self.stats.tokens += sum(lengths)
            self.stats.seconds += elapsed
        log.info("reranked %d pairs (%d tokens) on %s in %.3fs", len(texts), sum(lengths), self.device, elapsed)
        return scores
