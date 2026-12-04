# hindsight-intel-reranker

A small rerank server that runs [Hindsight](https://github.com/vectorize-io/hindsight)'s
reranker, [`hindsight-ai/hs-rerank-1`](https://huggingface.co/hindsight-ai/hs-rerank-1),
on an Intel GPU, including the integrated GPU of an ordinary Intel desktop or
mini-PC CPU.

Hindsight reranks up to 300 candidates on every recall. On a small CPU that is
most of a recall's time; on the integrated GPU of the same machine it is a
couple of seconds. Hindsight itself only runs its local reranker on CPU or
CUDA, and [Text Embeddings Inference](https://github.com/huggingface/text-embeddings-inference)
has no Intel GPU build. This server fills that gap: it speaks TEI's `/rerank`
API, so Hindsight's existing `tei` provider talks to it with two environment
variables and no change to the Hindsight image.

| 300 real candidates, i5-12600H (Iris Xe, 80 EU) | Time |
|---|---|
| hs-rerank-1 on the integrated GPU, FP16 | 2.2 s |
| hs-rerank-1 on the same machine's CPU, ONNX Runtime, 4 threads | 18.7 s |

Measured with the prototype of this server, in a Kubernetes pod on an SR-IOV
virtual function of the GPU. Scores matched the PyTorch model: the top 40 of
300 were the same documents in the same order.

## Status

**Not ready for use.** On its first real deployment (an SR-IOV virtual function
of an Iris Xe on the `xe` kernel driver, 2026-12-04) the image reranked 300
candidates in about 2 s, as measured above, but after about a minute of
back-to-back requests GPU inference failed: requests slowed, then every one
returned an OpenVINO error, while `/health` stayed green. Both times the
Kubernetes node it ran on was disturbed for several minutes (system pods
restarted). The cause is not known yet.

That image ran ONNX Runtime 1.24.1's OpenVINO provider, which bundles OpenVINO
2025.4.1; the measurements above were made with OpenVINO 2026.5. Since then
the server uses the OpenVINO 2026.5 runtime directly, and it treats a failed or
very slow GPU inference as fatal: `/health` turns 503 and the process exits,
so the container is restarted. Whether the fault is gone has not been tested
yet.

## Run it

Docker, on a host with an Intel GPU:

```bash
docker run -d --name reranker -p 8080:8080 \
  --device /dev/dri \
  --group-add "$(stat -c %g /dev/dri/renderD128)" \
  -e RERANKER_DEVICE=GPU \
  ghcr.io/cbundy/hindsight-intel-reranker:latest
```

The container runs as uid 1000, so it needs the group that owns the render
node. `deploy/docker-compose.yml` is the same thing as a compose file, and
`deploy/kubernetes.yaml` is a Deployment and Service for a cluster with the
[Intel GPU device plugin](https://github.com/intel/intel-device-plugins-for-kubernetes).

The model is inside the image. Nothing is downloaded at start.

Check it:

```bash
curl localhost:8080/info
curl localhost:8080/rerank -H 'Content-Type: application/json' -d '{
  "query": "Which planet is known as the Red Planet?",
  "texts": ["Venus is often called Earth twin.", "Mars is often called the Red Planet."]
}'
```

`/info` and `/health` report `"device": "GPU"` or `"CPU"`.

## Point Hindsight at it

```bash
HINDSIGHT_API_RERANKER_PROVIDER=tei
HINDSIGHT_API_RERANKER_TEI_URL=http://reranker:8080
```

Scores are the same scale as Hindsight's built-in reranker: the server returns
`sigmoid(logit)`, and Hindsight uses scores that are already between 0 and 1
as they are. Thresholds such as `min_scores.reranker` keep their meaning.

Hindsight's knowledge-bank search takes a Cohere-style reranker
(`HINDSIGHT_API_KB_RERANKER_URL`); the server answers that API too, on
`/v1/rerank`. That path has only been tested against the API's shape, not with
Hindsight.

## API

| | |
|---|---|
| `POST /rerank` | TEI. `{"query", "texts", "raw_scores"?, "return_text"?}` gives `[{"index", "score"}]`, best first. `raw_scores: true` returns logits. |
| `POST /v1/rerank`, `/v2/rerank` | Cohere. `{"query", "documents", "top_n"?, "return_documents"?}` gives `{"results": [{"index", "relevance_score"}]}`. |
| `GET /info` | Model id and revision, maximum input length, device. |
| `GET /health` | 200 once the model is loaded and the GPU graphs are compiled; 503 after a GPU fault. |
| `GET /metrics` | Prometheus counters: requests, pairs, tokens, seconds, errors, and `reranker_gpu`. |

There is no authentication. Keep it on a private network.

## Settings

| Variable | Default | |
|---|---|---|
| `RERANKER_DEVICE` | `AUTO` | `GPU`: fail at start without a usable Intel GPU. `CPU`: never use one. `AUTO`: use it if it works, else CPU with a warning. |
| `RERANKER_BUCKETS` | `96,160,256,512,1024` | Sequence lengths the GPU graphs are compiled for. The largest is the token limit for a query and document together; longer documents are cut at the end. Each one costs about 240 MB of GPU memory and 2 s at startup. |
| `RERANKER_BATCH_SIZE` | `16` | Pairs per forward pass. |
| `RERANKER_PRECISION` | `FP16` | GPU inference precision, `FP16` or `FP32`. |
| `RERANKER_OPENVINO_DEVICE` | `GPU` | OpenVINO device name, for example `GPU.1` on a machine with two GPUs. |
| `RERANKER_CPU_THREADS` | `0` | Threads on CPU; 0 lets OpenVINO choose. |
| `RERANKER_BATCH_TIMEOUT` | `10` | Seconds. A GPU forward pass slower than this is a GPU fault; 0 disables the check. |
| `RERANKER_EXIT_ON_FAULT` | `true` | Exit after a GPU fault so the container is restarted. |
| `RERANKER_CACHE_DIR` | unset | OpenVINO model cache for the compiled GPU graphs. Off by default: it takes over 100 MB of disk per graph and saves little of the startup time. |
| `RERANKER_MAX_TEXTS` | `1024` | Most texts in one request (HTTP 413 above). |
| `RERANKER_PORT`, `RERANKER_HOST` | `8080`, `0.0.0.0` | |
| `RERANKER_MODEL_DIR` | `/models` | Where `onnx/model.onnx` and `tokenizer.json` are. Missing files are downloaded from `RERANKER_MODEL_ID` at `RERANKER_MODEL_REVISION`. |

## How it works

- The model is the ONNX file its authors publish, read directly by the
  OpenVINO runtime. No conversion step, so the weights are the ones Hindsight
  ships.
- Pairs are tokenized with the model's own `tokenizer.json`, sorted by length
  and scored 16 at a time, so short pairs are not padded to the longest one.
- OpenVINO compiles a GPU graph per input shape, which takes seconds. The
  server only ever uses `batch size x bucket` shapes and compiles all of them
  at startup, one after another, before it listens.
- One inference at a time. Concurrent requests queue.
- A GPU inference that fails, or one forward pass that takes longer than
  `RERANKER_BATCH_TIMEOUT`, is a GPU fault: the request gets HTTP 500, `/health`
  returns 503 and the process exits. A broken GPU context does not recover
  inside the process.

GPU memory: about 1.2 GB for the default shapes on an Iris Xe (estimated from
2.2 GB measured with nine shapes). On an
integrated GPU that is system RAM, and a container's memory limit does not
count it. Larger buckets or batches cost more.

## Other models

Any cross-encoder with an ONNX export and a `tokenizer.json` should work, at
build time (`--build-arg MODEL_ID=... --build-arg MODEL_REVISION=...`) or at
run time with `RERANKER_MODEL_DIR` on a volume. Only hs-rerank-1 is tested.
To follow a new hs-rerank-1 release, change the revision in `Dockerfile` and
`reranker/engine.py`.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest                                   # unit and API tests
RERANKER_MODEL_DIR=$PWD/models .venv/bin/pytest    # also the real model, on CPU
RERANKER_MODEL_DIR=$PWD/models .venv/bin/python -m reranker
python scripts/bench.py http://localhost:8080 pairs.json
```

The model tests run the GPU code path (one compiled graph per fixed shape) on
OpenVINO's CPU device, so they need no GPU.

## License

MIT. The model is published by Hindsight AI under the MIT license.
