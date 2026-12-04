# Performance findings

What was measured while building this server, and why it ended up running one
dynamic-shape graph on the GPU. Everything here comes from one homelab over
one day (2026-12-04): treat the numbers as an account of what happened on
this hardware, not as a benchmark of Intel GPUs in general.

## Summary

| Reranking 300 candidates for one Hindsight recall | Time |
|---|---|
| Hindsight's built-in reranker on CPU, MiniLM, as shipped | 27 s |
| Hindsight's built-in reranker on CPU, hs-rerank-1 (the 1.x default) | about 45 s |
| hs-rerank-1 on CPU with ONNX Runtime, 4 threads | 18.7 s |
| hs-rerank-1 on the integrated GPU, five fixed shapes | 1.75-1.8 s |
| **hs-rerank-1 on the integrated GPU, one dynamic-shape graph** | **1.3-1.5 s** |

## Hardware and software

- Three identical mini PCs, each an Intel Core i5-12600H (4 performance and
  8 efficiency cores) with its integrated Iris Xe GPU (Alder Lake-P, 80
  execution units, PCI id `8086:46a6`). No discrete GPU anywhere.
- Proxmox VE 9 on each. The iGPU is split into four SR-IOV virtual functions
  with the in-kernel `xe` driver; one virtual function is passed through to a
  VM on each host.
- The VMs are Talos Linux Kubernetes nodes (kernel 6.18, `xe` driver in the
  guest too), 4 vCPUs and 12 to 16 GB of RAM each. GPU memory is ordinary
  system RAM, and Kubernetes does not count it against a pod.
- The GPU reaches pods through the Intel GPU device plugin (v0.37.1) as
  `gpu.intel.com/xe`.
- Hindsight 1.3.1, one pod with a 4-CPU limit, embedded PostgreSQL.
- This server: OpenVINO 2026.5.0, Intel compute runtime 26.35.39758.10,
  FP16 inference on the GPU.

The workload is real: 300 candidates that Hindsight sent to its reranker for
one recall against a bank of coding-agent memories. A query and candidate
together are 92 to 110 tokens at the median and about 700 at the longest;
the 300 pairs add up to 37,000 to 42,000 tokens.

## CPU: Hindsight's built-in reranker

Hindsight's `local` provider runs the model in-process with PyTorch
(sentence-transformers). These are the reranking phase of a recall, 300
candidates.

| Model | Where | Time |
|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Hindsight pod, 4-CPU limit | 27 s (24-28 s) |
| `hindsight-ai/hs-rerank-1` | Hindsight pod, 4-CPU limit | about 45 s |

The 45 s figure is from Hindsight's own metrics right after the upgrade to
1.3.1, which made hs-rerank-1 the default; it is what started this work.

The same 300 pairs replayed outside Hindsight, in a pod on the same CPU model
but limited to 2 cores, so roughly twice as slow as 4 free cores would be:

| Runtime, 2 cores | MiniLM | hs-rerank-1 |
|---|---|---|
| PyTorch the way Hindsight's `local` provider calls it | 27 s | 58 s |
| PyTorch with pairs sorted by length first ("bucket batching") | 10 s | 19 s |
| ONNX Runtime, pairs sorted by length | 14 s | 24 s |

Two things follow. Most of the CPU time as shipped is padding: Hindsight
batches 32 pairs in arrival order and pads each batch to its longest pair, so
`HINDSIGHT_API_RERANKER_LOCAL_BUCKET_BATCHING=true` alone is a 2.7 to 3 times
speed-up. And even with that, hs-rerank-1 does not get near a few seconds on
this CPU: the best CPU result for it on a cluster node was 18.7 s (ONNX
Runtime, 4 threads, one run).

Cutting the candidates also works, linearly: with bucket batching and
`HINDSIGHT_API_RERANKER_MAX_CANDIDATES=150`, MiniLM took 5.4 to 6.8 s.

## GPU: getting it to work

| Step | Result |
|---|---|
| Prototype: ONNX Runtime 1.30 with OpenVINO 2026.5 (a build borrowed from another project), nine fixed shapes | 2.2 s per 300, 0.9 GB of GPU memory. Never run for more than about 30 s at a time. |
| First image: ONNX Runtime 1.24.1 from PyPI, which bundles OpenVINO 2025.4.1 | 2.0 s, then a fault after about 55 s of back-to-back requests: runs slowed to 8 s, then every inference failed. GPU memory fell from 890 to 390 MB beforehand. Twice the node's system pods restarted for several minutes. |
| OpenVINO 2026.5 directly, nine fixed shapes | 2.2 GB of GPU memory: each compiled shape holds its own copy of the weights, about 240 MB. |
| OpenVINO 2026.5 directly, five fixed shapes | 1.8 s, 1.23 GB. 100 back-to-back requests (193 s) without a fault, GPU memory flat. |

Under that continuous load the GPU was awake 99 % of the time at its maximum
1400 MHz. After about two minutes the host reported the GPU as throttled
(87 C) and requests slowed from 1.8 s to 2.0-2.5 s. A real recall is one
burst of under two seconds.

Scores were checked against the PyTorch model at each step: the top 40 of
300 were the same documents, and the largest difference was about 0.1 logits
(the ONNX export stores its vocabulary table as 8-bit integers).

## Fixed shapes: the trade-off

A GPU graph compiled for a fixed input size is fast, but every pair has to be
padded up to one of the sizes, and padding is computed like real text. More
sizes mean less padding and more memory:

| Fixed lengths | Tokens processed for 36,662 real ones | GPU memory |
|---|---|---|
| 1024 | 8.5 times | 0.25 GB |
| 256, 1024 | 2.8 times | 0.5 GB |
| 128, 384, 1024 | 2.0 times | 0.75 GB |
| 128, 256, 512, 1024 | 1.8 times | 1.0 GB |
| 96, 160, 256, 512, 1024 | 1.7 times | 1.23 GB |
| nine from 64 to 1024 | 1.4 times | 2.2 GB |

The padding column is computed for one recall. Memory is 247 MB per shape,
measured at five and nine shapes. Only those two were run on the GPU.

## Dynamic shape: what replaced it

One graph compiled for any batch of up to 16 rows and up to 1024 tokens keeps
a single copy of the weights, so the lengths can be as fine as you like. Same
GPU, same 300 candidates, one process per row:

| Configuration | Time per request | GPU memory | Container RAM |
|---|---|---|---|
| Five fixed shapes | 1.75 s | 1,177 MB | 987 MB |
| Dynamic, the same five lengths | 2.09 s | 734 MB | 782 MB |
| Dynamic, lengths rounded up to 64 | 1.61 s | 713 MB | 778 MB |
| **Dynamic, lengths rounded up to 32** | **1.51 s** | **713 MB** | **784 MB** |
| Dynamic, lengths rounded up to 16 | 1.49 s | 713 MB | 769 MB |
| Dynamic, exact lengths | 1.35 s | 712 MB | grows |
| Dynamic, exact lengths, unbounded dimensions | 1.56 s | | |
| Dynamic, exact lengths, batch 32 or batch 8 | 1.7-2.1 s | more | |

- With the same lengths the dynamic graph is 19 % slower than fixed ones. It
  wins because finer lengths cost it nothing: 47,104 tokens processed at a
  step of 32, against 60,928 with five fixed shapes.
- Exact lengths are the fastest, but each new length left something cached on
  the host: over 130 requests the container's RAM rose from 778 to 1,064 MB.
  Rounding up to a multiple of 32 limits the GPU to 32 distinct lengths, and
  RAM stayed flat.
- Giving the graph bounds (rows up to 16, length up to 1024) was faster than
  leaving both dimensions open. A batch of 16 beat 8 and 32.
- Scores: largest difference from the fixed-shape run 0.06 logits; top 40
  the same documents, top 10 in the same order.

Soaks, 130 requests back to back cycling through ten different recalls of
300 candidates (about three minutes), no fault in either:

| | Median | 95th percentile | GPU memory | Container RAM |
|---|---|---|---|---|
| Exact lengths | 1.19 s | 1.37 s | flat, 713 MB | 778 -> 1,064 MB |
| Rounded up to 32 | 1.29 s | 1.49 s | flat, 725 MB | flat, 812 MB |

GPU memory in these two tables is what the process reads for itself from the
kernel. The node's exporter reports more for the same pods (819 MB for the
dynamic graph, 1,234 MB for five fixed shapes); the difference between the
two setups is the same either way.

So the default is `RERANKER_GPU_SHAPES=dynamic` with `RERANKER_LENGTH_STEP=32`
and `RERANKER_BATCH_SIZE=16`. Against five fixed shapes that is about a fifth
less time per recall, about 0.4 GB less GPU memory, and a 5 s start instead
of 9 s. `static` remains as an option.

## Calling it from Hindsight

Hindsight's `tei` provider splits a recall's candidates into requests of 128
and sends them at once. The server then sorts each request by length on its
own, which pads more: 2.9 s for 300 candidates in three requests against
1.8 s in one (five fixed shapes). `HINDSIGHT_API_RERANKER_TEI_BATCH_SIZE=512`
sends one request per recall. With that, twelve recalls of 300 candidates
spent 1.3 to 2.1 s reranking, median 1.9 s, on five fixed shapes.

## What was not tested

- Any other GPU, driver or host: one Iris Xe model, as an SR-IOV virtual
  function on `xe`. No bare-metal run, no `i915`, no Arc.
- Long runs. The soaks are about three minutes.
- Several recalls at once. The server takes one inference at a time.
- Other models, and pairs longer than about 700 tokens.
- Why OpenVINO 2025.4.1 faulted. The kernel log of that node was never read.
