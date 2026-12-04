"""Time a running server: POST one rerank request several times.

usage: bench.py <url> <pairs.json> [runs]     pairs.json: {"query": str, "docs": [str]}
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

url, path = sys.argv[1].rstrip("/"), sys.argv[2]
runs = int(sys.argv[3]) if len(sys.argv) > 3 else 5
pairs = json.loads(Path(path).read_text())
body = json.dumps({"query": pairs["query"], "texts": pairs["docs"]}).encode()
info = json.load(urllib.request.urlopen(f"{url}/info"))
times = []
for _ in range(runs):
    req = urllib.request.Request(f"{url}/rerank", data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    urllib.request.urlopen(req, timeout=600).read()
    times.append(time.perf_counter() - started)
print(
    f"{info['model_id']} on {info['device']}: {len(pairs['docs'])} texts, "
    f"best {min(times):.2f}s, median {sorted(times)[len(times) // 2]:.2f}s over {runs} runs"
)
