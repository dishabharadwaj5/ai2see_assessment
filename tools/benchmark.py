#!/usr/bin/env python3
"""Cold start (new process, one query) and warm latency (1 warm-up, then 3 timed passes).

Nothing is cached between queries except the loaded model and frame embeddings.
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from main import Searcher  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--index", required=True)
p.add_argument("--queries", default=str(ROOT / "queries.json"))
p.add_argument("--passes", type=int, default=3)
a = p.parse_args()
queries = json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))

cold = []
with tempfile.TemporaryDirectory() as d:
    one = Path(d) / "q.json"
    one.write_text(json.dumps(queries[:1]))
    for _ in range(3):
        t = time.perf_counter()
        subprocess.run([sys.executable, str(ROOT / "main.py"), "search", "--index", a.index,
                        "--queries", str(one), "--out", str(Path(d) / "a.json")],
                       check=True, capture_output=True)
        cold.append(time.perf_counter() - t)

s = Searcher(a.index)  # model on CPU or GPU; texts() returns numpy, so GPU work is finished
for q in queries:
    s.query(q["id"], q["text"])
warm = []
for _ in range(a.passes):
    for q in queries:
        t = time.perf_counter()
        s.query(q["id"], q["text"])
        warm.append(1000 * (time.perf_counter() - t))
print(json.dumps({"cold_start_s_median_of_3": round(float(np.median(cold)), 2),
                  "warm_samples": len(warm),
                  "warm_median_ms": round(float(np.median(warm)), 1),
                  "warm_p95_ms": round(float(np.percentile(warm, 95)), 1)}, indent=2))
