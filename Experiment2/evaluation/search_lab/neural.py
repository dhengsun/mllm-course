"""Offline evaluation of Qwen3-Reranker-0.6B, five candidates per query."""

import json
import time
import statistics
import resource
from pathlib import Path
import torch
from paper.reranker import load, scores
from .rank import report

BASE = Path("cache/search_lab")
ROOT = BASE / "qwen"


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    data = json.loads((BASE / "candidates.json").read_text())
    load(ROOT)
    for row in data:
        start = time.perf_counter()
        docs = row["docs"][:5]
        for d, v in zip(docs, scores(ROOT, row["query"], docs), strict=True):
            d["rerank"] = v
        row["seconds"] = time.perf_counter() - start
        print(row["id"], round(row["seconds"], 2), flush=True)
        if row["id"].endswith("0"):
            (BASE / "progress.json").write_text(json.dumps(data))
    (BASE / "neural.json").write_text(json.dumps(data))
    report(data, ["base", "adaptive", "rerank"])
    print("median seconds/query", statistics.median(r["seconds"] for r in data))
    print("maxrss", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()
