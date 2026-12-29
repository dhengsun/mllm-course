"""Ablate the visual channel while keeping metadata and textual representations fixed."""

from pathlib import Path
from contextlib import closing
from unittest.mock import patch
import json
import numpy as np
import torch
from evaluation.run import table
from evaluation.compare_v23 import evaluate
from paper.sdk import Library
from paper import figures


def main():
    torch.set_num_threads(4)
    root = Path("cache/search_lab/region_index")
    root.mkdir(parents=True, exist_ok=True)
    with closing(Library("cache/v2-full")) as lib:
        with np.load(root.parent / "visual_v2.npz") as vectors:
            mapped = dict(zip(vectors["ids"], vectors["crop"]))
        for item in lib.items():
            if "document_id" not in item:
                continue
            uid = item["document_id"]
            with np.load(figures.cachefile(lib, uid)) as base:
                rows = json.loads(str(base["rows"]))
                keys = [
                    Path(item["path"]).stem + ":" + r["figure_id"].split(":", 1)[1]
                    for r in rows
                ]
                np.savez(
                    root / (uid + ".npz"),
                    rows=base["rows"],
                    text=base["text"],
                    vision=np.stack([mapped[k] for k in keys]),
                )
        with patch.object(figures, "cachefile", lambda lib, uid: root / (uid + ".npz")):
            test = [
                q
                for q in table(Path("evaluation/v2.tsv"))
                if q["split"] == "test" and q["id"][0] == "F"
            ]
            rows = [evaluate(lib, q, "hybrid", {}) for q in test]
            print(
                "region hybrid",
                len(rows),
                sum(r["hit1"] for r in rows),
                sum(r["hit5"] for r in rows),
                sum(r["rr10"] for r in rows) / len(rows),
            )


if __name__ == "__main__":
    main()
