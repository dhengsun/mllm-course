"""Compare automatic routing, explicit untyped figures and type-filtered lookup."""

from pathlib import Path
from contextlib import closing
from unittest.mock import patch
import json
import torch
from evaluation.run import table
from paper.sdk import Library
from paper import region_index
from .region_search import ROOT


def run(lib, queries):
    rows = []
    for q in queries:
        row = {"id": q["id"]}
        for mode in ("auto", "figures", "typed"):
            snap = (
                lib.retrieve(q["query"])
                if mode == "auto"
                else lib.search_figures(
                    q["query"], {"source": q["task"]} if mode == "typed" else {}
                )
            )
            row[mode] = next(
                (
                    x["rank"]
                    for x in snap["results"]
                    if Path(x["path"]).stem == q["target"]
                    and x.get("figure_id", "").partition(":")[2] == q["evidence"]
                    and x["page"] == int(q["page"])
                ),
                None,
            )
        print(row, flush=True)
        rows.append(row)
    return rows


def main():
    torch.set_num_threads(4)
    queries = [
        x
        for x in table(Path("evaluation/v2.tsv"))
        if x["id"].startswith("F") and x["split"] == "test"
    ]
    with (
        closing(Library("cache/v2-full")) as lib,
        patch.object(
            region_index, "index_path", lambda lib, uid: ROOT / (uid + ".regions2.npz")
        ),
    ):
        rows = run(lib, queries)
    (ROOT / "figures.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
