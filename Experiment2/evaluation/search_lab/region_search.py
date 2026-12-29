"""Build derived files in a lab-only directory and exercise the production search."""

from contextlib import closing
from pathlib import Path
from unittest.mock import patch
import torch
from paper import region_index
from paper.sdk import Library
from .screenshots import queries

ROOT = Path("cache/search_lab")


def main():
    torch.set_num_threads(4)
    with (
        closing(Library("cache/v2-full")) as lib,
        patch.object(
            region_index, "index_path", lambda lib, uid: ROOT / (uid + ".regions2.npz")
        ),
    ):
        print(region_index.build_regions(lib), flush=True)
        for q, blob in queries():
            result = lib.search_screenshot(blob, 10)
            rank = next(
                (
                    x["rank"]
                    for x in result["results"]
                    if Path(x["path"]).stem == q["target"]
                    and x["page"] == int(q["page"])
                    and x["figure_id"].split(":", 1)[1] == q["evidence"]
                ),
                None,
            )
            print(
                q["id"],
                rank,
                result["candidate_documents"],
                result["elapsed_ms"],
                flush=True,
            )


if __name__ == "__main__":
    main()
