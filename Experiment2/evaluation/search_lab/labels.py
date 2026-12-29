"""Development probes transcribed from the visible labels, not blind evaluation."""

from contextlib import closing
from unittest.mock import patch
from pathlib import Path
from paper import region_index
from paper.sdk import Library
from evaluation.run import table
from .region_search import ROOT


def main():
    expected = {x["id"]: x for x in table(Path("evaluation/v2.tsv"))}
    with (
        closing(Library("cache/v2-full")) as lib,
        patch.object(
            region_index, "index_path", lambda lib, uid: ROOT / (uid + ".regions2.npz")
        ),
    ):
        for q in table(Path(__file__).with_suffix(".tsv")):
            e = expected[q["id"]]
            ranks = []
            for mode in ("lexical", "labels"):
                rows = lib.search_figures(q["query"], {"mode": mode})["results"]
                ranks.append(
                    next(
                        (
                            x["rank"]
                            for x in rows
                            if Path(x["path"]).stem == e["target"]
                            and x["page"] == int(e["page"])
                            and x["figure_id"].partition(":")[2] == e["evidence"]
                        ),
                        None,
                    )
                )
            print(q["id"], *ranks, flush=True)


if __name__ == "__main__":
    main()
