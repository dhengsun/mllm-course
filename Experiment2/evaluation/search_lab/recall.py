"""Freeze candidates before comparing rankers. Run from Experiment2."""

import json
from pathlib import Path
from contextlib import closing
from evaluation.run import table
from paper.sdk import Library
import torch

BASE = Path("cache/search_lab")


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    data = []
    with closing(Library("cache/v2-full")) as lib:
        for filename in ["v2", "heldout", "search_lab/queries"]:
            for x in table(Path("evaluation") / (filename + ".tsv")):
                if x["id"][0] not in "PHN" or x.get("task") == "within":
                    continue
                rows = lib.search_papers(x["query"], limit=10)["results"]
                docs = [
                    dict(
                        id=Path(r["path"]).stem,
                        title=r["title"],
                        ranks=r["channel_ranks"],
                        exact=r["exact"],
                        texts=[m["text"][:550] for m in r["matches"]],
                    )
                    for r in rows
                ]
                data.append(dict(**x, docs=docs))
            (BASE / "candidates.json").write_text(json.dumps(data, ensure_ascii=False))
            print(filename, len(data), flush=True)


if __name__ == "__main__":
    main()
