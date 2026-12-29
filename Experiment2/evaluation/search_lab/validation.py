"""Post-selection natural-language validation; no query tuning on this split."""

from pathlib import Path
from contextlib import closing
import os
import json
from evaluation.run import table
from paper.sdk import Library
import torch
from time import perf_counter
import statistics


def main(filename=None):
    torch.set_num_threads(4)
    report = []
    with closing(Library("cache/v2-full")) as lib:
        for q in table(Path(__file__).with_name("validation.tsv")):
            row = {"id": q["id"]}
            for method, fn in [("baseline", lib.search_papers), ("auto", lib.retrieve)]:
                start = perf_counter()
                result = fn(q["query"])
                row[method] = next(
                    (
                        r["rank"]
                        for r in result["results"]
                        if Path(r["path"]).stem == q["target"]
                    ),
                    None,
                )
                row[method + "_ms"] = round((perf_counter() - start) * 1000)
            row["targets"] = result["targets"]
            report.append(row)
    for method in ("baseline", "auto"):
        ranks = [row[method] or 99 for row in report]
        print(
            method,
            sum(r == 1 for r in ranks),
            sum(r <= 5 for r in ranks),
            sum(1 / r for r in ranks if r <= 10) / len(ranks),
            statistics.median(x[method + "_ms"] for x in report[1:]),
        )
    filename = filename or (
        "qwen.json" if os.environ.get("PAPYRA_RERANKER_PATH") else "validation.json"
    )
    (Path("results/search_lab") / filename).write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
