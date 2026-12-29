from paper.retrieval import prototypes, route
from paper import models

if __name__ == "__main__":
    from evaluation.run import table
    from pathlib import Path
    import torch

    torch.set_num_threads(4)
    rows = [
        x for x in table(Path("evaluation/v2.tsv")) if x["split"] == "test"
    ] + table(Path("evaluation/search_lab/queries.tsv"))
    sims = models.encode([x["query"] for x in rows], "query") @ prototypes().T
    for k, target in zip("PIFN", ["search", "image", "figure", "search"]):
        idx = [i for i, x in enumerate(rows) if x["id"][0] == k]
        print(k, len(idx), sum(route(rows[i]["query"], sims[i]) == target for i in idx))
