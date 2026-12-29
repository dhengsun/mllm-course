"""Compare lightweight rank fusion with the fixed top ten on identical queries."""

import json
from pathlib import Path


from paper.retrieval import score


def evaluate(rows, method):
    scores = []
    for row in rows:
        docs = row["docs"]
        if method == "adaptive":
            docs = (
                sorted(
                    docs[:5],
                    key=lambda d: (d["exact"], score(row["query"], d["ranks"])),
                    reverse=True,
                )
                + docs[5:]
            )
        elif method == "rerank":
            docs = (
                sorted(docs[:5], key=lambda d: (d["exact"], d["rerank"]), reverse=True)
                + docs[5:]
            )
        scores.append(
            next(
                (
                    i
                    for i, d in enumerate(docs, 1)
                    if d["id"] in row["target"].split(",")
                ),
                99,
            )
        )
    return [
        len(scores),
        sum(r == 1 for r in scores),
        sum(r <= 5 for r in scores),
        round(sum(1 / r for r in scores if r <= 10) / len(scores), 4),
    ]


def report(data, methods):
    for k in ["P", "H", "N"]:
        rows = [x for x in data if x["id"][0] == k and x.get("split") != "dev"]
        for m in methods:
            print(k, m, evaluate(rows, m))


if __name__ == "__main__":
    report(
        json.loads(Path("cache/search_lab/candidates.json").read_text()),
        ["base", "adaptive"],
    )
