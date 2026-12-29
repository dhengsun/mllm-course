"""Separate 20-candidate page experiment. Do not mix with full-library results."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from paper import models, ocr, figures
from paper.sdk import Library, render
from paper.documents import words
from .run import write, table


def run(cfg, out):
    lib = Library(cfg["library"])
    questions = [x for x in table(Path("evaluation/v2.tsv")) if x["id"].startswith("F")]
    targets = {x["target"] + ":" + x["evidence"] for x in questions}
    candidates = {}
    for item in lib.items():
        uid = item.get("document_id")
        if not uid:
            continue
        with np.load(figures.cachefile(lib, uid), allow_pickle=False) as data:
            for i, row in enumerate(json.loads(str(data["rows"]))):
                key = Path(item["path"]).stem + ":" + row["figure_id"].partition(":")[2]
                candidates[key] = (row, data["vision"][i])
    keys = sorted(targets | set(sorted(candidates.keys() - targets)[:10]))
    assert len(keys) == 20 and targets <= candidates.keys()
    panels = []
    for key in keys:
        row = candidates[key][0]
        raw = render(lib.path(row["document_id"]), row["page"], size=1080)
        start = perf_counter()
        lines = ocr.recognize(raw)
        panels.append(
            dict(
                key=key,
                page=row["page"],
                ocr=" ".join(x["text"] for x in lines if x["confidence"] >= 0.55),
                caption=row["caption"],
                seconds=perf_counter() - start,
            )
        )
        print(key, flush=True)
    predictions = []
    for q in questions:
        query = q["query"]
        vector = models.encode([query], "caption")[0]
        terms = set(words(query).split())
        scores = np.array([candidates[k][1] @ vector for k in keys])
        fused = np.zeros(len(keys))
        for channel in ["vision", "ocr", "caption"]:
            if channel != "vision":
                scores = np.array(
                    [len(terms.intersection(words(x[channel]).split())) for x in panels]
                )
            for rank, idx in enumerate(np.argsort(-scores, kind="stable"), 1):
                if channel == "vision" or scores[idx] > 0:
                    fused[idx] += 1 / (60 + rank)
            ranking = [keys[i] for i in np.argsort(-fused, kind="stable")]
            predictions.append(
                dict(
                    id=q["id"],
                    split=q["split"],
                    stage=channel,
                    rank=ranking.index(q["target"] + ":" + q["evidence"]) + 1,
                    top5=ranking[:5],
                )
            )
    write(
        out / "panels.json",
        dict(
            samples=[
                dict(key=x["key"], page=x["page"], seconds=x["seconds"]) for x in panels
            ],
            predictions=predictions,
        ),
    )
    lib.close()


if __name__ == "__main__":
    cfg = json.loads(Path("evaluation/v2.json").read_text())
    run(cfg, Path(cfg["results"]))
