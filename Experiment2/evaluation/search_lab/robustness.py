"""One deterministic, partially clipped, compressed region per paper. Exclude hand probes."""

import io
import json
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageOps
from paper import region_index
from paper.sdk import Library, render
from evaluation.run import table
from .region_search import ROOT


def main():
    torch.set_num_threads(4)
    excluded = {
        (x["target"], x["evidence"])
        for x in table(Path("evaluation/v2.tsv"))
        if x["id"].startswith("F")
    }
    samples = []
    with (
        closing(Library("cache/v2-full")) as lib,
        patch.object(
            region_index, "index_path", lambda lib, uid: ROOT / (uid + ".regions2.npz")
        ),
    ):
        for doc in lib.items():
            uid = doc.get("document_id")
            if not uid:
                continue
            name = Path(doc["path"]).stem
            with np.load(region_index.index_path(lib, uid)) as data:
                entries = [
                    r
                    for r in json.loads(str(data["rows"]))
                    if (name, r["figure_id"].split(":", 1)[1]) not in excluded
                ]
            if not entries:
                continue
            row = entries[int(uid[:8], 16) % len(entries)]
            raw = render(lib.path(uid), row["page"], size=550, crop=row["crop"])
            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
                crop = im.crop(
                    (int(w * 0.09), int(h * 0.04), int(w * 0.96), int(h * 0.90))
                )
                image = ImageOps.expand(crop, border=6, fill="white")
                image.thumbnail((360, 300))
                buf = io.BytesIO()
                image.save(buf, "JPEG", quality=55)
            result = lib.search_screenshot(buf.getvalue())
            rank = next(
                (
                    x["rank"]
                    for x in result["results"]
                    if x["figure_id"] == row["figure_id"] and x["page"] == row["page"]
                ),
                None,
            )
            samples.append(
                dict(
                    paper=name,
                    object=row["figure_id"].split(":", 1)[1],
                    page=row["page"],
                    rank=rank,
                )
            )
    print(
        len(samples),
        sum(x["rank"] == 1 for x in samples),
        sum((x["rank"] or 99) <= 5 for x in samples),
    )
    Path("results/search_lab/robustness.json").write_text(
        json.dumps(samples, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
