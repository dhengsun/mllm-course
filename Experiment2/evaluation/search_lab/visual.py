"""Re-encode detected regions without changing the page-vector baseline."""

import json
import numpy as np
import pymupdf
from PIL import Image
from pathlib import Path
from contextlib import closing
from paper import figures, models
from paper.sdk import Library
from evaluation.run import table
from .native import locate
import torch


def main():
    torch.set_num_threads(4)
    dest = Path("cache/search_lab/visual_v2.npz")
    if not dest.exists():
        ids = []
        page = []
        crop = []
        images = []
        indices = []
        with closing(Library("cache/v2-full")) as lib:
            for x in lib.items():
                if "document_id" not in x:
                    continue
                uid = x["document_id"]
                with (
                    np.load(figures.cachefile(lib, uid)) as f,
                    pymupdf.open(x["path"]) as doc,
                ):
                    for r, v in zip(json.loads(str(f["rows"])), f["vision"]):
                        p = doc[r["page"] - 1]
                        box = locate(p, r["source"], r["number"])
                        ids.append(
                            Path(x["path"]).stem + ":" + r["figure_id"].split(":", 1)[1]
                        )
                        page.append(v)
                        crop.append(v)
                        if box:
                            pix = p.get_pixmap(
                                clip=box, matrix=pymupdf.Matrix(1.3, 1.3)
                            )
                            images.append(
                                Image.frombytes(
                                    "RGB", (pix.width, pix.height), pix.samples
                                )
                            )
                            indices.append(len(ids) - 1)
                if len(images) >= 36:
                    for i, vec in zip(indices, models.encode(images, "image")):
                        crop[i] = vec
                    images = []
                    indices = []
                    print(len(ids), flush=True)
        if images:
            for i, vec in zip(indices, models.encode(images, "image")):
                crop[i] = vec
        np.savez(dest, ids=ids, page=page, crop=crop)
    with np.load(dest) as f:
        print(len(f["ids"]), sum((f["page"] != f["crop"]).any(axis=1)))
        for q in table(Path("evaluation/v2.tsv")):
            if q["id"][0] != "F":
                continue
            vec = models.encode([q["query"]], "caption")[0]
            mask = np.array([":" + q["task"] + ":" in i for i in f["ids"]])

            def rank(k):
                order = f["ids"][mask][np.argsort(-(f[k][mask] @ vec))]
                return list(order).index(q["target"] + ":" + q["evidence"]) + 1

            print(q["id"], rank("page"), rank("crop"))


if __name__ == "__main__":
    main()
