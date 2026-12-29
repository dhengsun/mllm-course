"""Retrieve manually cropped, rescaled JPEG screenshots, without paper or type hints."""

import io
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from paper import models
from .regions import samples


def queries():
    for q, page, box in samples():
        pix = page.get_pixmap(clip=box, dpi=133)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        image.thumbnail((480, 350))
        stream = io.BytesIO()
        image.save(stream, format="JPEG", quality=70)
        yield q, stream.getvalue()


def main():
    torch.set_num_threads(4)
    qs, blobs = zip(*queries())
    vectors = models.encode([Image.open(io.BytesIO(b)) for b in blobs], "image")
    with np.load(Path("cache/search_lab/visual_v2.npz")) as data:
        for q, vec in zip(qs, vectors):
            target = q["target"] + ":" + q["evidence"]
            print(
                q["id"],
                *[
                    list(data["ids"][np.argsort(-(data[k] @ vec))]).index(target) + 1
                    for k in ("page", "crop")
                ],
            )


if __name__ == "__main__":
    main()
