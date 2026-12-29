"""Boxes manually read on 240 x 320 page previews, excluding the caption."""

from pathlib import Path
import pymupdf as fitz
from evaluation.run import table


def samples():
    queries = {r["id"]: r for r in table(Path("evaluation/v2.tsv"))}
    for label in table(Path(__file__).with_name("regions.tsv")):
        q = queries[label["id"]]
        with fitz.open("data/course/" + q["target"] + ".pdf") as doc:
            p = doc[int(q["page"]) - 1]
            box = fitz.Rect(
                *[int(label[k]) for k in ("left", "top", "right", "bottom")]
            ) * fitz.Rect(0, 0, 240, 320).torect(p.rect)
            yield q, p, box


def overlap(a, b):
    if not a:
        return 0.0
    a = fitz.Rect(a)
    inter = (a & b).get_area()
    return inter / (a.get_area() + b.get_area() - inter)


if __name__ == "__main__":
    from .native import locate

    for q, p, b in samples():
        r = locate(p, *q["evidence"].split(":"))
        print(
            q["id"],
            round(overlap(p.rect, b), 2),
            round(overlap(r, b), 2),
            [round(x) for x in r or []],
        )
