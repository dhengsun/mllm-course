"""Public, predeclared figure sample, OCR and production classification."""

import json
import time
import unicodedata
from pathlib import Path

import numpy as np
import pymupdf
from rapidfuzz.distance import Levenshtein
from paper import archive, ocr
from paper.documents import parse
from paper.sdk import Library
from .run import write, table


def normalize(s):
    return "".join(unicodedata.normalize("NFKC", s).casefold().split())


def crops(cfg, out):
    samples = [q for q in table(Path("evaluation/v2.tsv")) if q["id"].startswith("F")]
    rows = []
    for q in samples:
        with pymupdf.open(Path(cfg["papers"]) / (q["target"] + ".pdf")) as doc:
            page = doc[int(q["page"]) - 1]
            lines = [
                l for b in page.get_text("dict", flags=0)["blocks"] for l in b["lines"]
            ]
            texts = ["".join(s["text"] for s in l["spans"]).strip() for l in lines]
            token = q["evidence"].replace(":", " ")
            hits = [
                i
                for i, t in enumerate(texts)
                if normalize(t).startswith(normalize(token))
            ]
            if not hits:
                print("missing", q["id"], flush=True)
                continue
            i = hits[0]
            rect = pymupdf.Rect(lines[i]["bbox"])
            raw = page.get_pixmap(matrix=pymupdf.Matrix(3, 3), clip=rect).tobytes("png")
            start = time.perf_counter()
            actual = " ".join(r["text"] for r in ocr.recognize(raw))
            rows.append(
                dict(
                    id=q["id"],
                    split=q["split"],
                    paper=q["target"],
                    page=q["page"],
                    bbox=list(rect),
                    expected=texts[i],
                    actual=actual,
                    seconds=time.perf_counter() - start,
                    errors=Levenshtein.distance(normalize(actual), normalize(texts[i])),
                    chars=len(normalize(texts[i])),
                )
            )
    write(out / "transcription.json", rows)


def local(cfg, out):
    lib = Library(cfg["library"])
    labels = list(cfg["topics"])
    matrix = np.zeros((5, 5), int)
    detail = []
    for i, row in enumerate(table(Path("evaluation/categories.tsv"))):
        start = time.perf_counter()
        parsed = parse(Path(cfg["papers"]) / (row["paper"] + ".pdf"))
        result = archive.classify(lib.db, parsed, cfg["topics"], True)
        test = i % 10 >= 2
        if test:
            matrix[labels.index(row["primary"]), labels.index(result["topic"])] += 1
        detail.append(
            dict(
                paper=row["paper"],
                split="test" if test else "dev",
                truth=row["primary"],
                prediction=result["topic"],
                review=result["review"],
                scores=result["scores"],
                seconds=time.perf_counter() - start,
            )
        )
    write(
        out / "local.json",
        dict(
            labels=labels,
            matrix=matrix.tolist(),
            accuracy=float(matrix.trace() / matrix.sum()),
            macro_f1=float(
                np.mean(
                    2 * matrix.diagonal() / np.maximum(1, matrix.sum(0) + matrix.sum(1))
                )
            ),
            detail=detail,
        ),
    )
    lib.close()


if __name__ == "__main__":
    cfg = json.loads(Path("evaluation/v2.json").read_text())
    crops(cfg, Path(cfg["results"]))
    local(cfg, Path(cfg["results"]))
