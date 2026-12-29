"""Measure public sample parsing, a fresh one-paper update and a no-op scan."""

import os
import tempfile
import time
from pathlib import Path

from paper import models, store
from paper.documents import parse
from paper.sdk import render

from .run import disk, write


def profile():
    data = Path("data/course").resolve()
    bench = Path(tempfile.mkdtemp(dir=Path("cache").resolve()))
    raw = []
    for code, page, kind, phrase in [
        ("2111.06377", 1, "双栏", "visible subset"),
        ("1706.03762", 3, "矢量图", "model architecture"),
        ("1707.06347", 3, "公式邻文", "clipped"),
        ("1512.03385", 5, "表格", "Architectures for ImageNet"),
        ("2303.08774", 1, "长文档", "GPT-4"),
    ]:
        p = data / (code + ".pdf")
        start = time.perf_counter()
        _info, pages, items = parse(p)
        elapsed = time.perf_counter() - start
        text = " ".join(x["text"] for x in items if x["page"] == page)
        raw.append(
            {
                "id": code,
                "kind": kind,
                "page": page,
                "phrase": phrase,
                "located": phrase.lower() in text.lower(),
                "pages": len(pages),
                "seconds": elapsed,
                "seconds_per_page": elapsed / len(pages),
                "rendered": bool(render(p, page)),
                "exact_crop": None,
            }
        )
    write(Path("results/pdf-check.json"), raw)
    # Hard links are read-only fixtures in the isolated benchmark tree.
    folder = bench / "papers"
    folder.mkdir()
    for f in sorted(data.glob("*.pdf")):
        if f.name != "2111.06377.pdf":
            os.link(f, folder / f.name)
    db = store.connect(bench)
    profile = {}
    for kind in ["text", "vision"]:
        start = time.perf_counter()
        models.load(kind)
        profile["load_" + kind] = time.perf_counter() - start
    for label in ["build49", "increment1", "repeat50", "images128", "repeat128"]:
        if label == "increment1":
            os.link(data / "2111.06377.pdf", folder / "2111.06377.pdf")
        image = label.endswith("128")
        source = Path("data/coco128/images/train2017").resolve() if image else folder
        start = time.perf_counter()
        result = store.index(db, source, "vision" if image else "text", bench)
        profile[label] = {
            "seconds": time.perf_counter() - start,
            "added": result["added"],
            "reused": result["reused"],
            "failed": result["failed"],
        }
        print(label, profile[label], flush=True)
    profile["bytes"] = disk(bench / "thumbs") + (bench / "paper.sqlite").stat().st_size
    write(Path("results/index-profile.json"), profile)


if __name__ == "__main__":
    profile()
