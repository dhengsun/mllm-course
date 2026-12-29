"""Optional per-document visual and PDF label index. Original files stay untouched."""

from pathlib import Path
import io
import json
import tempfile
from time import perf_counter
import numpy as np
import pymupdf as fitz
from PIL import Image, ImageOps
from . import models
from .regions import locate


def index_path(lib, uid):
    from .figures import cachefile

    return cachefile(lib, uid).with_suffix(".regions2.npz")


def build_regions(lib):
    documents = count = 0
    from .figures import cachefile

    for doc in lib.items():
        uid = doc.get("document_id")
        if not uid or not doc["path"].lower().endswith(".pdf"):
            continue
        dest = index_path(lib, uid)
        source = cachefile(lib, uid)
        if dest.exists() or not source.exists():
            continue
        with np.load(source) as base:
            rows = json.loads(str(base["rows"]))
        entries, images, vectors = [], [], []
        with fitz.open(lib.path(uid)) as pdf:
            for r in rows:
                page = pdf[r["page"] - 1]
                box = locate(page, r["source"], r["number"])
                if not box:
                    continue
                rect = fitz.Rect(box)
                scale = min(1.3, 1500 / max(rect.width, rect.height))
                pix = page.get_pixmap(clip=rect, matrix=fitz.Matrix(scale, scale))
                if not pix.width or not pix.height:
                    continue
                images.append(
                    Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                )
                labels = " ".join(page.get_text("text", clip=rect, sort=True).split())[
                    :1500
                ]
                entries.append(dict(r, crop=box, labels=labels))
                if len(images) == 12:
                    vectors.extend(models.encode(images, "image"))
                    images.clear()
        if images:
            vectors.extend(models.encode(images, "image"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            np.savez(f, rows=json.dumps(entries), vision=np.asarray(vectors))
        Path(f.name).replace(dest)
        documents += 1
        count += len(entries)
    return dict(region_documents=documents, regions=count)


def query_image(blob):
    if len(blob) > 12_000_000:
        raise ValueError("Image exceeds 12 MB")
    with Image.open(io.BytesIO(blob), formats=["PNG", "JPEG", "WEBP"]) as img:
        if img.width * img.height > 16000000:
            raise ValueError("Image exceeds 16 MP")
        return ImageOps.exif_transpose(img).convert("RGB")


def reverse(lib, blob, limit=10):
    start = perf_counter()
    if not 1 <= limit <= 100:
        raise ValueError("top-k 1–100")
    image = query_image(blob)
    vector = None
    hits = []
    for doc in lib.items():
        uid = doc.get("document_id")
        if not uid or not index_path(lib, uid).exists():
            continue
        with np.load(index_path(lib, uid)) as data:
            entries = json.loads(str(data["rows"]))
            if not entries:
                continue
            if vector is None:
                vector = models.encode([image], "image")[0]
            for r, score in zip(entries, data["vision"] @ vector, strict=True):
                hits.append(
                    dict(r, score=float(score), title=doc["title"], path=doc["path"])
                )
    if not hits:
        raise ValueError("请先建立图表区域索引")
    rows = sorted(hits, key=lambda r: (-r["score"], r["figure_id"]))[:limit]
    for i, r in enumerate(rows, 1):
        r.update(
            rank=i,
            target="figure",
            preview="区域预览",
            matches=[
                dict(
                    page=r["page"],
                    text=r["caption"],
                    bbox=r["bbox"],
                    evidence_id=r["evidence_id"],
                    crop=r["crop"],
                    kind=r["source"],
                    number=r["number"],
                )
            ],
        )
    from .figures import add_references

    add_references(lib, rows)
    return dict(
        query="Screenshot",
        mode="region",
        results=rows,
        candidate_documents=len(hits),
        returned_documents=len(rows),
        elapsed_ms=round((perf_counter() - start) * 1000),
    )
