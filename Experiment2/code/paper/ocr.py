"""Opt-in OCR with content-addressed results and native text preservation."""

import io
import json
from functools import lru_cache
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import pymupdf
from PIL import Image

from . import models
from .documents import words
from .sdk import render


def status():
    spec = find_spec("rapidocr_onnxruntime")
    if not spec:
        return {
            "available": False,
            "install": "uv sync --project Experiment2 --extra ocr",
        }
    return {
        "available": True,
        "engine": "RapidOCR PP-OCRv4",
        "version": version("rapidocr-onnxruntime"),
        "path": str(Path(spec.origin).parent / "models"),
    }


@lru_cache(maxsize=1)
def engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def route(page):
    raw = page.get_text().strip()
    if "�" in raw and raw.count("�") > len(raw) * 0.1:
        return "garbled"
    if len(raw) >= 30:
        return "native"
    area = page.rect.get_area()
    if any(
        pymupdf.Rect(x["bbox"]).get_area() >= area * 0.5 for x in page.get_image_info()
    ):
        return "scan"
    return "short" if raw or page.get_drawings() else "blank"


def recognize(raw):
    result, _ = engine()(raw)
    return [
        {"text": t, "confidence": float(c), "polygon": box}
        for box, t, c in result or []
    ]


def apply(db, root, path, uid, page=1, reason="manual"):
    settings = status()
    if not settings["available"]:
        return {"status": "unavailable", **settings}
    pdf = path.suffix.lower() == ".pdf"
    if not pdf and page != 1:
        raise ValueError("独立图片只有一页")
    key = f"{uid}:ocr:{settings['version']}:{page}"
    cache = root / "ocr" / (key.replace(":", "-") + ".json")
    hit = cache.exists()
    if hit:
        rows = json.loads(cache.read_text())
    else:
        raw = render(path, page, size=1700)
        image = Image.open(io.BytesIO(raw))
        rows = recognize(raw)
        if pdf:
            with pymupdf.open(path) as doc:
                p = doc[page - 1]
                for r in rows:
                    points = [
                        pymupdf.Point(
                            x * p.rect.width / image.width,
                            y * p.rect.height / image.height,
                        )
                        * p.derotation_matrix
                        for x, y in r["polygon"]
                    ]
                    r["bbox"] = [
                        min(a.x for a in points),
                        min(a.y for a in points),
                        max(a.x for a in points),
                        max(a.y for a in points),
                    ]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rows, ensure_ascii=False))
    native = " ".join(
        x["text"]
        for (s,) in db.execute("SELECT data FROM chunks WHERE doc=?", (uid,))
        if (x := json.loads(s)).get("page") == page and x.get("method") != "ocr"
    )
    added = []
    seen = words(native)
    for i, r in enumerate(rows):
        token = words(r["text"])
        if not token or token in seen or r["confidence"] < 0.55:
            continue
        seen += " " + token
        item = dict(
            r,
            method="ocr",
            engine=settings["engine"],
            version=settings["version"],
            section="OCR",
            page=page,
            reason=reason,
        )
        k = f"{key}:{i}"
        if not db.execute("SELECT 1 FROM chunks WHERE id=?", (k,)).fetchone():
            added.append((k, item))
    if added:
        if pdf:
            from .store import current

            if not current(db, uid, "text"):
                raise ValueError("请先更新文字索引")
            vectors = models.encode([r["text"] for _, r in added])
        else:
            vectors = [None] * len(added)
        with db:
            for (k, item), v in zip(added, vectors, strict=True):
                db.execute(
                    "INSERT INTO chunks VALUES(?,?,?,?)",
                    (k, uid, json.dumps(item), None if v is None else v.tobytes()),
                )
                db.execute(
                    "INSERT INTO terms VALUES(?,?,?)", (k, uid, words(item["text"]))
                )
    return {
        "status": "ok" if rows else "review",
        "reason": reason,
        "page": page,
        "cached": hit,
        "added": len(added),
        "lines": len(rows),
        "low_confidence": sum(x["confidence"] < 0.55 for x in rows),
    }


def process(db, root, path, uid, mode):
    if mode == "off":
        return []
    if path.suffix.lower() != ".pdf":
        return [apply(db, root, path, uid)] if mode == "force" else []
    pages = db.execute("SELECT page,quality FROM pages WHERE doc=?", (uid,)).fetchall()
    if mode == "auto" and all(q == "native" for _, q in pages):
        return []
    result = []
    with pymupdf.open(path) as doc:
        for page, quality in pages:
            if quality == "native" and mode == "auto":
                continue
            reason = route(doc[page - 1])
            if reason != "blank" and (mode == "force" or reason in ("scan", "garbled")):
                result.append(apply(db, root, path, uid, page, reason))
            else:
                result.append({"page": page, "status": "skipped", "reason": reason})
    return result
