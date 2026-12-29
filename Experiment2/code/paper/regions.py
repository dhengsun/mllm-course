"""Native-coordinate region proposal for born-digital PDFs."""

import re
from functools import lru_cache
from pathlib import Path
from importlib.util import find_spec
from PIL import Image
from . import models
import numpy as np
import pymupdf as fitz


def locate(page, kind, number):
    if page.rotation or max(page.rect.width, page.rect.height) > 4096:
        return None
    blocks = caption_blocks(page)
    anchor = caption(blocks, kind, number)
    if anchor is None:
        return None
    x0, y0, x1, y1 = anchor[:4]
    w, h = page.rect.width, page.rect.height
    center = (x0 + x1) / 2
    left, right = (
        (0, w / 2)
        if center < w * 0.38
        else ((w / 2, w) if center > w * 0.62 else (0, w))
    )
    # Adjacent captions can mark asymmetric columns. Respect the neighbour's edge.
    for x, t, z, u, text, *_ in blocks:
        if abs(t - y0) > 28 or not re.match(
            r"^(?:Table|Figure|Fig\.|表|图)\s*\d", text, re.I
        ):
            continue
        if left == 0 and right < w and x > x1:
            right = max(right, x - 2)
        elif left > 0 and z < x0:
            left = min(left, z + 2)
    # Stop at a paragraph or another caption, even on dense pages.
    above, below = h * 0.045, h * 0.955
    for x, t, z, u, text, *_ in blocks:
        if min(right, z) - max(left, x) < min(z - x, right - left) * 0.6:
            continue
        if not (
            re.match(r"^(Table|Figure|Fig\.?|图|表)\s*\d", text)
            or len(text.split()) > 18
            and len(text) / max(1, len(text.splitlines())) > 46
        ):
            continue
        if u <= y0:
            above = max(above, u + 1)
        if t >= y1:
            below = min(below, t - 1)
    pix = page.get_pixmap(colorspace=fitz.csGRAY, alpha=False)
    ink = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 226
    candidates = []
    for top, bottom in [(above, y0 - 1), (y1 + 1, below)]:
        t, b = int(np.ceil(top)), int(bottom)
        if b - t < 22:
            continue
        ys, xs = np.where(ink[t:b, int(left) : int(right)])
        if not len(xs):
            continue
        runs = np.split(np.unique(ys), np.where(np.diff(np.unique(ys)) > 16)[0] + 1)
        run = runs[-1] if top == above else runs[0]
        if run[-1] - run[0] < 20:
            continue
        if (b - t - run[-1] if top == above else run[0]) > 42:
            continue
        col = xs[(ys >= run[0]) & (ys <= run[-1])]
        a = fitz.Rect(
            int(left) + int(col.min()),
            t + int(run[0]),
            int(left) + int(col.max()) + 1,
            t + int(run[-1]) + 1,
        )
        if a.width < 50 or a.height > h * 0.8:
            continue
        candidates.append((a.get_area() * (2 if top == above else 1), a))
    if not candidates:
        return None
    return list(
        (max(candidates, key=lambda pair: pair[0])[1] + (-3, -3, 3, 3)) & page.rect
    )


def caption_blocks(page):
    # MuPDF may group adjacent single-line captions into one wide text block.
    blocks = page.get_text("blocks")
    if not any(
        re.search(r"\n(?:Table|Figure|Fig\.|图|表)\s*\d", b[4], re.I) for b in blocks
    ):
        return blocks
    lines = []
    for block in page.get_text(
        "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    )["blocks"]:
        parts = block.get("lines", [])
        if not parts:
            continue
        text = ["".join(s["text"] for s in line["spans"]) for line in parts]
        if (
            sum(
                bool(re.match(r"(?:Table|Figure|Fig\.|图|表)\s*\d", t, re.I))
                for t in text
            )
            > 1
        ):
            lines.extend((*line["bbox"], t) for line, t in zip(parts, text))
        else:
            lines.append((*block["bbox"], "\n".join(text)))
    return lines


def caption(blocks, kind, number):
    prefix = "(?:Table|表)" if kind == "table" else "(?:Fig(?:ure)?\\.?|图)"
    pattern = re.compile(
        r"^\s*" + prefix + r"\s*" + re.escape(number) + r"\s*[.:：|–—]", re.I
    )
    for block in blocks:
        if pattern.match(block[4]):
            return block
    return None


def detect(session, page):
    pix = page.get_pixmap()
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).resize(
        (800, 800), Image.Resampling.BICUBIC
    )
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    return session.run(
        None,
        dict(
            image=x,
            im_shape=np.array([[800, 800]], np.float32),
            scale_factor=np.array(
                [[800 / page.rect.height, 800 / page.rect.width]], np.float32
            ),
        ),
    )[0]


def match(page, kind, number, boxes):
    anchor = caption(caption_blocks(page), kind, number)
    if not anchor:
        return None
    x, y, z, u = anchor[:4]
    proposals = []
    for label, score, l, t, r, b, _ in boxes:
        if score < 0.5 or int(label) not in ((21,) if kind == "table" else (3, 14, 1)):
            continue
        box = fitz.Rect(float(l), float(t), float(r), float(b)) & page.rect
        gap = min(abs(y - b), abs(u - t))
        if gap > 45 or min(z, r) - max(x, l) < 0.4 * min(z - x, r - l):
            continue
        if box.width > 1.65 * (z - x) and kind == "table":
            box.x0 = max(box.x0, x - 12)
            box.x1 = min(box.x1, z + 12)
        if box.width > 20 and box.height > 12:
            proposals.append(
                (float(score) - gap / 60, list((box + (-3, -3, 3, 3)) & page.rect))
            )
    return max(proposals)[1] if proposals else None


@lru_cache(maxsize=1)
def detector(path):
    from .documents import digest

    if (
        digest(path)
        != "45bf71750b00739a41fc209f132eb104a4d6b5bb29483c9078164d8b87cf28ba"
    ):
        raise ValueError("PP-DocLayoutV3 checksum mismatch")
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=32)
def precise(path, uid, n, kind, number, weights):
    with fitz.open(path) as doc:
        page = doc[n - 1]
        if page.rotation:
            return None
        return match(page, kind, number, detect(detector(weights), page))


def attach(rows):
    for row in rows:
        path = row["path"]
        if Path(path).suffix.lower() != ".pdf" or not Path(path).is_file():
            continue
        with fitz.open(path) as doc:
            rect = locate(doc[row["page"] - 1], row["source"], row["number"])
        if rect:
            row["crop"] = rect
            row["preview"] = "区域预览"
            row["matches"][0].update(
                crop=rect, kind=row["source"], number=row["number"]
            )


def preview_box(path, uid, n, hit):
    rect = hit["crop"]
    weights = models.ROOT / "layout.onnx"
    if weights.is_file() and find_spec("onnxruntime"):
        return precise(path, uid, n, hit["kind"], hit["number"], weights) or rect
    return rect
