"""Synthetic transcription sanity checks, kept separate from human OCR labels."""

import io
import json
import re
import time
from pathlib import Path

import pymupdf
from paper.ocr import recognize, route
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein


def run(out):
    rows = []
    samples = [
        "Neural operators learn mappings",
        "Masked patches and pixels",
        "Image retrieval on CPU",
        "训练集和测试集",
        "多模态检索实验",
        "只编码可见图像块",
        "Epoch 100  Accuracy 84.3",
        "Table 2  Precision and Recall",
        "Figure 5  Masking ratio",
        "图表识别与原文定位",
        "Loss 0.032",
        "Batch size 64",
    ]

    def norm(s):
        return re.sub(r"\s+", "", s.lower())

    for i, t in enumerate(samples):
        font = ImageFont.truetype(
            "/System/Library/Fonts/STHeiti Medium.ttc"
            if not t.isascii()
            else "Arial.ttf",
            40 if i < 6 else 25 if i < 10 else 15,
        )
        im = Image.new("RGB", (950, 180), "white")
        ImageDraw.Draw(im).text((35, 65), t, font=font, fill="black")
        buf = io.BytesIO()
        im.save(buf, "PNG")
        raw = buf.getvalue()
        with pymupdf.open() as doc:
            p = doc.new_page(width=950, height=180)
            p.insert_image(p.rect, stream=raw)
            signal = route(p)
        for name in ("rapidocr", "tesseract"):
            start = time.perf_counter()
            if name == "rapidocr":
                text = " ".join(r["text"] for r in recognize(raw))
            else:
                pix = pymupdf.Pixmap(raw)
                with pymupdf.open(
                    stream=pix.pdfocr_tobytes(
                        language="eng+chi_sim",
                        tessdata=str(Path("cache/alternatives/tess").resolve()),
                    ),
                    filetype="pdf",
                ) as doc:
                    text = doc[0].get_text().strip()
            rows.append(
                {
                    "engine": name,
                    "expected": t,
                    "actual": text,
                    "route": signal,
                    "seconds": time.perf_counter() - start,
                    "errors": Levenshtein.distance(norm(t), norm(text)),
                    "chars": len(norm(t)),
                }
            )
    controls = []
    with pymupdf.open() as doc:
        for value in (
            "",
            "",
            "Short title",
            "An ordinary native paragraph of sufficient length.",
        ):
            p = doc.new_page()
            if value:
                p.insert_text((50, 50), value)
            controls.append(route(p))
    result = {"rows": rows, "controls": controls}
    (out / "ocr.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    run(Path("results"))
