"""Extract native PDF evidence without inventing metadata."""

import re
import unicodedata

EXT = {"text": {".pdf"}, "vision": {".jpg", ".jpeg", ".png", ".webp"}}


def digest(path):
    import hashlib

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def words(text):
    tokens = re.findall(
        r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+",
        unicodedata.normalize("NFKC", text).casefold(),
    )
    return " ".join(tokens)


def excluded(p):
    return (
        p.is_symlink()
        or p.name.startswith(".")
        or p.name in {"node_modules", "__pycache__", "venv"}
        or p.is_dir()
        and any((p / m).exists() for m in (".papyra-agent", ".paper"))
    )


def scan(root, kind):
    if not root.is_dir():
        raise ValueError(f"目录不可访问 {root}")
    for p in sorted(root.iterdir()):
        if excluded(p):
            continue
        if p.is_dir():
            yield from scan(p, kind)
        elif p.suffix.lower() in EXT[kind] and p.is_file():
            yield p


def metadata(doc):
    page = doc[0]
    raw = page.get_text()
    info = doc.metadata
    blocks = page.get_text("dict", flags=0)["blocks"]
    candidates = [
        (max(s["size"] for l in b["lines"] for s in l["spans"]), i)
        for i, b in enumerate(blocks)
        if b["bbox"][1] < page.rect.height * 0.45
        and b["lines"]
        and b["lines"][0]["dir"][0] > 0.9
    ]
    title = info.get("title") or ""
    author = info.get("author") or ""
    if candidates:
        size, i = max(candidates, key=lambda item: item[0])
        if size >= 13:
            lines = blocks[i]["lines"]
            title = (
                " ".join(
                    "".join(s["text"] for s in line["spans"])
                    for line in lines
                    if max(s["size"] for s in line["spans"]) >= size * 0.88
                ).strip()
                or title
            )
            if not author:
                names = []
                for b in blocks[i + 1 :]:
                    line = " ".join(
                        "".join(s["text"] for s in l["spans"]) for l in b["lines"]
                    )
                    if re.search(
                        r"abstract|equal |university|@|research|institution",
                        line,
                        re.IGNORECASE,
                    ):
                        line = re.split(
                            r"abstract|equal |university|@|research|institution",
                            line,
                            flags=re.IGNORECASE,
                        )[0]
                        names.append(line[:150])
                        break
                    names.append(line)
                author = " ".join(names)[:400]
    year = re.search(r"arXiv:(\d\d)\d\d\.", raw, re.IGNORECASE)
    date = re.search(r"\b(?:19|20)\d{2}\b", raw[:240])
    abstract = re.search(
        r"\babstract\b[\s:—.-]*(.{30,1800}?)(?=\n\s*1\.?\s*Introduction|\Z)",
        raw,
        re.IGNORECASE | re.DOTALL,
    )
    return {
        "title": " ".join(title.split()),
        "author": " ".join(author.split()),
        "year": int("20" + year[1]) if year else int(date[0]) if date else None,
        "abstract": " ".join(abstract[1].split()) if abstract else "",
    }


def parse(path):
    import pymupdf

    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("加密 PDF")
        if not doc.is_pdf or not len(doc):
            raise ValueError("无效 PDF")
        info = metadata(doc)
        pages = []
        pieces = []
        section = ""
        for page in doc:
            blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
            n = sum(len(b[4].strip()) for b in blocks)
            quality = (
                "garbled"
                if sum(b[4].count("�") for b in blocks) > n * 0.1
                else "sparse"
                if n < 30
                else "native"
            )
            pages.append((page.number + 1, page.rotation, quality))
            if quality == "garbled":
                continue
            mid = page.rect.width / 2
            left = [b for b in blocks if b[2] <= mid + 4]
            right = [b for b in blocks if b[0] >= mid - 4 and b not in left]
            if min(len(left), len(right)) >= 3:
                spans = sorted(
                    (b for b in blocks if b not in left + right), key=lambda b: b[1]
                )
                blocks = sorted(
                    blocks,
                    key=lambda b: (
                        sum(x[1] < b[1] for x in spans),
                        2 if b in spans else int(b in right),
                        b[1],
                    ),
                )
            for b in blocks:
                value = " ".join(b[4].split())
                if value.isdigit() or value.startswith("arXiv:"):
                    continue
                if len(value) < 90 and re.match(
                    r"^(?:abstract|references|\d+(?:\.\d+)*\.?\s+[A-Z])",
                    value,
                    re.IGNORECASE,
                ):
                    section = value
                pieces.append(
                    {
                        "page": page.number + 1,
                        "section": section,
                        "text": value,
                        "bbox": list(b[:4]),
                        "rotation": page.rotation,
                    }
                )
        return info, pages, pieces


def split(pieces, tokenizer):
    count = 0
    pending = None
    for item in pieces:
        offsets = tokenizer(
            item["text"], return_offsets_mapping=True, truncation=False, verbose=False
        )["offset_mapping"]
        offsets = [(a, b) for a, b in offsets if a != b]
        start = 0
        while start < len(offsets):
            stop = min(start + 380, len(offsets))
            if stop < len(offsets):
                stop = next(
                    (
                        k
                        for k in range(stop, start + 300, -1)
                        if item["text"][offsets[k - 1][1] - 1] in ".!?。！？"
                    ),
                    stop,
                )
            part = dict(
                item, text=item["text"][offsets[start][0] : offsets[stop - 1][1]]
            )
            if (
                pending
                and (pending["page"], pending["section"])
                == (part["page"], part["section"])
                and count + stop - start + 1 <= 380
            ):
                pending["text"] += " " + part["text"]
                pending["bbox"] = [
                    op(a, b)
                    for op, a, b in zip(
                        (min, min, max, max), pending["bbox"], part["bbox"]
                    )
                ]
                count += stop - start + 1
            else:
                if pending:
                    yield pending
                pending, count = part, stop - start
            if stop == len(offsets):
                break
            start = stop - 40
    if pending:
        yield pending


def inside(root, path):
    if path == root:
        return True
    if not path.is_relative_to(root) or path.resolve() != path or ".." in path.parts:
        return False
    return not any(
        excluded(p)
        for p in (path, *path.parents)
        if p != root and p.is_relative_to(root)
    )
