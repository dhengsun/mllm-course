"""Caption, reference and page retrieval. Never label an entire page as a crop."""

import io
from math import log
from collections import Counter
import json
import re
from hashlib import sha256
from time import perf_counter

import numpy as np
from PIL import Image

from . import models
from .documents import words
from .sdk import render
from .search import year_matches

CAPTION = re.compile(
    r"^(Fig(?:ure)?\.?|Table|图|表)\s*([A-Z]?\d+[a-z]?)\s*[.:：|–—]\s*(.+)",
    re.IGNORECASE,
)


def records(lib, uid):
    chunks = list(lib.chunks(uid))
    seen = set()
    refs = {}
    for p in chunks:
        for match in re.finditer(
            r"\b(Fig(?:ure)?\.?|Table)\s*([A-Z]?\d+[a-z]?)\b", p["text"], re.IGNORECASE
        ):
            if match.start() > 0:
                refs.setdefault((match[1].lower()[0], match[2]), []).append(p)
    for p in chunks:
        m = re.search(
            r"(?:^|\s)((?:Fig(?:ure)?\.?|Table|图|表)\s*[A-Z]?\d+[a-z]?\s*[:：|–—.]\s+.+)",
            p["text"],
            re.I,
        )
        if m:
            p = dict(p, text=m[1])
        m = CAPTION.match(p["text"])
        if not m:
            continue
        kind = "table" if m[1].lower().startswith(("t", "表")) else "figure"
        if (kind, m[2]) in seen:
            continue
        seen.add((kind, m[2]))
        related = refs.get((kind[0], m[2]), [])[:2]
        yield {
            "document_id": uid,
            "figure_id": uid + ":" + kind + ":" + m[2],
            "number": m[2],
            "source": kind,
            "page": p["page"],
            "caption": p["text"][:700],
            "evidence_id": p["evidence_id"],
            "references": [x["evidence_id"] for x in related],
            "reference_text": " ".join(x["text"][:350] for x in related),
            "preview": "页面预览",
            "crop": None,
            "bbox": p["bbox"],
        }


def cachefile(lib, uid):
    revision = sha256(
        (models.version("text") + models.version("vision") + "fig2").encode()
    ).hexdigest()[:12]
    return lib.root / "figures" / revision / (uid + ".npz")


def build(lib):
    pending = []
    for doc in lib.items():
        if "document_id" not in doc:
            continue
        uid = doc["document_id"]
        file = cachefile(lib, uid)
        if file.exists():
            continue
        rows = list(records(lib, uid))
        if rows:
            pending.append((uid, rows, file))
    text = {}
    for uid, rows, file in pending:
        text[uid] = models.encode(
            [r["caption"] for r in rows]
            + [r["caption"] + " " + r["reference_text"] for r in rows]
        )
    for uid, rows, file in pending:
        path = lib.path(uid)
        pages = sorted({x["page"] for x in rows})
        vecs = []
        for i in range(0, len(pages), 10):
            vecs.extend(
                models.encode(
                    [
                        Image.open(io.BytesIO(render(path, p, size=640)))
                        for p in pages[i : i + 10]
                    ],
                    "image",
                )
            )
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(
                f,
                rows=json.dumps(rows),
                text=text[uid],
                vision=np.stack([vecs[pages.index(r["page"])] for r in rows]),
            )
        tmp.replace(file)
    from .region_index import build_regions

    return {
        **build_regions(lib),
        "built": len(pending),
        "figures": sum(len(x[1]) for x in pending),
    }


def add_references(lib, rows):
    """Add separately citable mentions, without mislabelling PDF labels as quotes."""
    for row in rows:
        for key in dict.fromkeys(row["references"]):
            if key == row["evidence_id"]:
                continue
            # As with normal search, read the indexed snapshot. get_evidence verifies
            # the current document hash before any citation is accepted.
            chunk = lib.db.execute(
                "SELECT data FROM chunks WHERE id=? AND doc=?",
                (key, row["document_id"]),
            ).fetchone()
            if not chunk:
                raise ValueError("Missing figure reference in the indexed document")
            item = json.loads(chunk[0])
            row["matches"].append(
                dict(
                    page=item["page"],
                    text=item["text"],
                    bbox=item.get("bbox"),
                    evidence_id=key,
                )
            )


def label_terms(text):
    tokens = {
        w
        for w in words(text).split()
        if len(w) > 1
        and w not in {"and", "the", "with", "of", "to", "in", "for", "on", "an", "is"}
    }
    tokens.update(re.findall(r"(?=([一-鿿]{2}))", text))
    return tokens


def find(lib, q, filters, limit):
    from .region_index import index_path

    start = perf_counter()
    rows = []
    channels = {"lexical": []}
    mode = filters.get("mode", "hybrid")
    if mode not in (
        "lexical",
        "caption",
        "context",
        "vision",
        "hybrid",
        "ocr",
        "labels",
    ):
        raise ValueError("未知图表检索模式")
    tq = vq = None
    from .terms import expansion

    query = q + " " + expansion(q) if mode in ("hybrid", "ocr") else q
    terms = set(words(query).split())
    label_query = label_terms(query)
    label_hits = []
    frequency = Counter()
    requested = re.search(
        r"(?:\b(fig(?:ure)?\.?|table)\s*|(图|表)\s*)([A-Z]?\d+[a-z]?)(?![a-z0-9])",
        q,
        re.I,
    )
    if requested:
        kind = (
            "table"
            if (requested[1] or requested[2]).lower().startswith(("t", "表"))
            else "figure"
        )
        if filters.get("source", kind) != kind:
            raise ValueError("检索类型与图表编号冲突")
        filters = dict(filters, source=kind)
    for doc in lib.items():
        uid = doc.get("document_id")
        if (
            not uid
            or not year_matches(doc.get("year"), filters)
            or filters.get("paper_id", uid) != uid
            or filters.get("topic", doc.get("topic")) != doc.get("topic")
            or (filters.get("tag") and filters["tag"] not in doc.get("tags", []))
            or str(filters.get("author", "")).casefold()
            not in str(doc.get("author", "")).casefold()
        ):
            continue
        file = cachefile(lib, uid)
        if file.exists():
            with np.load(file, allow_pickle=False) as data:
                items = json.loads(str(data["rows"]))
                if mode in ("caption", "context", "hybrid", "ocr"):
                    if tq is None:
                        tq = models.encode([query], "query")[0]
                    sims = data["text"] @ tq
                if mode in ("vision", "hybrid", "ocr"):
                    if vq is None:
                        vq = models.encode([q], "caption")[0]
                    visual = data["vision"] @ vq
        else:
            items = list(records(lib, uid))
        labels = {}
        if mode in ("hybrid", "labels") and index_path(lib, uid).exists():
            with np.load(index_path(lib, uid)) as regions:
                labels = {
                    r["figure_id"]: r["labels"]
                    for r in json.loads(str(regions["rows"]))
                }
        ocr_text = {}
        if mode == "ocr":
            for (value,) in lib.db.execute(
                "SELECT data FROM chunks WHERE doc=? AND id LIKE '%:ocr:%'", (uid,)
            ):
                piece = json.loads(value)
                ocr_text.setdefault(piece["page"], []).append(piece["text"])
        for i, r in enumerate(items):
            if filters.get("source", r["source"]) != r["source"]:
                continue
            if requested and r["number"].lower() != requested[3].lower():
                continue
            j = len(rows)
            label = labels.get(r["figure_id"], "")
            if label:
                tokens = label_terms(label)
                overlap = label_query & tokens
                if overlap and (mode == "labels" or len(overlap) >= 2):
                    frequency.update(overlap)
                    label_hits.append((j, overlap, len(tokens)))
            context = r["caption"] + " " + r["reference_text"]
            if mode == "ocr":
                context += " " + " ".join(ocr_text.get(r["page"], []))
            lead = CAPTION.match(r["caption"])[3].split(".")[0][:90]
            lexical = (
                3 * len(terms.intersection(words(lead).split()))
                + len(terms.intersection(words(context).split()))
                + 2 * len(terms.intersection(words(r["caption"]).split()))
            )
            if requested:
                lexical += 1
            if lexical and mode in ("lexical", "hybrid", "ocr"):
                channels["lexical"].append((lexical, j))
            if file.exists():
                if mode in ("caption", "context", "hybrid", "ocr"):
                    channels.setdefault("text", []).append(
                        (float(sims[i + (0 if mode == "caption" else len(items))]), j)
                    )
                if mode in ("vision", "hybrid", "ocr"):
                    channels.setdefault("vision", []).append((float(visual[i]), j))
            rows.append(
                dict(
                    r,
                    title=doc["title"],
                    labels=label,
                    path=doc["path"],
                    matches=[
                        {
                            "page": r["page"],
                            "text": r["caption"],
                            "bbox": r["bbox"],
                            "evidence_id": r["evidence_id"],
                        }
                    ],
                )
            )
    if label_hits:
        channels["labels"] = [
            (
                sum(
                    log((1 + len(rows)) / (0.5 + frequency[w])) for w in sorted(overlap)
                )
                / (1 + size / 160),
                j,
            )
            for j, overlap, size in label_hits
        ]
    scores = {}
    for name, hits in channels.items():
        for rank, (_, j) in enumerate(
            sorted(hits, key=lambda x: (-x[0], rows[x[1]]["figure_id"]))[:60], 1
        ):
            rows[j].setdefault("channel_ranks", {})[name] = rank
            scores[j] = scores.get(j, 0) + {"lexical": 2, "labels": 0.35}.get(
                name, 1
            ) / (10 + rank)
    results = [
        dict(rows[j], rank=n, score=scores[j])
        for n, j in enumerate(sorted(scores, key=lambda j: -scores[j])[:limit], 1)
    ]
    from .regions import attach

    attach(results)
    add_references(lib, results)
    return {
        "query": q,
        "mode": mode
        if mode == "labels" or vq is not None or tq is not None
        else "lexical",
        "scope_documents": len(rows),
        "candidate_documents": len(scores),
        "returned_documents": len(results),
        "elapsed_ms": round((perf_counter() - start) * 1000),
        "results": results,
    }
