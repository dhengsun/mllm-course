from .control import checkpoint
import json
import sqlite3
from pathlib import Path

from pymupdf import FileDataError

from . import models
from .documents import digest, parse, scan, split, words

SCHEMA = """
CREATE TABLE IF NOT EXISTS manual(doc TEXT PRIMARY KEY,topic TEXT,tags TEXT);
CREATE TABLE IF NOT EXISTS summaries(doc TEXT PRIMARY KEY,vec BLOB,signature TEXT);
CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY,kind TEXT,version TEXT,meta TEXT,topic TEXT,tags TEXT);
CREATE TABLE IF NOT EXISTS paths(path TEXT PRIMARY KEY,id TEXT);
CREATE INDEX IF NOT EXISTS by_doc ON paths(id);
CREATE TABLE IF NOT EXISTS pages(doc TEXT,page INTEGER,rotation INTEGER,quality TEXT,PRIMARY KEY(doc,page));
CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY,doc TEXT,data TEXT,vec BLOB);
CREATE INDEX IF NOT EXISTS by_parent ON chunks(doc);
CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(id UNINDEXED,doc UNINDEXED,body);
CREATE TABLE IF NOT EXISTS moves(batch TEXT,src TEXT,dst TEXT,id TEXT,state TEXT,oldtopic TEXT,oldtags TEXT,topic TEXT,tags TEXT);
CREATE TABLE IF NOT EXISTS topics(key TEXT PRIMARY KEY,vec BLOB);
"""


def connect(root):
    if root is not None:
        root.mkdir(parents=True, exist_ok=True)
        old = root / "paper.sqlite"
        if old.is_file() and old.stat().st_size:
            check = sqlite3.connect(old.resolve().as_uri() + "?mode=ro", uri=True)
            tables = {x[0] for x in check.execute("SELECT name FROM sqlite_master")}
            check.close()
            if "docs" in tables and "summaries" not in tables:
                from .workspace import migrate

                migrate(root.resolve(), "upgrade")
    db = sqlite3.connect(
        root / "paper.sqlite" if root is not None else ":memory:", timeout=30
    )
    db.row_factory = sqlite3.Row
    if not db.execute("select sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0]:
        raise RuntimeError("SQLite 缺少 FTS5")
    db.executescript(SCHEMA)
    return db


def link(db, path, uid):
    db.execute("INSERT OR REPLACE INTO paths VALUES(?,?)", (str(path), uid))


def save(db, uid, kind, info, pages, pieces, vectors, summary=None):
    with db:
        db.execute(
            """INSERT INTO docs VALUES(?,?,?,?,NULL,NULL)
          ON CONFLICT(id) DO UPDATE SET version=excluded.version,meta=excluded.meta""",
            (uid, kind, models.version(kind), json.dumps(info, ensure_ascii=False)),
        )
        if kind == "text":
            db.execute(
                "INSERT OR REPLACE INTO summaries VALUES(?,?,?)",
                (
                    uid,
                    None if summary is None else summary.tobytes(),
                    models.version(kind),
                ),
            )
        for table in ("pages", "chunks", "terms"):
            db.execute(f"DELETE FROM {table} WHERE doc=?", (uid,))
        db.executemany("INSERT INTO pages VALUES(?,?,?,?)", [(uid, *p) for p in pages])
        for i, (piece, vec) in enumerate(zip(pieces, vectors, strict=True)):
            key = f"{uid}:{i}"
            db.execute(
                "INSERT INTO chunks VALUES(?,?,?,?)",
                (key, uid, json.dumps(piece, ensure_ascii=False), vec.tobytes()),
            )
            if kind == "text":
                db.execute(
                    "INSERT INTO terms VALUES(?,?,?)", (key, uid, words(piece["text"]))
                )


def current(db, uid, kind):
    if (
        kind == "text"
        and not db.execute(
            "SELECT 1 FROM summaries WHERE doc=? AND signature=?",
            (uid, models.version(kind)),
        ).fetchone()
    ):
        return False
    return db.execute(
        "SELECT 1 FROM docs WHERE id=? AND version=?", (uid, models.version(kind))
    ).fetchone()


def paper(db, path, uid, parsed=None):
    info, pages, pieces = parsed or parse(path)
    if pieces:
        pieces = list(split(pieces, models.load("text")[1]))
    vectors = []
    if pieces:
        order = sorted(range(len(pieces)), key=lambda i: len(pieces[i]["text"]))
        encoded = models.encode([pieces[i]["text"] for i in order])
        vectors = [None] * len(order)
        for i, v in zip(order, encoded, strict=True):
            vectors[i] = v
    summary = None
    if pieces and (info["title"] + info["abstract"]).strip():
        import numpy as np

        parts = list(
            split(
                [dict(pieces[0], text=info["title"] + " " + info["abstract"])],
                models.load("text")[1],
            )
        )
        if parts:
            summary = models.encode([part["text"] for part in parts]).mean(axis=0)
            summary /= max(np.linalg.norm(summary), 1e-9)
    save(db, uid, "text", info, pages, pieces, vectors, summary)


def index(db, root, kind, library, ocr="off"):
    files = list(scan(root, kind))
    known = {
        r["path"]: r["id"]
        for r in db.execute(
            "SELECT path,id FROM paths JOIN docs USING(id) WHERE kind=?", (kind,)
        )
        if Path(r["path"]).is_relative_to(root)
    }
    counts = {
        "added": 0,
        "reused": 0,
        "updated": 0,
        "missing": 0,
        "failed": 0,
        "errors": [],
        "needs_review": [],
        "ocr": [],
    }
    pending = {}

    def flush():
        if not pending:
            return
        vecs = models.encode([item[0] for item in pending.values()], "image")
        folder = library / "thumbs"
        folder.mkdir(exist_ok=True)
        for (uid, (im, locations)), v in zip(pending.items(), vecs, strict=True):
            thumb = folder / (uid + ".jpg")
            im.thumbnail((256, 256))
            im.save(thumb)
            save(db, uid, kind, {"thumbnail": str(thumb)}, [], [{}], [v])
            for path in locations:
                with db:
                    link(db, path, uid)
        pending.clear()

    for path in files:
        checkpoint()
        prior = known.pop(str(path), None)
        try:
            uid = digest(path)
            reuse = current(db, uid, kind) or uid in pending
            if not reuse:
                if kind == "text":
                    paper(db, path, uid)
                    if db.execute(
                        "SELECT 1 FROM pages WHERE doc=? AND quality!='native'", (uid,)
                    ).fetchone():
                        counts["needs_review"].append(str(path))
                else:
                    from PIL import Image, ImageOps

                    with Image.open(path) as src:
                        im = ImageOps.exif_transpose(src).convert("RGB")
                        im.thumbnail((1024, 1024))
                    pending[uid] = (im, [])
            if uid in pending:
                pending[uid][1].append(path)
            else:
                with db:
                    link(db, path, uid)
            counts[
                "updated"
                if prior and (prior != uid or not reuse)
                else "reused"
                if reuse
                else "added"
            ] += 1
        except (OSError, ValueError, FileDataError) as exc:
            counts["failed"] += 1
            counts["errors"].append({"path": str(path), "reason": str(exc)})
            if prior:
                with db:
                    db.execute("DELETE FROM paths WHERE path=?", (str(path),))
        if len(pending) >= 12:
            flush()
    flush()
    with db:
        for p in known:
            if not Path(p).exists():
                db.execute("DELETE FROM paths WHERE path=?", (p,))
                counts["missing"] += 1
    if ocr != "off":
        from .ocr import process

        counts["ocr"] = []
        for path in files:
            checkpoint()
            row = db.execute(
                "SELECT id FROM paths WHERE path=?", (str(path),)
            ).fetchone()
            if row:
                for record in process(db, library, path, row[0], ocr):
                    counts["ocr"].append(dict(path=str(path), **record))
    if library is not None:
        registry = library / "roots.json"
        roots = json.loads(registry.read_text()) if registry.exists() else {}
        roots[f"{kind}:{root}"] = [str(root), kind]
        registry.write_text(json.dumps(roots, ensure_ascii=False))
    return counts
