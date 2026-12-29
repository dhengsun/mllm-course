"""Logical labels are independent of disk layout. Only apply() moves originals."""

import json
import uuid
from contextlib import closing
from pathlib import Path

from . import archive, store
from .documents import excluded, digest, parse, inside
from .sdk import identity


def tree(root, folder=None):
    for p in sorted((folder or root).iterdir()):
        if excluded(p):
            continue
        yield str(p.relative_to(root)) + ("/" if p.is_dir() else "")
        if p.is_dir():
            yield from tree(root, p)


def refresh(lib):
    with closing(store.connect(lib)) as db:
        result = {k: store.index(db, lib.parent, k, lib) for k in ("text", "vision")}
    return result


def folder(value):
    parts = value.split("/")
    for part in parts:
        if (
            not part
            or part.startswith(".")
            or part != part.strip()
            or list(archive.topics(part)) != [part]
            or "," in part
        ):
            raise ValueError("无效分类")
    return parts


def entries(lib):
    root = lib.root.parent
    for row in lib.items():
        path = Path(row["path"])
        if not inside(root, path):
            continue
        uid = identity(row)
        chunks = lib.db.execute(
            "SELECT count(*) FROM chunks WHERE doc=?", (uid,)
        ).fetchone()[0]
        pages = lib.db.execute(
            "SELECT count(*) FROM pages WHERE doc=?", (uid,)
        ).fetchone()[0]
        yield dict(
            id=uid,
            title=row.get("title") or path.name,
            path=str(path.relative_to(root)),
            topic=row.get("topic") or "",
            tags=row.get("tags", []),
            pages=pages,
            chunks=chunks,
            year=row.get("year"),
            image="image_id" in row,
        )


def label(lib, ids, topic, tags=None):
    folder(topic)
    selected = [x for x in entries(lib) if x["id"] in ids and not x["image"]]
    if not selected or len(selected) != len(set(ids)):
        raise ValueError("请选择当前库的论文")
    with closing(store.connect(lib.root)) as db, db:
        for row in selected:
            values = tags if tags is not None else row["tags"]
            raw = json.dumps(list(dict.fromkeys(values)), ensure_ascii=False)
            db.execute(
                "INSERT OR REPLACE INTO manual VALUES(?,?,?)", (row["id"], topic, raw)
            )
            db.execute(
                "UPDATE docs SET topic=?,tags=? WHERE id=?", (topic, raw, row["id"])
            )
    return len(selected)


def classify(lib, topics, ids):
    labels = archive.topics(topics)
    decisions = []
    for x in entries(lib):
        if x["image"] or (x["id"] not in ids if ids else x["topic"]):
            continue
        path = lib.path(x["id"])
        if not inside(lib.root.parent, path):
            raise ValueError("文件超出当前库")
        if not x["chunks"]:
            continue
        decision = archive.classify(lib.db, parse(path), labels, True)
        decisions.append(
            dict(
                id=x["id"],
                path=x["path"],
                topic=decision["topic"],
                review=decision["review"],
            )
        )
    return decisions


def plan(lib, ids, mode):
    if mode not in ("move", "rename", "both"):
        raise ValueError("无效操作")
    root = lib.root.parent
    result, targets = [], set()
    for x in entries(lib):
        if (
            x["image"]
            or (ids and x["id"] not in ids)
            or (not x["topic"] and mode != "rename")
        ):
            continue
        src = root / x["path"]
        parent = src.parent if mode == "rename" else root.joinpath(*folder(x["topic"]))
        name = src.name if mode == "move" else archive.filename(x, src, "{year}{title}")
        dst = parent / name
        if dst == src:
            continue
        if not inside(root, dst):
            raise ValueError("目标越界或位于其他文献库")
        conflict = (
            dst.exists()
            or str(dst).casefold() in targets
            or any(p.exists() and not p.is_dir() for p in dst.parents)
        )
        targets.add(str(dst).casefold())
        result.append(
            dict(
                id=x["id"],
                src=x["path"],
                dst=str(dst.relative_to(root)),
                conflict=conflict,
            )
        )
    return result


def apply(lib, ids, mode, approved):
    rows = plan(lib, ids, mode)
    root = lib.root.parent
    if not rows or rows != approved or any(r["conflict"] for r in rows):
        raise ValueError("方案已变化或存在冲突，请重新预览")
    for r in rows:
        if digest(root / r["src"]) != r["id"]:
            raise ValueError("原件已变化，请更新索引")
    batch = "layout-" + uuid.uuid4().hex
    with closing(store.connect(lib.root)) as db:
        for r in rows:
            src, dst = root / r["src"], root / r["dst"]
            if not inside(root, src) or not inside(root, dst) or dst.exists():
                raise ValueError("目录已变化")
            with db:
                rid = db.execute(
                    """INSERT INTO moves
                    SELECT ?,?,?,id,'moving',topic,tags,topic,tags FROM docs WHERE id=?""",
                    (batch, str(src), str(dst), r["id"]),
                ).lastrowid
            archive.transfer(src, dst, r["id"])
            archive.finish(
                db,
                db.execute(
                    "SELECT rowid,* FROM moves WHERE rowid=?", (rid,)
                ).fetchone(),
                False,
            )
    return batch


def undo(lib, batch):
    if not batch.startswith("layout-"):
        raise ValueError("无效批次")
    with closing(store.connect(lib.root)) as db:
        for row in db.execute("SELECT src,dst FROM moves WHERE batch=?", (batch,)):
            if not all(inside(lib.root.parent, Path(p)) for p in row):
                raise ValueError("路径已变化")
        return archive.undo(db, batch)
