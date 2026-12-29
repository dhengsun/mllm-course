"""Journal each filesystem change before touching its source."""

from .control import checkpoint
import json
import re
import shutil
import uuid
from pathlib import Path

from pymupdf import FileDataError

from . import models
from .documents import digest, parse, scan
from .store import current, link, paper


def topics(raw):
    labels = {}
    for part in raw.split(","):
        label, _, description = part.strip().partition("=")
        label = label.strip()
        if not label:
            continue
        if (
            re.search(r'[\\/:*?"<>|\x00-\x1f]', label)
            or label.endswith(".")
            or re.fullmatch(
                r"con|prn|aux|nul|com\d|lpt\d", label.split(".")[0], re.IGNORECASE
            )
        ):
            raise ValueError(f"非法主题 {label}")
        if label.casefold() not in {s.casefold() for s in labels}:
            labels[label] = description.strip() or label
    if not labels:
        raise ValueError("主题不能为空")
    return labels


def label(db, uid, topic, tags):
    if not db.execute(
        "SELECT 1 FROM docs WHERE id=? AND kind='text'", (uid,)
    ).fetchone():
        raise ValueError("未知论文 ID")
    if len(topics(topic)) != 1 or "=" in topic or "," in topic:
        raise ValueError("请指定一个主分类")
    topic = topic.strip()
    values = list(topics(topic + "," + tags))
    with db:
        raw = json.dumps(values, ensure_ascii=False)
        db.execute("INSERT OR REPLACE INTO manual VALUES(?,?,?)", (uid, topic, raw))
        db.execute("UPDATE docs SET topic=?,tags=? WHERE id=?", (topic, raw, uid))
    return dict(document_id=uid, topic=topic, tags=values)


def classify(db, parsed, labels, dry):
    import numpy as np

    info, _, pieces = parsed
    body = " ".join(p["text"] for p in pieces if len(p["text"]) >= 40)[:650]
    summary = " ".join((info["title"], info["abstract"][:900], body)).strip()
    if not body and not info["abstract"] or len(summary) < 20:
        raise ValueError("无可分类文字，需复核")
    from .ranking import TOPICS, category_scores

    labels = {
        k: TOPICS.get(k.casefold(), v) if k == v else v for k, v in labels.items()
    }
    keys = [models.version("text") + ":" + v for v in labels.values()]
    vectors = []
    for key, value in zip(keys, labels.values()):
        cached = db.execute("SELECT vec FROM topics WHERE key=?", (key,)).fetchone()
        if cached:
            vec = np.frombuffer(cached[0], dtype=np.float32)
        else:
            vec = models.encode([value], "query")[0]
            if not dry:
                with db:
                    db.execute(
                        "INSERT OR IGNORE INTO topics VALUES(?,?)", (key, vec.tobytes())
                    )
        vectors.append(vec)
    # Encode fields separately so long abstracts do not eclipse the title.
    fields = [field for field in (info["title"], info["abstract"], body) if field]
    semantic = np.stack(vectors) @ models.encode(fields, "query").mean(axis=0)
    scores = category_scores(labels, [info["title"], info["abstract"], body], semantic)
    ranked = sorted(zip(labels, scores.tolist()), key=lambda x: -x[1])
    return {
        "topic": ranked[0][0],
        "scores": dict(ranked),
        "similarity": dict(zip(labels, semantic.tolist())),
        "basis": summary[:220],
        "review": len(ranked) > 1
        and (
            ranked[0][1] - ranked[1][1] < 0.02
            or ranked[0][0] != list(labels)[int(semantic.argmax())]
        ),
    }


def transfer(src, dst, uid, copy=False):
    """复制并校验后才移除源文件，独占创建目标以防覆盖。"""
    if src.is_symlink() or not src.is_file() or digest(src) != uid:
        raise ValueError("源文件已变化")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.parent.resolve() != dst.parent:
        raise ValueError("目标路径含符号链接")
    with src.open("rb") as source, dst.open("xb") as target:
        shutil.copyfileobj(source, target)
    shutil.copystat(src, dst)
    if digest(dst) != uid or digest(src) != uid:
        raise ValueError("文件校验失败，保留源文件")
    if not copy:
        src.unlink()


def finish(db, row, reverse):
    src, dst = (row["dst"], row["src"]) if reverse else (row["src"], row["dst"])
    prefix = "old" if reverse else ""
    with db:
        if reverse or not row["batch"].startswith("copy-"):
            db.execute("DELETE FROM paths WHERE path=? AND id=?", (src, row["id"]))
        link(db, dst, row["id"])
        db.execute(
            "UPDATE docs SET topic=?,tags=? WHERE id=?",
            (row[prefix + "topic"], row[prefix + "tags"], row["id"]),
        )
        db.execute(
            "UPDATE docs SET (topic,tags)=(SELECT topic,tags FROM manual WHERE doc=?) WHERE id=? AND EXISTS(SELECT 1 FROM manual WHERE doc=?)",
            (row["id"],) * 3,
        )
        db.execute(
            "UPDATE moves SET state=? WHERE rowid=?",
            ("undone" if reverse else "done", row["rowid"]),
        )


def recover(db):
    """依据操作日志与内容哈希恢复中断状态，冲突交给调用方处理。"""
    conflicts = []
    for r in db.execute(
        "SELECT rowid,* FROM moves WHERE state IN ('moving','undoing')"
    ).fetchall():
        reverse = r["state"] == "undoing"
        src, dst = Path(r["src"]), Path(r["dst"])
        if reverse:
            src, dst = dst, src
        if (
            (not src.exists() or r["batch"].startswith("copy-") and not reverse)
            and dst.is_file()
            and digest(dst) == r["id"]
        ):
            finish(db, r, reverse)
        elif src.is_file() and not dst.exists() and digest(src) == r["id"]:
            with db:
                db.execute(
                    "UPDATE moves SET state=? WHERE rowid=?",
                    ("done" if reverse else "cancelled", r["rowid"]),
                )
        else:
            conflicts.append({"batch": r["batch"], "src": str(src), "dst": str(dst)})
    return conflicts


def filename(info, src, template):
    title = info["title"].strip()
    if len(title) < 5:
        return src.name
    year = f"[{info['year']}] " if info["year"] else ""
    text = template.replace("{year}", year).replace("{title}", title)
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', " ", text).strip(" .")
    return (
        (stem.encode()[:210].decode(errors="ignore").strip() + src.suffix)
        if stem
        else src.name
    )


class Approval:
    def __init__(self, plan):
        self.batch = plan["batch"]
        self.files = {
            (r["src"], r["dst"], r["uid"], r["action"], r["topic"])
            for r in plan["results"]
        }
        self.used = False

    def consume(self, db, expected):
        if self.used or self.files != expected:
            self.used = True
            return False
        self.used = True
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS consumed(batch TEXT PRIMARY KEY)")
            return (
                db.execute(
                    "INSERT OR IGNORE INTO consumed VALUES(?)", (self.batch,)
                ).rowcount
                == 1
            )


def organize(
    db,
    source,
    labels,
    dest,
    dry,
    single,
    action="move",
    rename=True,
    template="{year}{title}",
    approved=None,
):
    if action not in ("link", "move", "copy"):
        raise ValueError("无效整理操作")
    batch = action + "-" + uuid.uuid4().hex
    if approved is not None:
        now = organize(db, source, labels, dest, True, single, action, rename, template)
        expected = {
            (r["src"], r["dst"], r["uid"], r["action"], r["topic"])
            for r in now["results"]
        }
        if not approved.consume(db, expected):
            return dict(
                now,
                results=[],
                errors=[dict(reason="审批已失效，请重新预览")],
                failed=1,
            )
        batch = approved.batch
        approved = expected
    files = [source] if single else list(scan(source, "text"))

    reserved = set()
    results = []
    errors = []
    for src in files:
        checkpoint()
        try:
            if src.suffix.lower() != ".pdf" or src.is_symlink():
                raise ValueError("仅支持普通 PDF")
            uid = digest(src)
            parsed = parse(src)
            manual = (
                db.execute(
                    "SELECT topic,tags FROM manual WHERE doc=?", (uid,)
                ).fetchone()
                if db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='manual'"
                ).fetchone()
                else None
            )
            if manual:
                if manual[0] not in labels:
                    raise ValueError("人工主分类不在本次主题中，保留原位")
                decision = dict(
                    topic=manual[0],
                    scores={manual[0]: 1.0},
                    basis="人工标注",
                    review=False,
                )
            else:
                decision = classify(db, parsed, labels, dry)
            folder = dest / decision["topic"]
            if folder.is_symlink():
                raise ValueError("主题目录不能为符号链接")
            name = filename(parsed[0], src, template) if rename else src.name
            dst = src if action == "link" else folder / name
            n = 0
            while src != dst and (
                dst.exists() or dst.is_symlink() or str(dst).casefold() in reserved
            ):
                n += 1
                dst = folder / f"{Path(name).stem}-{uid[:10]}-{n}{src.suffix}"
            reserved.add(str(dst).casefold())
            if (
                approved is not None
                and (str(src), str(dst), uid, action, decision["topic"]) not in approved
            ):
                raise ValueError("审批已失效，请重新预览")
            if not dry:
                if not current(db, uid, "text"):
                    paper(db, src, uid, parsed)
                prev = db.execute(
                    "SELECT topic,tags FROM docs WHERE id=?", (uid,)
                ).fetchone()
                tags = (
                    manual[1]
                    if manual
                    else json.dumps(
                        [
                            k
                            for k, v in decision["scores"].items()
                            if max(decision["scores"].values()) - v <= 0.02
                        ]
                    )
                )
                with db:
                    link(db, src, uid)
                    if src != dst:
                        rowid = db.execute(
                            "INSERT INTO moves VALUES(?,?,?,?,?,?,?,?,?)",
                            (
                                batch,
                                str(src),
                                str(dst),
                                uid,
                                "moving",
                                *prev,
                                decision["topic"],
                                tags,
                            ),
                        ).lastrowid
                    else:
                        db.execute(
                            "UPDATE docs SET topic=?,tags=? WHERE id=?",
                            (decision["topic"], tags, uid),
                        )
                if src != dst:
                    transfer(src, dst, uid, action == "copy")
                    finish(
                        db,
                        db.execute(
                            "SELECT rowid,* FROM moves WHERE rowid=?", (rowid,)
                        ).fetchone(),
                        False,
                    )
            results.append(
                dict(
                    uid=uid,
                    title=parsed[0]["title"],
                    action=action,
                    src=str(src),
                    dst=str(dst),
                    conflict=n > 0,
                    unchanged=src == dst,
                    **decision,
                )
            )
        except (OSError, ValueError, FileDataError) as exc:
            errors.append({"path": str(src), "reason": str(exc)})
    return {
        "batch": batch,
        "dry_run": dry,
        "results": results,
        "errors": errors,
        "failed": len(errors),
    }


def undo(db, batch):
    rows = db.execute(
        "SELECT rowid,* FROM moves WHERE batch=? AND state='done' ORDER BY rowid DESC",
        (batch,),
    ).fetchall()
    if not rows:
        raise ValueError("无可撤销记录")
    errors = []
    for r in rows:
        src, dst = Path(r["dst"]), Path(r["src"])
        if (
            (
                dst.exists()
                and not (
                    batch.startswith("copy-")
                    and dst.is_file()
                    and digest(dst) == r["id"]
                )
            )
            or dst.is_symlink()
            or not src.is_file()
            or src.is_symlink()
            or digest(src) != r["id"]
        ):
            errors.append(
                {"path": str(src), "reason": "文件已改动、缺失或原路径被占用"}
            )
            continue
        with db:
            db.execute("UPDATE moves SET state='undoing' WHERE rowid=?", (r["rowid"],))
        if batch.startswith("copy-") and dst.exists():
            src.unlink()
        else:
            transfer(src, dst, r["id"])
        finish(db, r, True)
    return {
        "restored": len(rows) - len(errors),
        "failed": len(errors),
        "errors": errors,
    }
