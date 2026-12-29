"""Offline single-writer upgrades. Keep the V1 snapshot immutable."""

import os
import sqlite3
import uuid
from pathlib import Path

from . import store


MARKERS = (".papyra-agent", ".paper")


def locate(root=None):
    root = (root or Path.cwd()).expanduser().resolve()
    for marker in MARKERS:
        lib = root / marker
        if lib.is_symlink() or (lib / "paper.sqlite").is_symlink():
            raise ValueError("工作空间不能使用符号链接")
        if (lib / "paper.sqlite").is_file():
            return lib


def initialize(root, *, legacy=False):
    root = root.expanduser().resolve()
    lib = locate(root) or root / MARKERS[int(legacy)]
    if legacy:
        for name in ("papers", "images", "notes"):
            (root / name).mkdir(parents=True, exist_ok=True)
    store.connect(lib).close()
    return {"workspace": str(root), "library": str(lib)}


def choose(en=False):
    from .profile import recent

    choices = list(dict.fromkeys([Path.cwd(), *recent()]))
    print("papyra  /  " + ("Workspaces" if en else "选择文献库"))
    for i, path in enumerate(choices, 1):
        print(f"  {i}   {path}")
    raw = (
        input("Number or folder [1] › " if en else "编号或新目录路径 [1] › ").strip()
        or "1"
    )
    if raw.isdecimal():
        if 1 <= int(raw) <= len(choices):
            return choices[int(raw) - 1]
        raise ValueError("Invalid workspace" if en else "无效的工作空间")
    return Path(raw).expanduser().resolve()


def inspect(path):
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    with db:
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("索引校验失败")
        version = (
            2
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='summaries'"
            ).fetchone()
            else 1
        )
        counts = {
            name: db.execute("SELECT count(*) FROM " + name).fetchone()[0]
            for name in ("docs", "paths", "chunks", "moves")
        }
        counts["summaries"] = (
            db.execute(
                "SELECT count(*) FROM summaries WHERE vec IS NOT NULL"
            ).fetchone()[0]
            if version == 2
            else 0
        )
    db.close()
    return dict(version=version, **counts)


def migrate(root, action):
    src = root / "paper.sqlite"
    bak = root / "v1-backup.sqlite"
    before = inspect(src)
    if (
        action in ("status", "preflight")
        or action == "upgrade"
        and before["version"] == 2
    ):
        return dict(before, backup=bak.exists())
    if any(Path(str(src) + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("请先关闭库并完成日志恢复")
    if action == "rollback" and not bak.is_file():
        raise ValueError("未找到升级前快照")

    def snapshot(source):
        tmp = root / (uuid.uuid4().hex + ".sqlite")
        a = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
        b = sqlite3.connect(tmp)
        a.backup(b)
        b.close()
        a.close()
        if inspect(tmp) != inspect(source):
            raise ValueError("快照不一致")
        return tmp

    if action == "backup":
        path = snapshot(src)
        return dict(before, snapshot=path.name)
    if action == "rollback":
        saved = snapshot(src)
        tmp = snapshot(bak)
    else:
        if not bak.exists():
            os.link(snapshot(src), bak)
        elif bak.read_bytes() != snapshot(src).read_bytes():
            raise ValueError("旧备份与当前库不同，拒绝覆盖")
        tmp = snapshot(src)
        db = sqlite3.connect(tmp)
        db.executescript(store.SCHEMA)
        db.close()
        after = inspect(tmp)
        if any(after[k] != before[k] for k in ("docs", "paths", "chunks", "moves")):
            raise ValueError("迁移记录数变化")
        saved = bak
    os.replace(tmp, src)
    return dict(inspect(src), snapshot=saved.name)
