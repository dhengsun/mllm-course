"""Shared CLI for the course launcher and the installed paper command."""

import argparse
import json
import os
import sys
from pathlib import Path


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return int(value)


def parser(lang="zh"):
    en = lang == "en"
    p = argparse.ArgumentParser(
        prog="papyra",
        description="papyra · Local research workspace"
        if en
        else "papyra · 本地科研工作空间",
    )

    p.add_argument("--version", action="version", version="papyra 0.2.4")

    def common(cmd):
        cmd.add_argument(
            "--lang",
            choices=("zh", "en"),
            default=argparse.SUPPRESS,
            help="Interface language" if en else "界面语言",
        )
        cmd.add_argument("--local", action="store_true", default=argparse.SUPPRESS)
        cmd.add_argument(
            "--library",
            type=Path,
            default=argparse.SUPPRESS,
            help="Library directory" if en else "独立索引目录",
        )
        cmd.add_argument(
            "--format", choices=["text", "json"], default=argparse.SUPPRESS
        )

    common(p)
    sub = p.add_subparsers(dest="command", required=False)
    p.commands = sub.choices
    for name in [
        "label",
        "init",
        "migrate",
        "index_papers",
        "index_images",
        "add_paper",
        "organize_papers",
        "search_paper",
        "search_image",
        "undo",
        "models",
        "web",
        "shell",
        "mcp",
        "figures",
        "search_figure",
        "preview",
        "ocr",
    ]:
        cmd = sub.add_parser(name)
        common(cmd)
        if name in ("web", "shell"):
            cmd.add_argument("directory", nargs="?", type=Path)
            continue
        if name in ("mcp", "figures"):
            continue
        if name == "label":
            cmd.add_argument("uid")
            cmd.add_argument("--topic", required=True)
            cmd.add_argument("--tags", default="")
        elif name == "init":
            cmd.add_argument("path", type=Path)
        elif name == "migrate":
            cmd.add_argument(
                "action",
                choices=["status", "preflight", "backup", "upgrade", "rollback"],
            )
        elif name == "preview":
            cmd.add_argument("query", nargs="?", default="")
            cmd.add_argument("--no-open", action="store_true")
        elif name == "ocr":
            cmd.add_argument("uid")
            cmd.add_argument("--page", type=positive, default=1)
        elif name == "models":
            cmd.add_argument("action", choices=["prepare", "status"])
            cmd.add_argument("--group", choices=["core", "ocr"], default="core")
        elif name == "undo":
            cmd.add_argument("batch")
        elif name.startswith("search"):
            cmd.add_argument("query")
            cmd.add_argument("--top-k", type=positive, default=10)
            display = cmd.add_mutually_exclusive_group()
            display.add_argument("--files-only", action="store_true")
            display.add_argument(
                "--brief",
                action="store_true",
                help="One result per line" if en else "每条结果仅显示一行",
            )
            if name == "search_figure":
                cmd.add_argument("--paper-id")
                cmd.add_argument("--source", choices=["table", "figure"])
                cmd.add_argument(
                    "--mode",
                    choices=[
                        "lexical",
                        "labels",
                        "caption",
                        "context",
                        "vision",
                        "hybrid",
                        "ocr",
                    ],
                    default="hybrid",
                )
            if name == "search_paper":
                cmd.add_argument(
                    "--mode", choices=["lexical", "dense", "hybrid"], default="hybrid"
                )
                cmd.add_argument("--year", type=int)
                cmd.add_argument(
                    "--scope", choices=["both", "abstract", "body"], default="both"
                )
                for key in ("author", "topic", "paper-id", "tag"):
                    cmd.add_argument("--" + key)
        else:
            cmd.add_argument("path", type=Path)
            if name.startswith("index"):
                cmd.add_argument(
                    "--ocr",
                    choices=["off", "auto", "force"],
                    default="auto",
                    help="Recognize scanned and garbled pages in auto mode"
                    if en
                    else "auto 仅处理扫描和乱码页",
                )
            else:
                group = cmd.add_mutually_exclusive_group()
                for action in ("copy", "move", "link"):
                    group.add_argument(
                        "--" + action, dest="action", action="store_const", const=action
                    )
                cmd.add_argument("--no-rename", action="store_true")
                cmd.add_argument("--template", default="{year}{title}")
                cmd.add_argument("--topics", required=True)
                cmd.add_argument("--dest", type=Path)
                cmd.add_argument("--dry-run", action="store_true")
    return p


def run(a):
    from . import models

    if a.command == "models":
        if a.group == "ocr":
            from .ocr import engine, status

            info = status()
            if a.action == "prepare":
                if not info["available"]:
                    raise ValueError(info["install"])
                engine()
            return info
        return models.prepare() if a.action == "prepare" else models.status()
    # PyMuPDF diagnostics must never corrupt CLI JSON or MCP stdio.
    import pymupdf

    pymupdf.set_messages(stream=sys.stderr)
    from . import archive, store
    from .search import search

    from .workspace import initialize, locate, migrate

    if a.command == "init":
        return initialize(a.path.expanduser().resolve())
    ws = locate()
    directory = getattr(a, "directory", None)
    if directory is not None and hasattr(a, "library"):
        raise ValueError("请指定工作目录或 --library 其中之一")
    if os.getenv("PAPER_LIBRARY"):
        ws = Path(os.environ["PAPER_LIBRARY"])
    if a.command in ("web", "shell") and not hasattr(a, "library"):
        from . import profile, workspace

        if directory is None and not ws and sys.stdin.isatty():
            directory = workspace.choose(
                getattr(a, "lang", profile.read("ui.json", {}).get("language", "en"))
                == "en"
            )
        if directory is not None:
            ws = Path(initialize(directory)["library"])
        if ws and ws.name in workspace.MARKERS:
            profile.remember(ws.resolve().parent)
    if a.command == "web" and not (ws or hasattr(a, "library")):
        raise ValueError("papyra web <directory>")
    lib = (
        getattr(
            a, "library", ws or Path(__file__).resolve().parents[2] / "cache/library"
        )
        .expanduser()
        .resolve()
    )
    if a.command == "migrate":
        return migrate(lib, a.action)
    if a.command == "mcp":
        from .mcp_server import serve

        serve(lib)
        return None
    dry = getattr(a, "dry_run", False)
    db = store.connect(None if dry else lib)
    if dry and (lib / "paper.sqlite").is_file():
        import sqlite3

        read = sqlite3.connect((lib / "paper.sqlite").as_uri() + "?mode=ro", uri=True)
        read.backup(db)
        read.close()
        db.executescript(store.SCHEMA)
    if a.command == "label":
        return archive.label(db, a.uid, a.topic, a.tags)
    if not getattr(a, "dry_run", False) and (pending := archive.recover(db)):
        print("待复核移动", pending, file=sys.stderr)
    from .sdk import Library

    if a.command == "web":
        from .workbench import serve

        db.close()
        return serve(lib)
    if a.command == "shell":
        if sys.stdin.isatty() and sys.stdout.isatty():
            from .tui import Papyra

            db.close()
            from . import profile

            while lib:
                target = Papyra(
                    lib, getattr(a, "lang", None), getattr(a, "local", False)
                ).run()
                if not target:
                    break
                lib = Path(initialize(target)["library"])
                profile.remember(lib.parent)
            return None
        from .shell import interactive

        interactive(lib, getattr(a, "local", False))
        return None
    if a.command == "ocr":
        from .ocr import apply

        return apply(db, lib, Library(lib).path(a.uid), a.uid, a.page)
    if a.command == "figures":
        from .figures import build

        return build(Library(lib))
    if a.command == "search_figure":
        return Library(lib).search_figures(
            a.query,
            {
                k: v
                for k, v in {
                    "mode": a.mode,
                    "source": a.source,
                    "paper_id": a.paper_id,
                }.items()
                if v
            },
            a.top_k,
        )
    if a.command == "preview":
        import time
        import webbrowser

        from .web import Preview, snapshot

        reader = Library(lib)
        snap = reader.retrieve(a.query) if a.query else snapshot(reader, reader.items())
        server = Preview(reader, snap)
        print(server.url, flush=True)
        if not a.no_open:
            webbrowser.open(server.url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            server.close()
        return None
    if a.command == "undo":
        return archive.undo(db, a.batch)
    if a.command.startswith("search"):
        filters = {
            k: getattr(a, k, None)
            for k in ("author", "year", "topic", "paper_id", "tag")
        }
        if a.command == "search_paper":
            from contextlib import closing
            from .retrieval import ranked_papers

            db.close()
            with closing(Library(lib)) as reader:
                return ranked_papers(
                    reader, a.query.strip(), filters, a.top_k, a.mode, a.scope
                )
        return search(
            db,
            a.query.strip(),
            "vision" if a.command == "search_image" else "text",
            getattr(a, "mode", "dense"),
            a.top_k,
            scope=getattr(a, "scope", "both"),
            **filters,
        )
    if a.path.expanduser().is_symlink():
        raise ValueError("不接受符号链接入口")
    src = a.path.expanduser().resolve(strict=True)
    from .documents import inside

    if lib.name == ".papyra-agent" and not inside(lib.parent, src):
        raise ValueError("目录超出当前文献库，请切换工作空间")
    if a.command.startswith("index"):
        if a.ocr == "force":
            print(f"强制识别目录 {src} 下的非空页面或图片", file=sys.stderr)
        return store.index(
            db, src, "text" if a.command == "index_papers" else "vision", lib, a.ocr
        )
    single = a.command == "add_paper"
    dest = (
        a.dest.expanduser().resolve()
        if a.dest
        else lib.parent / "papers"
        if lib.name == ".paper"
        else src.parent
        if single
        else src
    )
    if lib.name == ".papyra-agent" and not inside(lib.parent, dest):
        raise ValueError("目标超出当前文献库")
    return archive.organize(
        db,
        src,
        archive.topics(a.topics),
        dest,
        a.dry_run,
        single,
        a.action or "move",
        not a.no_rename,
        a.template,
        getattr(a, "approved", None),
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if (
        argv
        and not argv[0].startswith("-")
        and (
            "/" in argv[0]
            or argv[0] in (".", "..", "~")
            or (Path(argv[0]).is_dir() and argv[0] not in parser().commands)
        )
    ):
        argv.insert(0, "shell")
    p = parser(
        "zh"
        if "--lang=zh" in argv
        or any(k == "--lang" and v == "zh" for k, v in zip(argv, argv[1:]))
        else "en"
    )
    a = p.parse_args(argv)
    if a.command is None:
        if not sys.stdin.isatty():
            p.print_help()
            return 0
        a.command = "shell"
    en = getattr(a, "lang", "zh") == "en"
    output = getattr(a, "format", "text")
    if hasattr(a, "files_only") and (
        not a.query.strip() or ((a.files_only or a.brief) and output == "json")
    ):
        p.error(
            "Provide a query and do not combine --files-only or --brief with JSON"
            if en
            else "查询不能为空，--files-only 或 --brief 与 JSON 不能同时使用"
        )
    try:
        result = run(a)
        if result is None:
            return 0
    except (OSError, ValueError, RuntimeError) as exc:
        if output == "json":
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(exc, file=sys.stderr)
        return 1
    if output == "json":
        print(json.dumps(result, ensure_ascii=False))
    elif getattr(a, "files_only", False):
        for row in result["results"]:
            print(row["path"])
    else:
        from .presentation import summary

        lines = summary(result, en, compact=getattr(a, "brief", False))
        print(
            "\n".join(lines)
            if lines is not None
            else json.dumps(result, ensure_ascii=False, indent=2)
        )
    if result.get("failed"):
        return (
            3
            if any(
                result.get(k)
                for k in ("added", "updated", "reused", "results", "restored")
            )
            else 1
        )
    return 0
