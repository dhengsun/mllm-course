"""Interactive shell. A rank belongs to exactly one immutable search snapshot."""

import json
import os
import re
import sqlite3
import shlex
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from . import models, workflows, planner
from .sdk import Library, identity
from .retrieval import ranked_papers
from .web import Preview, export, snapshot

HELP = """/search 关键词 [--year 2021 --author He --topic CV --top-k 10]
/find 标题、作者或年份
/grep 正文
/similar 1
/image 中文描述
/screenshot 图片路径
/figure masking ratio [--source table --paper-id ID]
/library
/stats
/tree --by path|year|topic|author
/filter --year 2021 （无参数重置）
/next
/prev
/path 1
/open 1
/outline 1
/read 1 Method [--cursor 0]
/page 1 4
/preview
/sources
/export 1 3 --format html|markdown|bibtex|json [--out 文件]
/index 目录 --type papers|images [--ocr auto|off|force]
/update
/ocr 1 --page 4
/figures
/add PDF --topics CV,NLP,RL
/organize 目录 --topics CV,NLP,RL
/duplicates
/label 1 --topic CV --tags MAE,ViT
/undo 批次
/mode search|agent|api
/resume [编号]
/cost
/compact
/ask 问题 [@1 @3] [--images]
/review 1
/compare 1 2
/research 主题
/skills
/classify 1 --topics CV,NLP --strategy local|hybrid|cloud
/enrich 1 2
/save
/model
/config
/status
/history [编号]
/clear
/help
/exit"""


def pop(args, key, default=None):
    if key not in args:
        return default
    i = args.index(key)
    if i + 1 >= len(args):
        raise ValueError(key + " 缺少值")
    args.pop(i)
    return args.pop(i)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2)


class Session:
    def __init__(self, root, emit=print, confirm=None, local=False):
        self.lib = Library(root)
        self.root = self.lib.root
        self.emit = emit
        self.confirm = confirm or (
            lambda message: input(message + " [y/N] ").strip().lower() == "y"
        )
        self.local = local
        self.cfg = {} if local else planner.settings(self.root)
        self.journal = sqlite3.connect(self.root / "sessions.sqlite")
        self.journal.execute(
            "CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,session TEXT,kind TEXT,data TEXT)"
        )
        self.session = str(time.time_ns())
        self.history = []
        self.sources = []
        self.turns = []
        self.compacted = False
        for sid, value in self.journal.execute(
            "SELECT session,data FROM events WHERE kind='snapshot' ORDER BY id"
        ):
            self.history.append(json.loads(value))
            self.sources.append(sid)
        self.current = None
        self.offset = 0
        self.visible = []
        self.mode = "agent" if self.cfg else "search"
        self.servers = []
        self.answer = None

    def record(self, kind, value):
        with self.journal:
            self.journal.execute(
                "INSERT INTO events(session,kind,data) VALUES(?,?,?)",
                (self.session, kind, json.dumps(value, ensure_ascii=False)),
            )

    def sessions(self):
        # Read a single record per session instead of decoding every search result.
        rows = self.journal.execute("""
            WITH threads AS (
                SELECT session, MAX(id) AS last_id,
                       COALESCE(MIN(CASE WHEN kind='turn' THEN id END), MIN(id)) AS first_id
                FROM events WHERE kind IN ('turn','snapshot') GROUP BY session
            )
            SELECT threads.session, events.data FROM threads
            JOIN events ON events.id=threads.first_id ORDER BY threads.last_id DESC
        """)
        titles = []
        for sid, raw in rows:
            data = json.loads(raw)
            label = data.get("question") or data.get("query") or sid
            titles.append((sid, " ".join(label.split())[:64]))
        return titles

    def restore(self, sid):
        events = [
            (k, json.loads(v))
            for k, v in self.journal.execute(
                "SELECT kind,data FROM events WHERE session=? AND kind IN ('snapshot','turn') ORDER BY id",
                (sid,),
            )
        ]
        if not events:
            raise ValueError("未知会话")
        self.session = sid
        self.compacted = False
        self.turns = [v for k, v in events if k == "turn"]
        self.answer = self.turns[-1] if self.turns else None
        self.current = next((v for k, v in reversed(events) if k == "snapshot"), None)
        self.visible = self.current["results"] if self.current else []
        self.offset = 0
        return events

    def close(self):
        self.journal.close()
        for server in self.servers:
            server.close()
        self.lib.close()

    def stats(self):
        items = list(self.lib.items())
        papers = sum("document_id" in x for x in items)
        size = sum(x.stat().st_size for x in self.root.rglob("*") if x.is_file())
        self.emit(
            f"papyra  /  {papers} 篇论文  ·  {len(items) - papers} 张图片  ·  {size / 2**20:.1f} MiB"
        )
        self.emit(
            str(self.root)
            + "  ·  "
            + ("对话已启用" if self.mode == "agent" else "本地检索")
        )
        self.emit(
            "  ".join(
                {"text": "文本模型", "vision": "图像模型"}[k]
                + (" 缺少模型" if v["missing"] else " 就绪")
                for k, v in models.status().items()
            )
        )
        self.emit("输入 / 查看操作  ·  /index 目录 --type papers  ·  /exit 退出")

    def show(self, snap=None, remember=True):
        if snap is not None:
            self.current = snap
            self.offset = 0
            self.visible = snap["results"]
            if remember:
                self.history.append(snap)
                self.sources.append(self.session)
                if not snap.get("agent_context"):
                    self.record("snapshot", dict(snap, user_search=True))
        if self.current is None:
            raise ValueError("请先搜索或输入 /library")
        total = len(self.visible)
        s = self.current
        if snap and snap.get("agent_context"):
            return
        if getattr(self, "display_results", None):
            self.display_results(s, self.visible, self.offset)
            return
        self.emit(
            f"{s['query'][:70]}  ·  候选 {s.get('candidate_documents', len(s['results']))}  返回 {len(s['results'])}  显示 {self.offset + 1 if total else 0}–{min(total, self.offset + 5)}/{total}  {s.get('elapsed_ms', 0)} ms"
        )
        for item in self.visible[self.offset : self.offset + 5]:
            self.emit(
                f"#{item['rank']}  {item.get('title') or Path(item['path']).name}  {item.get('year') or ''}"
            )
            for hit in item.get("matches", [])[:1]:
                self.emit(
                    (f"    p.{hit['page']}" if hit["page"] else "    摘要")
                    + "  "
                    + hit["text"][:170]
                )
        if not total:
            self.emit("没有结果，请调整关键词或先导入资料")
        if total > 5:
            self.emit("/next  /prev  ·  /preview  ·  /path 编号")

    def item(self, ref):
        if self.current is None:
            raise ValueError("请先搜索")
        n = int(str(ref).lstrip("@"))
        for x in self.current["results"]:
            if x["rank"] == n:
                return dict(x, path=str(self.lib.path(identity(x))))
        raise ValueError("编号超出当前结果范围，请查看 /history")

    def import_workspace(self):
        from .catalog import refresh

        if self.root.name not in (".papyra-agent", ".paper"):
            raise ValueError("请在新工作空间使用 /import，旧库可使用 /index")
        if self.confirm("扫描并索引工作空间中的论文和图片？原件保持不变。"):
            if not self.local and any(x["missing"] for x in models.status().values()):
                if not self.confirm("联网下载本地检索模型（约 1.2 GB）？"):
                    return
                models.prepare()
            return refresh(self.root)

    def answer_action(self, cmd, answer):
        if cmd == "sources":
            from .grounding import sources

            rows = sources(self.lib, (answer or {}).get("citations", []))
            server = Preview(
                self.lib, snapshot(self.lib, rows, answer.get("question") or "Sources")
            )
            self.servers.append(server)
            if not webbrowser.open(server.url):
                self.emit(server.url)
            return
        if cmd != "save" or not answer:
            raise ValueError("暂无可保存的结果")
        notes = self.root / "notes"
        notes.mkdir(exist_ok=True)
        path = notes / f"{time.time_ns()}.json"
        with path.open("x") as f:
            f.write(dump(answer))
        self.emit(str(path))

    def handle(self, line):
        from .cli import parser, run

        if not line.strip():
            return
        if line.startswith("/"):
            cmd, *args = shlex.split(line)
            cmd = cmd[1:]
        else:
            # User prose is not shell syntax. Preserve apostrophes and unmatched quotes.
            cmd = "ask" if self.mode in ("api", "agent") else "search"
            args = line.split() if cmd == "ask" else [line]
        lib = self.lib

        def invoke(name, a):
            return run(parser().parse_args(["--library", str(self.root), name, *a]))

        if cmd in ("", "help"):
            self.emit(HELP)
        elif cmd in ("stats", "status"):
            self.stats()
        elif cmd == "clear":
            self.emit("\033[2J\033[H")
        elif cmd == "import":
            result = self.import_workspace()
            if result is not None:
                self.emit(dump(result))
        elif cmd == "library":
            self.show(snapshot(lib, lib.items()))
        elif cmd == "resume":
            i = int(args[0]) if args else len(self.history)
            if not 1 <= i <= len(self.history):
                raise ValueError("无可恢复快照")
            snap = self.history[i - 1]
            for row in snap["results"]:
                self.lib.path(identity(row))
            self.session = self.sources[i - 1]
            self.turns = [
                json.loads(x[0])
                for x in self.journal.execute(
                    "SELECT data FROM events WHERE session=? AND kind='turn' ORDER BY id",
                    (self.session,),
                )
            ]
            self.answer = self.turns[-1] if self.turns else None
            self.show(snap, False)
        elif cmd == "cost":
            self.emit(
                dump(
                    dict(
                        requests=sum(x["requests"] for x in self.turns),
                        tokens=sum(x["tokens"] for x in self.turns),
                        cost="未知" if self.turns else 0,
                    )
                )
            )
        elif cmd == "compact":
            self.compacted = True
            self.emit("保留最近两轮和当前快照，历史仍可恢复")
        elif cmd == "history":
            if args:
                i = int(args[0])
                if not 1 <= i <= len(self.history):
                    raise ValueError("历史编号越界")
                self.show(self.history[i - 1], False)
            else:
                for i, s in enumerate(self.history, 1):
                    self.emit(f"{i}  {s['query'][:90]}")
        elif cmd in ("next", "prev"):
            self.offset = max(
                0,
                min(
                    max(0, (len(self.visible) - 1) // 5 * 5),
                    self.offset + (5 if cmd == "next" else -5),
                ),
            )
            self.show()
        elif cmd == "screenshot":
            path = Path(" ".join(args)).expanduser()
            if not path.is_file():
                raise ValueError("请输入截图文件路径")
            with path.open("rb") as stream:
                self.show(lib.search_screenshot(stream.read(12_000_001)))
        elif cmd in ("auto", "all"):
            self.show(
                lib.retrieve(" ".join(args), "automatic" if cmd == "auto" else "all")
            )
        elif cmd in ("search", "grep", "image", "figure", "filter", "find"):
            filters = {
                k: v
                for k in ("author", "topic", "year", "paper_id", "source", "tag")
                if (v := pop(args, "--" + k.replace("_", "-")))
            }
            if "year" in filters:
                filters["year"] = int(filters["year"])
            limit = int(pop(args, "--top-k", 10))
            if limit < 1:
                raise ValueError("top-k 必须大于零")
            mode = pop(args, "--mode", "hybrid")
            scope = pop(args, "--scope", "both")
            q = " ".join(args)
            if cmd == "filter":
                if not self.current:
                    raise ValueError("请先搜索")
                self.visible = [
                    x
                    for x in self.current["results"]
                    if all(
                        str(v).casefold()
                        in str(x.get("tags" if k == "tag" else k)).casefold()
                        for k, v in filters.items()
                    )
                ]
                self.offset = 0
                return self.show()
            if not q:
                raise ValueError("请输入查询内容")
            if cmd == "find":
                rows = [
                    x
                    for x in lib.items()
                    if q.casefold()
                    in " ".join(
                        str(x.get(k, "")) for k in ("title", "year", "author", "topic")
                    ).casefold()
                ]
                self.show(
                    snapshot(
                        lib, [dict(x, rank=i) for i, x in enumerate(rows[:limit], 1)], q
                    )
                )
            elif cmd == "image":
                self.show(lib.search_images(q, filters, limit))
            elif cmd == "figure":
                self.show(lib.search_figures(q, dict(filters, mode=mode), limit))
            else:
                self.show(
                    ranked_papers(
                        lib,
                        q,
                        filters,
                        limit,
                        "lexical" if cmd == "grep" else mode,
                        scope,
                    )
                )
        elif cmd in ("open", "path", "page", "outline", "read", "similar", "ocr"):
            x = self.item(args[0])
            uid = identity(x)
            if cmd == "path":
                self.emit(x["path"])
            elif cmd == "open":
                if sys.platform == "win32":
                    os.startfile(x["path"])
                else:
                    subprocess.Popen(
                        ["open" if sys.platform == "darwin" else "xdg-open", x["path"]]
                    )
            elif cmd == "page":
                self.emit(dump(lib.read_page(uid, int(args[1]))))
            elif cmd == "outline":
                self.emit(dump(lib.get_outline(uid)))
            elif cmd == "read":
                cursor = int(pop(args, "--cursor", 0))
                self.emit(dump(lib.read_section(uid, " ".join(args[1:]), cursor)))
            elif cmd == "similar":
                self.show(lib.similar(uid))
            else:
                self.emit(dump(invoke("ocr", [uid, *args[1:]])))
        elif cmd == "tree":
            by = pop(args, "--by", "path")
            if by not in {"path", "year", "author", "topic"}:
                raise ValueError("分组不支持")
            groups = {}
            for x in self.visible:
                k = (
                    Path(lib.path(identity(x), False)).parent
                    if by == "path"
                    else x.get(by)
                )
                groups.setdefault(str(k or "未知"), []).append(x)
            for k, rows in groups.items():
                self.emit(k)
                for r in rows:
                    self.emit(
                        f"  └─ #{r['rank']} {r.get('title') or Path(r['path']).name}"
                    )
        elif cmd in ("sources", "save"):
            self.answer_action(cmd, self.answer)
        elif cmd in ("preview", "export"):
            if self.current is None:
                self.show(snapshot(lib, lib.items()))
            snap = dict(self.current, results=self.visible)
            if cmd == "preview":
                server = Preview(lib, snap)
                self.servers.append(server)
                self.emit(server.url)
                webbrowser.open(server.url)
            else:
                fmt = pop(args, "--format", "html")
                path = Path(
                    pop(
                        args,
                        "--out",
                        self.root
                        / "exports"
                        / f"{time.time_ns()}.{ {'markdown': 'md', 'bibtex': 'bib'}.get(fmt, fmt) }",
                    )
                )
                if args:
                    snap["results"] = [self.item(i) for i in args]
                self.emit(export(lib, snap, fmt, path))
        elif cmd == "index":
            kind = pop(args, "--type", "papers")
            if kind not in ("papers", "images"):
                raise ValueError("仅支持 papers 或 images")
            self.emit(dump(invoke("index_" + kind, args)))
        elif cmd == "update":
            roots = self.root / "roots.json"
            if not roots.exists():
                raise ValueError("请先 /index 登记目录")
            for path, k in json.loads(roots.read_text()).values():
                self.emit(
                    dump(
                        invoke(
                            "index_papers" if k == "text" else "index_images", [path]
                        )
                    )
                )
        elif cmd == "label":
            row = self.item(args[0])
            if self.confirm("保存人工主分类与标签？"):
                self.emit(dump(invoke("label", [identity(row), *args[1:]])))
        elif cmd == "duplicates":
            self.emit(
                dump(
                    [
                        dict(x)
                        for x in lib.db.execute(
                            "SELECT id,group_concat(path,char(10)) AS paths FROM paths GROUP BY id HAVING count(*)>1"
                        )
                    ]
                )
            )
        elif cmd in ("add", "organize"):
            name = "add_paper" if cmd == "add" else "organize_papers"
            if any(x.startswith("--library") for x in args):
                raise ValueError("请在启动时选择库")
            plan = invoke(name, [*args, "--dry-run"])
            self.emit(dump(plan))
            if (
                "--dry-run" not in args
                and plan["results"]
                and self.confirm("按以上清单执行？")
            ):
                opts = parser().parse_args(["--library", str(self.root), name, *args])
                opts.approved = planner.approved(plan)
                self.emit(dump(run(opts)))
        elif cmd in ("undo", "figures"):
            if cmd == "figures" or self.confirm("撤销这批移动？"):
                self.emit(dump(invoke(cmd, args)))
        elif cmd == "mode":
            if args not in (["search"], ["api"], ["agent"]):
                raise ValueError("可选 search、agent 或 api")
            self.mode = args[0]
            if self.mode != "search" and self.cfg:
                self.mode = "agent"
            elif (
                self.local
                or self.mode == "agent"
                or self.mode == "api"
                and not workflows.configuration(self.root)
            ):
                self.mode = "search"
                self.emit("未启用端点，使用本地检索")
        elif cmd in ("model", "config"):
            self.emit(
                dump(
                    dict(
                        mode=self.mode,
                        agent_model=self.cfg.get("env", {}).get("model_env"),
                        limits=self.cfg.get("limits"),
                        legacy=workflows.configuration(self.root),
                    )
                )
                + "\n"
                + str(self.root / "api.json")
            )
        elif cmd == "classify":
            from .enrichment import classify

            labels = pop(args, "--topics")
            strategy = pop(args, "--strategy", "local")
            if len(args) != 1 or not labels:
                raise ValueError("用法 /classify 1 --topics CV,NLP")
            self.emit(dump(classify(self, self.item(args[0]), labels, strategy)))
        elif cmd == "enrich":
            from .enrichment import annotated

            if not args:
                raise ValueError("请指定论文编号")
            items = [self.item(i) for i in args]
            if not self.cfg.get("deepseek"):
                self.emit(f"选中 {len(items)} 篇，每篇最多一次请求，逐篇审批，费用未知")
            for item in items:
                self.emit(
                    dump(
                        annotated(
                            self,
                            item,
                            "提取方法、数据集、创新点及图表描述。逐项提供引用。",
                        )
                    )
                )
        elif cmd == "skills":
            self.emit(str(workflows.TEMPLATES) + "\n" + "  ".join(workflows.TASKS))
        elif cmd in workflows.TASKS:
            images = "--images" in args
            refs = [
                a
                for a in args
                if re.fullmatch(r"@\d+", a)
                or (cmd in ("compare", "review") and a.isdigit())
            ]
            q = " ".join(a for a in args if a not in refs and a != "--images")
            if cmd == "compare" and len(set(a.lstrip("@") for a in refs)) < 2:
                raise ValueError("比较需要至少两篇不同的论文")
            if cmd in ("compare", "review") and not refs:
                raise ValueError("请指定论文编号")
            if not refs and not q:
                raise ValueError("请给出问题或 @编号")
            if self.cfg and self.mode == "agent":
                picked = [self.item(i) for i in refs]
                selected = [identity(item) for item in picked]
                endpoint = self.cfg["env"]["base_url_env"]
                prefs = (
                    "、USER.md 与 MEMORY.md"
                    if self.cfg["cloud"].get("allow_preferences") is True
                    else ""
                )
                if not self.cfg.get("deepseek") and not self.confirm(
                    f"发送本轮问题、近期上下文、短证据{prefs}至 {endpoint}？"
                ):
                    self.emit("已取消，未发送")
                    return
                self.answer = planner.execute(
                    self, cmd, q, selected, self.cfg, items=picked
                )
                self.emit(dump(self.answer))
                return
            items = (
                [self.item(i) for i in refs]
                if refs
                else lib.search_papers(q, limit=6)["results"]
            )
            if self.local or self.mode == "search":
                self.answer = dict(
                    evidence=workflows.select(lib, items, cmd),
                    requests=0,
                    status="本地证据",
                )
                self.emit(dump(self.answer))
                return
            self.answer = workflows.execute(
                lib,
                cmd,
                q,
                items,
                lambda plan: self.confirm(dump(plan) + "\n发送证据？"),
                images,
            )
            self.emit(dump(self.answer))
        elif cmd == "exit":
            return False
        else:
            raise ValueError("未知命令，请输入 /help")


def interactive(root, local=False):
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.key_binding import KeyBindings
    from rich.console import Console
    from rich.text import Text

    console = Console(no_color="NO_COLOR" in os.environ)
    commands = {s.split()[0]: s for s in HELP.splitlines()}
    kb = KeyBindings()

    @kb.add("tab")
    def tab(event):
        buf = event.current_buffer
        if buf.complete_state:
            buf.complete_next()
        else:
            buf.start_completion(select_first=True)

    @kb.add("escape")
    def escape(event):
        event.current_buffer.cancel_completion()

    @kb.add("/")
    def slash(event):
        buf = event.current_buffer
        buf.insert_text("/")
        if buf.text == "/":
            buf.start_completion(select_first=False)

    prompt = (
        PromptSession(
            completer=WordCompleter(list(commands), sentence=True, meta_dict=commands),
            key_bindings=kb,
            complete_while_typing=True,
        )
        if sys.stdin.isatty()
        else None
    )
    session = Session(
        root,
        lambda s: console.print(
            Text(s, style="cyan" if s.startswith(("#", "papyra")) else "")
        ),
        local=local,
    )
    session.stats()
    try:
        while True:
            try:
                line = (
                    prompt.prompt(f"{session.mode} › ")
                    if prompt is not None
                    else input()
                )
                if line.strip().split(" ")[0] in (
                    "/index",
                    "/update",
                    "/figures",
                    "/organize",
                ):
                    session.emit("正在处理，Ctrl+C 可中止…")
                if session.handle(line) is False:
                    break
            except EOFError:
                break
            except KeyboardInterrupt:
                session.emit("已取消")
            except (
                OSError,
                ValueError,
                RuntimeError,
                IndexError,
                KeyError,
                SystemExit,
            ) as exc:
                session.emit(f"操作失败 · {exc}  输入 /help 查看示例")
    finally:
        session.close()
