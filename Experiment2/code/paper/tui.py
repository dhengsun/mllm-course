"""Full-screen papyra client. The engine and its SQLite handles share one worker."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from textual.events import Click
import json
import os
from pathlib import Path
import re
import shlex
import threading
import time

from rich.text import Text
from rich.markdown import Markdown
from rich.cells import cell_len, set_cell_size
from .tui_controls import (
    Commands,
    GLOBAL_SETTINGS,
    ALIASES,
    SKILLS,
    command_groups,
    inline_commands,
    badge,
    effort_text,
)
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, HorizontalScroll, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import Static, Input, Button, OptionList, LoadingIndicator

from .locale_ui import LABELS
from . import profile, provider, presentation
from textual.widgets import Collapsible
from .shell import Session
from .control import Stopped, stop_requested
from .locale_ui import FIELDS, ERRORS

LOGO = """▗▄▄▄   ▄▄▄  ▗▄▄▄  ▄   ▄ ▗▄▄▄   ▄▄▄
▐▌ ▐▌ ▐▌ ▐▌ ▐▌ ▐▌ ▐▌ ▐▌ ▐▌ ▝▘ ▐▌ ▐▌
▐▛▀▀  ▝▀▀▜▌ ▐▛▀▀   ▝▜▌  ▐▌    ▝▀▀▜▌
▐▌          ▐▌     ▄▟▘
▝▘          ▝▘     ▀▀"""


class AnswerToggle(Static):
    def __init__(self, body, full, excerpt):
        super().__init__("", classes="link", markup=False)
        self.body, self.full, self.excerpt = body, full, excerpt
        self.expanded = False

    def on_mount(self):
        self.update(self.app.t("expand"))

    def on_click(self):
        self.expanded = not self.expanded
        self.body.update(
            Markdown(
                self.full if self.expanded else self.excerpt,
                code_theme="monokai" if self.app.theme == "ink" else "friendly",
            )
        )
        self.update(self.app.t("collapse" if self.expanded else "expand"))


class Link(Static):
    def __init__(self, label, cmd, classes="link", snapshot=None, answer=None):
        super().__init__(label, classes=classes, markup=False)
        self.cmd = cmd
        self.snapshot = snapshot
        self.reply = answer

    async def on_click(self):
        if self.reply is not None:
            if not self.app.busy:
                try:
                    await self.app.background(
                        self.app.engine.answer_action, self.cmd[1:], self.reply
                    )
                except (OSError, ValueError) as exc:
                    self.app.notify(self.app.translate(str(exc)), severity="error")
            return
        if self.has_class("session-tab"):
            self.app.call_after_refresh(self.app.submit, self.cmd)
            return
        if self.snapshot is None or self.snapshot is self.app.engine.current:
            await self.app.submit(self.cmd)
        else:
            self.app.notify(self.app.t("invalid"))


class Approval(ModalScreen):
    BINDINGS = [("escape", "reject", ""), ("ctrl+c", "reject", "")]

    def __init__(self, message):
        super().__init__()
        self.message = message

    def compose(self):
        with Vertical(id="dialog"):
            yield Static(self.app.t("approval"), classes="title")
            with VerticalScroll(id="details"):
                yield Static(self.message, markup=False)
            with Horizontal(id="choices"):
                yield Button(self.app.t("decline"), id="reject")
                yield Button(self.app.t("approve"), id="accept", variant="primary")

    def action_reject(self):
        self.dismiss(False)

    @on(Button.Pressed)
    def response(self, event):
        self.dismiss(event.button.id == "accept")


class Credential(ModalScreen):
    BINDINGS = [("escape", "cancel", ""), ("ctrl+c", "cancel", "")]

    def compose(self):
        with Vertical(id="dialog"):
            with Horizontal(id="picker_bar"):
                yield Static("DeepSeek · API Key", classes="title")
                yield Static("Esc", id="picker_exit")
            yield Input(password=True, id="credential", placeholder="sk-…")
            with Horizontal(id="credential_actions"):
                yield Button(
                    self.app.t("submit_key"),
                    id="submit_key",
                    variant="primary",
                    disabled=True,
                )

    @on(Input.Changed)
    def shield(self, event):
        event.stop()
        self.query_one("#submit_key", Button).disabled = not event.value.strip()

    def action_cancel(self):
        self.dismiss(None)

    @on(Input.Submitted)
    @on(Button.Pressed, "#submit_key")
    def accept(self, event):
        event.stop()
        field = self.query_one("#credential", Input)
        value = field.value.strip()
        if not value:
            return
        field.value = ""
        self.dismiss(value)


class Papyra(App):
    TITLE = "papyra"
    CSS_PATH = "tui.tcss"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding(k, a, show=False, priority=True)
        for k, a in [
            ("ctrl+o", "import_files"),
            ("ctrl+p", "palette"),
            ("ctrl+b", "side"),
            ("ctrl+n", "new"),
            ("ctrl+c", "cancel"),
            ("ctrl+q", "leave"),
            ("escape", "escape"),
            ("tab", "complete"),
            ("up", "up"),
            ("down", "down"),
            ("pageup", "page_up"),
            ("pagedown", "page_down"),
        ]
    ]

    def __init__(self, root, lang=None, local=False):
        super().__init__()
        self.root = Path(root)
        self.local = local
        self.managed = self.root.name in (".paper", ".papyra-agent")
        self.workbench = None
        self.session_list = []
        self.settings_path = (profile.home() if self.managed else self.root) / "ui.json"
        cfg = (
            json.loads(self.settings_path.read_text())
            if self.settings_path.exists()
            else {}
        )
        self.lang = lang or cfg.get("language", "en")
        self.style_name = cfg.get("theme", "auto")
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.stop = threading.Event()
        self.busy = False
        self.in_work = False
        self.sidebar = False
        self.tab_ids = []
        self.drafts = {}
        self.choices = []
        self.sent = []
        self.pos = 0
        self.logs = []
        self.waiting = None
        self.engine = None
        self.page_rows = []

    def check_action(self, action, parameters):
        if (
            isinstance(self.screen, (Approval, Credential, Commands))
            and action != "leave"
        ):
            return False
        return super().check_action(action, parameters)

    def t(self, key):
        return LABELS[key][int(self.lang == "en")]

    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Link("⌂", "/new", "home-link")
            yield HorizontalScroll(id="tabs")
            yield Link("＋", "/new", "new-link")
        with Horizontal(id="body"):
            with Vertical(id="main"):
                with Vertical(id="home"):
                    yield Static(LOGO, id="logo")
                    yield Static("papyra", id="brand")
                yield VerticalScroll(id="feed")
                with Vertical(id="entry"):
                    yield OptionList(id="menu", markup=False)
                    with Vertical(id="compose"):
                        yield Input(id="prompt", select_on_focus=False)
                        yield Static(id="mode", markup=False)
                    yield LoadingIndicator(id="loader")
                    yield Static(id="hint", markup=False)
                yield Link("", "/web", "web-link")
                with Vertical(id="recent"):
                    yield Static(id="recent_title", markup=False)
                    for i in range(4):
                        yield Static(id=f"recent{i}", classes="pick", markup=False)
            with VerticalScroll(id="side"):
                yield Static(id="side_title", markup=False)
                yield Static(id="side_info", markup=False)
                yield Static(id="side_refs", markup=False)

    @property
    def route(self):
        return self.engine.mode

    def setup(self):
        stop_requested.set(self.stop)
        self.engine = Session(self.root, self.output, self.ask, self.local)
        self.engine.display_results = self.results
        self.initial_scan = False
        if (
            self.root.name == ".papyra-agent"
            and not (self.root / "roots.json").exists()
        ):
            from .documents import scan

            self.initial_scan = any(
                next(scan(self.root.parent, k), None) for k in ("text", "vision")
            )
        self.counts()

    def counts(self):
        rows = list(self.engine.lib.items())
        self.npapers = sum("document_id" in x for x in rows)
        self.nimages = len(rows) - self.npapers
        self.session_list = self.engine.sessions()

    async def background(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.pool, fn, *args)

    async def on_mount(self):
        self.prompt = self.query_one("#prompt", Input)
        self.menu = self.query_one("#menu", OptionList)
        self.feed = self.query_one("#feed", VerticalScroll)
        self.menu.display = False
        self.menu.can_focus = False
        self.query_one("#loader").display = False
        for name, dark, primary, bg, surface in [
            ("ink", True, "#b99afa", "#100f14", "#222129"),
            ("paper", False, "#6938bd", "#f9f8fc", "#efebf7"),
        ]:
            self.register_theme(
                Theme(
                    name=name,
                    dark=dark,
                    primary=primary,
                    background=bg,
                    surface=surface,
                    panel=surface,
                )
            )
        self.apply_theme()
        await self.background(self.setup)
        self.paint()
        self.prompt.focus()
        if self.initial_scan:
            self.call_after_refresh(self.action_import_files)

    def apply_theme(self):
        default = (
            "light"
            if os.getenv("COLORFGBG", "").split(";")[-1] in ("7", "15")
            else "dark"
        )
        self.theme = (
            "paper"
            if (default if self.style_name == "auto" else self.style_name) == "light"
            else "ink"
        )

    def persist(self):
        if self.managed:
            profile.save("ui.json", dict(language=self.lang, theme=self.style_name))
            return
        tmp = self.settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(language=self.lang, theme=self.style_name)))
        tmp.replace(self.settings_path)

    def on_resize(self):
        if (
            self.engine
            and hasattr(self, "route")
            and not isinstance(self.screen, ModalScreen)
        ):
            self.paint()

    def paint(self):
        w, h = self.size
        small = h < 23 or w < 46
        self.screen.set_class(small, "short")
        self.screen.set_class(self.in_work, "work")
        for k, v in {
            "home": not self.in_work and not self.menu.display,
            "recent": not self.in_work and not self.menu.display and h >= 15,
            "brand": small,
            "logo": not small,
            "top": self.in_work,
            "feed": self.in_work,
            "side": self.in_work and self.sidebar and w >= 100,
        }.items():
            self.query_one("#" + k).display = v
        web = self.query_one(".web-link")
        web.display = self.managed and not self.in_work and h >= 13
        web.update(Text.assemble((self.t("web"), "bold"), ("   /web", "dim")))
        self.prompt.placeholder = self.t(
            "chat_prompt"
            if self.route == "agent"
            else "follow"
            if self.in_work
            else "prompt"
        )
        cfg = self.engine.cfg if self.route == "agent" else {}
        model = cfg.get("env", {}).get("model_env", "")
        label = "agent" if cfg else ("local_only" if self.local else "local_ready")
        self.query_one("#mode", Static).update(
            badge(self, label, model, cfg.get("effort"))
        )
        path = self.root.parent if self.managed else self.root
        name = str(path)
        if path.is_relative_to(Path.home()):
            name = "~/" + str(path.relative_to(Path.home()))
        keys = [
            ("Ctrl+P", self.t("palette")),
            ("Ctrl+Q", self.t("exit")),
        ]
        width = (w - 4 if self.in_work else min(int(w * 0.94), 76)) - (
            30 if self.in_work and self.sidebar and w >= 100 else 0
        )
        hint = Text()
        for key, label in keys:
            if hint:
                hint.append("  ")
            hint.append(key, style="bold")
            if width >= 55:
                hint.append(" " + label, style="dim")
        room = width - cell_len(hint.plain) - 2
        if room > 2:
            if cell_len(name) > room:
                name = "…" + set_cell_size(name[::-1], room - 1)[::-1]
            hint = (
                Text(
                    name + " " * (width - cell_len(name) - cell_len(hint.plain)),
                    style="dim",
                )
                + hint
            )
        self.query_one("#hint", Static).update(hint)
        self.query_one("#side_title", Static).update(self.t("workspace"))
        self.query_one("#side_info", Static).update(path.name)
        self.query_one("#side_refs", Static).update(
            self.t("refs")
            + "\n\n"
            + "\n\n".join(
                f"@{x['rank']}  {self.name_of(x)[:39]}" for x in self.page_rows
            )
        )
        self.recent = [
            (title, "/session " + sid) for sid, title in self.session_list[:4]
        ]
        self.query_one("#recent").display = (
            bool(self.recent) and not self.in_work and not self.menu.display and h >= 15
        )
        self.query_one("#recent_title", Static).update(self.t("recent"))
        for i in range(4):
            widget = self.query_one(f"#recent{i}", Static)
            widget.display = i < min(len(self.recent), max(1, h - 16))
            if widget.display:
                widget.update("  " + self.recent[i][0])

    async def sync_tabs(self):
        if not self.in_work:
            return
        bar = self.query_one("#tabs")
        titles = dict(self.session_list)
        self.tab_ids = [key for key in self.tab_ids if key in titles]
        sid = self.engine.session
        if sid not in self.tab_ids:
            self.tab_ids.append(sid)
        # Keep stable tab positions, including previously opened sessions.
        for key, _ in self.session_list[:4]:
            if key not in self.tab_ids:
                self.tab_ids.append(key)
        await bar.remove_children()
        for key in self.tab_ids:
            title = titles.get(key, self.t("new")).replace("\n", " ")
            tab = Link(
                " " + title[:16] + ("…" if len(title) > 16 else "") + " ",
                "/session " + key,
                "session-tab",
            )
            tab.set_class(key == sid, "current")
            await bar.mount(tab)
            if key == sid:
                active = tab
        self.call_after_refresh(active.scroll_visible, animate=False)

    @on(Click, ".pick")
    async def pick(self, event):
        await self.submit(self.recent[int(event.widget.id[-1])][1])

    def name_of(self, x):
        name = x.get("title") or Path(x["path"]).name
        if x.get("figure_id"):
            kind = (
                ("表" if x.get("source") == "table" else "图")
                if self.lang == "zh"
                else x["source"].title()
            )
            return f"{kind} {x['number']} · {name}"
        return name

    def output(self, text):
        if text.startswith("工具 · "):
            self.call_from_thread(
                lambda: self.query_one("#mode", Static).update(
                    Text(self.translate(text), style="dim")
                )
            )
            return
        if text == "未启用端点，使用本地检索" and not self.in_work:
            self.call_from_thread(self.notify, self.t("offline"))
        else:
            self.call_from_thread(self.add, "text", str(text))

    def results(self, snap, rows, start):
        self.call_from_thread(
            self.add, "results", (snap, rows[start : start + 5], start, len(rows))
        )

    def ask(self, message):
        if message == LABELS["prepare"][0]:
            message = self.t("prepare")
        if message == LABELS["scan"][0]:
            message = self.t("scan")
        if self.stop.is_set():
            return False
        done = threading.Event()
        self.waiting = done
        answer = []

        def show():
            def respond(value):
                answer.append(value)
                done.set()
                self.prompt.focus()

            self.push_screen(Approval(self.translate(message, True)), respond)

        self.call_from_thread(show)
        done.wait()
        self.waiting = None
        return bool(answer and answer[0] and not self.stop.is_set())

    def format_fields(self, value, depth=0):
        en = self.lang == "en"
        if isinstance(value, dict):
            parts = []
            for key, item in value.items():
                label = (
                    key.replace("_", " ").capitalize() if en else FIELDS.get(key, key)
                )
                if item == [] or item == {}:
                    continue
                parts.append(
                    "  " * depth + label + "  " + self.format_fields(item, depth + 1)
                )
            return ("\n" if depth else "") + "\n".join(parts)
        if isinstance(value, list):
            return "\n".join(self.format_fields(x, depth) for x in value)
        if value is None:
            return "—"
        if isinstance(value, bool):
            return ("Yes" if value else "No") if en else ("是" if value else "否")
        if isinstance(value, float):
            return f"{value:.4g}"
        return self.translate(str(value)) if en else FIELDS.get(str(value), str(value))

    def translate(self, s, approval=False):
        if approval and s.startswith("{"):
            data, end = json.JSONDecoder().raw_decode(s)
            return (
                self.format_fields(data) + "\n" + self.translate(s[end:].strip(), True)
            )
        if self.lang == "zh":
            return s
        if s.startswith("选中 ") and "费用未知" in s:
            return f"{s.split()[1]} papers. One request per paper at most. Each requires approval. Cost unknown."
        pairs = {
            "缺少可核验引用，请查看本地证据或工具记录": "No verifiable citations. Check local evidence or tool records.",
            "证据不足，请调整范围": "Insufficient evidence. Adjust the scope.",
            "云端未启用或缺少 HTTPS": "Cloud access disabled or HTTPS unavailable.",
            "缺少密钥": "API key missing.",
            "已取消": "Cancelled",
            "比较需要至少两篇不同的论文": "Select at least two different papers to compare.",
            "一次最多选择六条结果": "Select up to six results.",
            "当前回答没有可核验引用": "No verified citations for this answer.",
            "引用已失效，请重新检索": "Source changed. Search again.",
            "未能核验所有引用，请查看本地证据": "Could not verify all citations. Check the local evidence.",
            "请先建立图表区域索引": "Build the figure index in /web first.",
            "请输入截图文件路径": "Enter the path to a screenshot.",
            "未配置视觉模型": "No vision model configured.",
            "未配置文本模型": "No text model configured.",
            "未启用端点，使用本地检索": "No endpoint enabled. Using local search.",
            "按以上清单执行？": "Execute the plan above?",
            "撤销这批移动？": "Undo this batch?",
            "保存人工主分类与标签？": "Save category and tags?",
            "已取消，未发送": "Cancelled. Nothing was sent.",
            "已拒绝": "Rejected",
            "本地证据": "Local evidence",
            "工具 · ": "Tool · ",
            "请先搜索": "Search first",
            "未授权外发": "Sharing disabled",
            "未配置端点，保留本地证据": "No endpoint configured. Showing local evidence.",
            "保留最近两轮和当前快照，历史仍可恢复": "Keeping two turns and the current snapshot. History is preserved.",
            "费用未知": "Cost unknown",
            "文献库": "Library",
            "页面预览": "Page preview",
            "未知": "Unknown",
            "确认整理？": "Organize these files?",
            "发送证据？": "Send evidence?",
            "最多一次请求，费用未知，发送？": "Send one request at unknown cost?",
        }
        if approval:
            if s.startswith("发送本轮"):
                return (
                    "Send this question, recent context, short evidence and any enabled preferences to "
                    + s.split("至 ")[-1].rstrip("？")
                    + "?"
                )
            if s.startswith("发送 "):
                return "Send this image or page preview? " + s.split()[1]
            if s.startswith("索引 "):
                return "Index " + s[3:].rstrip("？") + "?"
        for a, b in pairs.items():
            s = s.replace(a, b)
        return s

    async def add(self, kind, data):
        if self.stop.is_set():
            return
        self.logs.append((kind, data))
        await self.render_entry(kind, data)

    async def render_entry(self, kind, data):
        widgets = []

        def line(value, cls=""):
            widgets.append(Static(value, markup=False, classes=cls))

        if kind == "question":
            line(data, "question")
        elif kind == "chat_question":
            line(data, "question chat")
        elif kind == "results":
            snap, self.page_rows, start, n = data
            line(
                self.t("result").format(
                    n,
                    start + 1 if n else 0,
                    min(start + 5, n),
                    snap.get("elapsed_ms", 0),
                ),
                "meta",
            )
            if not n:
                line(self.t("empty"))
            for row in self.page_rows:
                rank = row["rank"]
                line(
                    f"{rank:02}  {self.name_of(row)}  {row.get('year') or ''}", "title"
                )
                line(row["path"], "result-path")
                for hit in row.get("matches", [])[:1]:
                    page = (
                        self.t("page_no").format(hit["page"])
                        if hit.get("page")
                        else self.t("abstract")
                    )
                    line(page + "  ·  " + hit["text"][:260], "excerpt")
                keys = ["open", "similar"]
                if self.route == "agent" and "image_id" not in row:
                    keys.append("review")
                widgets.append(
                    Horizontal(
                        *(Link(self.t(k), f"/{k} {rank}", snapshot=snap) for k in keys),
                        classes="actions",
                    )
                )
            if n:
                widgets.append(
                    Horizontal(
                        *(
                            Link(self.t(k), "/" + k, snapshot=snap)
                            for k in (["prev"] if start else [])
                            + ["preview"]
                            + (["next"] if start + 5 < n else [])
                        ),
                        classes="actions",
                    )
                )
        elif kind == "error":
            line(
                self.t("error")
                + "  ·  "
                + (
                    self.t("invalid")
                    if self.lang == "en"
                    and re.search("[一-龥]", data)
                    and data not in ERRORS
                    else ERRORS.get(data, data)
                    if self.lang == "en"
                    else data
                    if re.search("[一-龥]", data)
                    else self.t("invalid")
                ),
                "title",
            )
        elif kind == "label":
            line(self.t(data), "meta")
        elif kind == "help":
            for zh, en, keys in command_groups(self, True):
                line(zh if self.lang == "zh" else en, "meta")
                for k in keys:
                    line(f"/{k:<14} {self.t(k)}")
        elif kind == "stats":
            line(
                f"{self.npapers} {self.t('papers')}    {self.nimages} {self.t('images')}\n{self.root}"
            )
        elif kind == "text":
            if data.startswith(("{", "[")) and data.endswith(("}", "]")):
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    obj = data
                if isinstance(obj, dict) and "chunks" in obj:
                    for chunk in obj["chunks"]:
                        line(presentation.brief(chunk.get("text", ""), 280))
                elif isinstance(obj, dict) and ("answer" in obj or "evidence" in obj):
                    if obj.get("answer"):
                        full = presentation.answer_text(obj["answer"])
                        excerpt = presentation.preview(full)
                        body = Static(
                            Markdown(
                                excerpt,
                                code_theme="monokai"
                                if self.theme == "ink"
                                else "friendly",
                            ),
                            classes="reply",
                        )
                        widgets.append(body)
                        if excerpt != full:
                            widgets.append(AnswerToggle(body, full, excerpt))
                    if obj.get("status"):
                        message = {
                            "UnexpectedModelBehavior": "unexpected_reply",
                            "IncompleteToolCall": "unexpected_reply",
                            "UsageLimitExceeded": "usage_limit",
                            "AuthenticationError": "auth_failed",
                        }.get(obj["status"])
                        line(
                            self.t(message)
                            if message
                            else self.translate(obj["status"]),
                            "meta",
                        )
                    cites = obj.get("citations") or []
                    details = []
                    for i, e in enumerate(cites or obj.get("evidence", []), 1):
                        if not isinstance(e, dict):
                            continue
                        page = (
                            self.t("page_no").format(e["page"])
                            if e.get("page")
                            else self.t("abstract")
                        )
                        title = presentation.brief(e.get("title"), 95)
                        details.append(
                            Static(
                                f"[{i}] {title}  ·  {page}",
                                markup=False,
                                classes="title",
                            )
                        )
                        details.append(
                            Static(
                                e.get("quote") or e.get("text", ""),
                                markup=False,
                                classes="excerpt",
                            )
                        )
                    if details:
                        widgets.append(
                            Collapsible(
                                *details,
                                title=self.t("references") + f" ({len(details) // 2})",
                                collapsed=True,
                            )
                        )
                    if obj.get("answer"):
                        action_keys = (["sources"] if cites else []) + ["save"]
                        widgets.append(
                            Horizontal(
                                *(
                                    Link(self.t(k), "/" + k, answer=obj)
                                    for k in action_keys
                                ),
                                classes="actions",
                            )
                        )
                    if obj.get("model"):
                        info = badge(
                            self, "agent", obj["model"], elapsed=obj.get("elapsed")
                        )
                        n_tools = len(obj.get("events") or [])
                        n_cites = len(cites)
                        if n_tools:
                            info.append(
                                f"  ·  {n_tools} 次工具"
                                if self.lang == "zh"
                                else f"  ·  {n_tools} tools",
                                style="dim",
                            )
                        if n_cites:
                            info.append(
                                f"  ·  {n_cites} 条引用"
                                if self.lang == "zh"
                                else f"  ·  {n_cites} citations",
                                style="dim",
                            )
                        line(info, "turn-info")
                elif isinstance(obj, list) and obj and "section_id" in obj[0]:
                    for x in obj:
                        line(
                            str(x["section_id"])
                            + "  "
                            + x["title"]
                            + "   "
                            + self.t("page_no").format(x["page"])
                        )
                else:
                    lines = (
                        presentation.summary(obj, self.lang == "en")
                        if isinstance(obj, dict)
                        else None
                    )
                    line("\n".join(lines) if lines else self.format_fields(obj))
            else:
                translated = self.translate(data)
                cls = "meta" if translated.startswith(("工具 · ", "Tool · ")) else ""
                line(translated, cls)
        if widgets:
            await self.feed.mount(*widgets)
        if widgets and kind in ("results", "help", "text"):
            self.call_after_refresh(
                self.feed.scroll_to_widget, widgets[0], top=True, animate=False
            )
        else:
            self.feed.scroll_end(animate=False)

    def close_menu(self):
        self.menu.display = False
        self.choices = []
        self.paint()

    def options(self, rows):
        self.choices = rows
        self.menu.clear_options()
        self.menu.add_options(
            [x[0] if isinstance(x[0], Text) else Text(x[0]) for x in rows]
        )
        self.menu.display = bool(rows)
        if rows:
            self.menu.highlighted = 0
        self.paint()

    @on(Input.Changed)
    def changed(self, event):
        if not hasattr(self, "route") or self.busy:
            return
        s = event.value
        if s.startswith("/") and not any(c.isspace() for c in s):
            self.options(list(inline_commands(s[1:], self)))
        elif s.endswith("@") and self.engine.current:
            self.options(
                [
                    (f"@{x['rank']}  {self.name_of(x)}", s + str(x["rank"]) + " ")
                    for x in self.engine.current["results"]
                ]
            )
        elif self.menu.display:
            self.close_menu()

    def action_palette(self, initial=""):
        if self.busy:
            return
        self.close_menu()
        self.push_screen(Commands(initial=initial), self.selected)

    async def selected(self, value):
        self.choices = []
        self.prompt.focus()
        if value:
            if value.endswith(" "):
                self.push_screen(Commands(initial=value), self.selected)
            else:
                await self.submit(value)

    def action_side(self):
        self.sidebar = not self.sidebar
        self.paint()

    def action_escape(self):
        if self.menu.display:
            self.close_menu()
        else:
            self.prompt.focus()

    def action_leave(self):
        if self.busy:
            self.notify(self.t("running"))
        else:
            self.exit()

    def action_cancel(self):
        if self.busy:
            self.stop.set()
            self.notify(self.t("retry"))
        else:
            self.prompt.value = ""
            self.close_menu()

    def action_page_up(self):
        self.feed.scroll_page_up()

    def action_page_down(self):
        self.feed.scroll_page_down()

    def action_up(self):
        self.move(-1)

    def action_down(self):
        self.move(1)

    def move(self, delta):
        if self.menu.display:
            self.menu.highlighted = ((self.menu.highlighted or 0) + delta) % len(
                self.choices
            )
            self.menu.scroll_to_highlight()
        elif self.sent:
            self.pos = max(0, min(len(self.sent), self.pos + delta))
            self.fill(self.sent[self.pos] if self.pos < len(self.sent) else "")

    def fill(self, s):
        self.prompt.value = s
        self.prompt.cursor_position = len(s)
        self.prompt.focus()

    def action_complete(self):
        if self.busy:
            return
        if self.menu.display:
            choice = self.choices[self.menu.highlighted or 0][1]
            self.close_menu()
            self.fill(choice.rstrip() + " ")

    def unavailable(self):
        self.notify(
            self.t("offline" if self.local else "connect_hint"), severity="warning"
        )
        if not self.local:
            self.menu_rows([("DeepSeek · API Key", "/connect DeepSeek")], "connect")

    @on(OptionList.OptionSelected)
    async def choose(self, event):
        if self.choices:
            await self.select_choice(event.option_index)

    async def select_choice(self, i):
        value = self.choices[i][1]
        self.close_menu()
        if value.endswith(" "):
            self.fill(value)
        else:
            with self.prompt.prevent(Input.Changed):
                self.fill("")
            await self.submit(value)

    @on(Input.Submitted)
    async def entered(self, event):
        if self.busy:
            return
        s = event.value.strip()
        if self.menu.display and (
            event.value.endswith("@") or event.value.startswith("/")
        ):
            await self.select_choice(self.menu.highlighted or 0)
            return
        if not s:
            return
        with self.prompt.prevent(Input.Changed):
            self.fill("")
        self.close_menu()
        await self.submit(s)

    async def action_new(self):
        if self.busy:
            return
        self.drafts[self.engine.session] = self.prompt.value
        self.engine.mode = "agent" if self.engine.cfg and not self.local else "search"
        self.logs = []
        self.page_rows = []
        self.in_work = False
        self.sent = []
        self.pos = 0
        self.engine.session = str(time.time_ns())
        self.engine.current = self.engine.answer = None
        self.engine.visible = []
        self.engine.offset = 0
        self.engine.turns = []
        self.engine.compacted = False
        await self.feed.remove_children()
        self.fill("")
        self.close_menu()

    def menu_rows(self, rows, title=None, active=0):
        self.choices = rows
        self.push_screen(
            Commands(rows, title or rows[0][1].split()[0][1:], active), self.selected
        )

    async def credential(self, value):
        self.prompt.focus()
        if not value:
            return
        try:
            persisted = await self.background(provider.connect, value)
            if not persisted:
                self.notify(self.t("session_key"))
            self.engine.cfg = await self.background(provider.settings)
        except (ValueError, RuntimeError, OSError) as exc:
            self.notify(str(exc), severity="error")
            return
        self.engine.mode = "agent"
        self.paint()

    async def action_import_files(self):
        if not self.busy:
            await self.submit("/import")

    async def extra(self, cmd, arg):
        if cmd == "/import":
            self.stop.clear()
            self.busy = True
            self.query_one("#loader").display = True
            self.run_worker(self.process("/import"))
        elif cmd == "/settings":
            cfg = self.engine.cfg
            current = {
                "connect": "DeepSeek" if cfg.get("deepseek") else "—",
                "model": cfg.get("deepseek", "—"),
                "thinking": cfg.get("effort", "—"),
                "language": "English" if self.lang == "en" else "简体中文",
                "theme": self.t(
                    "theme_auto" if self.style_name == "auto" else self.style_name
                ),
            }
            rows = []
            for k in GLOBAL_SETTINGS:
                title = Text(self.t(k), style="bold")
                title.append("   " + current[k], style="dim")
                rows.append((title, "/" + k))
            self.menu_rows(rows, "settings")
        elif cmd == "/workspace":
            if arg:
                self.exit(Path(arg).expanduser().resolve())
            else:
                self.menu_rows(
                    [(self.t("choose_path"), "/workspace ")]
                    + [
                        (str(p), "/workspace " + str(p))
                        for p in profile.recent()
                        if p != self.root.parent
                    ]
                )
        elif cmd == "/sessions":
            rows = await self.background(self.engine.sessions)
            if rows:
                self.menu_rows(
                    [
                        (title + "  ·  " + sid[-6:], "/session " + sid)
                        for sid, title in rows
                    ],
                    "sessions",
                )
            else:
                self.notify(self.t("no_sessions"))
        elif cmd == "/session":
            if self.in_work and arg == self.engine.session:
                self.prompt.focus()
                return True
            if arg not in dict(await self.background(self.engine.sessions)):
                self.notify(self.t("invalid"))
                return True
            self.drafts[self.engine.session] = self.prompt.value
            self.stop.clear()
            self.close_menu()
            events = await self.background(self.engine.restore, arg)
            self.fill(self.drafts.get(arg, ""))
            events = presentation.timeline(events)
            self.sent = [
                obj.get("question") or obj.get("query", "") for _, obj in events
            ]
            self.pos = len(self.sent)
            self.engine.mode = (
                "agent" if self.engine.cfg and not self.local else "search"
            )
            self.logs, self.page_rows = [], []
            self.in_work = True
            await self.feed.remove_children()
            for kind, obj in events:
                if kind == "turn":
                    await self.add("chat_question", obj["question"])
                    await self.add(
                        "text",
                        json.dumps(obj, ensure_ascii=False),
                    )
                else:
                    rows = obj["results"]
                    await self.add("question", obj["query"])
                    await self.add("results", (obj, rows[:5], 0, len(rows)))
            self.paint()
            await self.sync_tabs()
            self.call_after_refresh(self.feed.scroll_end, animate=False)
        elif cmd in ("/connect", "/model", "/thinking"):
            if self.local:
                self.notify(self.t("offline"))
            elif cmd == "/connect" and arg == "DeepSeek":
                self.push_screen(Credential(), self.credential)
            elif cmd != "/connect" and not self.engine.cfg:
                self.unavailable()
            elif cmd == "/connect" or not self.engine.cfg.get("deepseek"):
                self.menu_rows([("DeepSeek", "/connect DeepSeek")])
            else:
                if cmd == "/model" and not arg:
                    self.menu_rows(
                        [("DeepSeek " + v, "/model " + v) for v in provider.MODELS]
                    )
                    return True
                model, effort = (
                    arg.partition(" ")[::2]
                    if cmd == "/model"
                    else (self.engine.cfg["deepseek"], arg)
                )
                if model not in provider.MODELS or (
                    effort and effort not in provider.EFFORTS
                ):
                    self.notify(self.t("invalid"))
                    return True
                if not effort:
                    rows = []
                    for v in provider.EFFORTS:
                        title = Text(
                            "DeepSeek " + model + "   ·   " + self.t("thinking") + "   "
                        )
                        title.append_text(effort_text(v, self.theme == "paper"))
                        rows.append(
                            (
                                title,
                                "/model " + model + " " + v
                                if cmd == "/model"
                                else "/thinking " + v,
                            )
                        )
                    self.menu_rows(
                        rows,
                        "thinking",
                        provider.EFFORTS.index(self.engine.cfg["effort"]),
                    )
                    return True
                provider.select(model=model, effort=effort)
                self.engine.cfg = await self.background(provider.settings)
                self.paint()
        elif cmd in ("/web", "/organize", "/index") and not arg and self.managed:
            import webbrowser
            from .workbench import Workbench

            if not self.workbench:
                self.workbench = Workbench(self.root)
                self.engine.servers.append(self.workbench)
            url = (
                self.workbench.url
                + "#"
                + {"/organize": "organize", "/index": "index"}.get(cmd, "library")
            )
            if not await self.background(webbrowser.open, url):
                self.notify(url)
        else:
            return False
        return True

    async def submit(self, s):
        if self.busy:
            return
        if s.endswith(" "):
            self.fill(s)
            return
        if s.startswith("/"):
            name = s[1:]
            if name == "library" and self.managed:
                s = "/web"
            elif name in ALIASES:
                s = "/" + ALIASES[name]
        if s == "/new":
            return await self.action_new()
        if s == "/exit":
            return self.exit()
        cmd, _, arg = s.partition(" ")
        reading = cmd.startswith("/") and cmd[1:] in ("ask", *SKILLS)
        if reading or cmd == "/skills":
            if self.route != "agent":
                if arg and not self.prompt.value:
                    self.fill(s)
                self.unavailable()
                return
            if cmd == "/skills":
                self.menu_rows([(self.t(k), "/" + k + " ") for k in SKILLS], "skills")
                return
        if cmd in ("/mode", "/scope"):
            self.notify(
                "直接输入问题，或用 /auto 搜索本库"
                if self.lang == "zh"
                else "Ask directly or use /auto to search the library."
            )
            return
        if await self.extra(cmd, arg):
            return
        options = {
            "/theme": ["auto", "dark", "light"],
            "/language": ["zh", "en"],
        }
        if cmd in options:
            if not arg:
                self.menu_rows(
                    [
                        (
                            {"zh": "简体中文", "en": "English"}.get(k)
                            or self.t(
                                "theme_auto" if cmd == "/theme" and k == "auto" else k
                            ),
                            cmd + " " + k,
                        )
                        for k in options[cmd]
                    ]
                )
                return
            if arg not in options[cmd]:
                self.notify(self.t("invalid"))
                return
            if cmd == "/language":
                self.lang = arg
            else:
                self.style_name = arg
                self.apply_theme()
            self.persist()
            await self.feed.remove_children()
            for kind, data in self.logs:
                await self.render_entry(kind, data)
            self.paint()
            return
        self.in_work = True
        self.sent.append(s)
        self.pos = len(self.sent)
        self.stop.clear()
        self.paint()
        await self.add(
            "chat_question"
            if self.route == "agent" and (not s.startswith("/") or reading)
            else "question",
            s,
        )
        self.paint()
        if s in ("/help", "/stats"):
            await self.sync_tabs()
            await self.add("help" if s == "/help" else "stats", None)
            return
        self.busy = True
        self.query_one("#loader").display = True
        self.paint()
        if self.route == "search" and not s.startswith("/"):
            s = self.search_command(s)
        self.run_worker(self.process(s))

    def search_command(self, text):
        # Run semantic routing on the library worker, never on the UI loop.
        return "/auto " + shlex.quote(text)

    async def process(self, s):
        before = len(self.logs)
        try:
            if s == "/import":
                result = await self.background(self.engine.import_workspace)
                if result is not None:
                    await self.background(self.counts)
                    failed = sum(row["failed"] for row in result.values())
                    self.notify(
                        self.t("import_result").format(
                            self.npapers, self.nimages, failed
                        ),
                        severity="warning" if failed else "information",
                    )
                return
            if self.route == "agent" and s.partition(" ")[0] in ("/compare", "/review"):
                from .tui_reading import reading_command

                s = await self.background(reading_command, self.engine, s, self.lang)
            await self.background(self.engine.handle, s)
            self.session_list = await self.background(self.engine.sessions)
            if (
                self.engine.cfg.get("deepseek")
                and (self.engine.answer or {}).get("status") == "AuthenticationError"
            ):
                self.engine.cfg = {}
                self.engine.answer = None
                self.engine.mode = "search"
                self.unavailable()
            await self.sync_tabs()
            if s.split()[0] in (
                "/index",
                "/update",
                "/add",
                "/organize",
                "/undo",
            ):
                await self.background(self.counts)
            if len(self.logs) == before:
                await self.add("label", "done")
        except Stopped:
            self.stop.set()
        except (
            OSError,
            ValueError,
            RuntimeError,
            IndexError,
            KeyError,
            SystemExit,
        ) as exc:
            message = str(exc) if not isinstance(exc, SystemExit) else self.t("invalid")
            if s == "/import":
                self.notify(self.translate(message), severity="error")
            else:
                await self.add("error", message)
        finally:
            self.busy = False
            if self.stop.is_set():
                self.stop.clear()
                await self.add("label", "stop")
            self.query_one("#loader").display = False
            self.paint()
            self.prompt.focus()

    async def on_unmount(self):
        self.stop.set()
        if self.waiting:
            self.waiting.set()
        if self.engine:
            await self.background(self.engine.close)
        self.pool.shutdown(wait=False)
