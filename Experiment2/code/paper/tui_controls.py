"""Shared presentation for model badges and the keyboard command picker."""

from textual.widgets.option_list import Option
from rich.text import Text
from textual import on
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static

from .locale_ui import LABELS
from .provider import MODELS

DEEPSEEK = {model: "DeepSeek " + name for name, model in MODELS.items()}
# Dark / light variants keep the same hue across themes.
EFFORT = {
    "off": ("#a9a5b6", "#615b73"),
    "low": ("#7dd3fc", "#0369a1"),
    "high": ("#c4a7ff", "#7138c3"),
    "max": ("#ffb86c", "#a34600"),
}
GLOBAL_SETTINGS = "connect model thinking language theme".split()
LOOKUPS = ("auto", "all", "search", "image", "figure", "screenshot", "grep", "find")
SKILLS = ("review", "compare", "research")
ARGUMENTS = {*LOOKUPS, *SKILLS, "similar", "filter", "export"}
ALIASES = {"clear": "new", "status": "stats", "config": "settings"}


def command_groups(app, expanded=False):
    """One inventory for help, slash completion and the command palette."""
    yield "会话", "Sessions", ["sessions", "new"]
    if app.managed:
        yield "文献库", "Library", ["web", "workspace", "import"]
    else:
        yield "文献库", "Library", ["library", "workspace"]
    yield "资料与阅读", "Library tools", ["auto", "skills"]
    settings = ["settings"]
    if expanded:
        settings.extend(GLOBAL_SETTINGS[-2:] if app.local else GLOBAL_SETTINGS)
    elif not app.local:
        settings.append("model" if app.engine.cfg else "connect")
    yield "全局设置", "Global settings", settings
    yield "系统", "System", ["help", "exit"]
    if not expanded:
        return
    yield "阅读与研究", "Reading and research", SKILLS
    yield "本地检索", "Local search", LOOKUPS[1:]
    if app.engine.current:
        yield "检索结果", "Results", ["similar", "filter", "preview", "export"]
    if app.engine.turns:
        yield "对话记录", "Conversation", ["sources", "compact", "cost", "save"]
    yield "文献库工具", "Library tools", ["stats"]


def inline_commands(prefix, app):
    term = prefix.casefold()
    keys = [k for _, _, group in command_groups(app, bool(term)) for k in group]
    keys.sort(key=lambda k: (k != term, not k.startswith(term)))
    for key in keys:
        if key.startswith(term) or term and term in app.t(key).casefold():
            label = Text("/" + key, style="bold")
            label.pad_right(16 - label.cell_len)
            label.append(app.t(key))
            yield label, command(key)


def command(k):
    return "/" + k + (" " if k in ARGUMENTS else "")


def effort_text(value, light):
    return Text(value, style="bold " + EFFORT[value][int(light)])


def badge(app, mode, model="", effort="", elapsed=None):
    light = app.theme == "paper"
    color = "#6938bd" if light else "#b99afa"
    text = Text(app.t(mode), style="bold " + color)
    muted = "#6f6980" if light else "#a7a4b3"
    if model:
        text.append("  ·  ", style=muted)
        text.append(
            DEEPSEEK.get(model, model),
            style="bold " + ("#211933" if light else "#efedf7"),
        )
    if effort:
        text.append("  ·  ", style=muted)
        text.append_text(effort_text(effort, light))
    if elapsed is not None:
        text.append(f"  ·  {elapsed:.1f}s", style=muted)
    return text


class Commands(ModalScreen):
    BINDINGS = [
        Binding(k, action, show=False, priority=True)
        for k, action in [
            ("escape", "dismiss_picker"),
            ("tab", "complete"),
            ("ctrl+c", "dismiss_picker"),
            ("ctrl+p", "dismiss_picker"),
            ("up", "step(-1)"),
            ("down", "step(1)"),
        ]
    ]

    def __init__(self, rows=None, title=None, active=0, initial=""):
        super().__init__()
        self.rows, self.title_key, self.active, self.initial = (
            rows,
            title,
            active,
            initial,
        )

    def compose(self):
        with Vertical(id="picker"):
            with Horizontal(id="picker_bar"):
                yield Static(self.app.t(self.title_key or "palette"), classes="title")
                yield Static("Esc", id="picker_exit")
            yield Input(
                value=self.initial,
                placeholder=self.app.t(
                    "command_search" if self.rows is None else "filter_choices"
                ),
                id="query",
                select_on_focus=False,
            )
            yield OptionList(id="options", markup=False)
            yield Static(self.app.t("no_commands"), id="no_commands")

    def on_mount(self):
        self.listing = self.query_one(OptionList)
        self.listing.can_focus = self.rows is not None and len(self.rows) <= 5
        field = self.query_one(Input)
        field.cursor_position = len(field.value)
        field.display = not self.listing.can_focus
        if self.listing.can_focus:
            self.listing.focus()
        else:
            field.focus()
        self.filter(field.value)

    def on_resize(self):
        if hasattr(self, "listing"):
            self.filter(self.query_one(Input).value)

    def filter(self, query):
        self.items, self.indices = [], []
        rows = []
        term = query.strip().lstrip("/").casefold()
        muted = "#756c86" if self.app.theme == "paper" else "#a19aac"
        # Reserve the header, padding and visible search field before scrolling.
        chrome = 4 if self.listing.can_focus else 8
        self.listing.styles.max_height = max(
            1, int(self.app.size.height * 0.82) - chrome
        )
        width = max(12, self.query_one("#picker").content_size.width - 2)

        def add(label, value):
            self.indices.append(len(rows))
            self.items.append(value)
            rows.append(label)

        empty = self.query_one("#no_commands", Static)
        empty.update(self.app.t("no_commands"))
        if self.rows is not None:
            for title, value in self.rows:
                if term in str(title).casefold():
                    label = (
                        title.copy()
                        if isinstance(title, Text)
                        else Text(title, style="bold")
                    )
                    label.truncate(width, overflow="ellipsis")
                    add(label, value)
        else:
            groups = list(command_groups(self.app, bool(term)))
            keys_all = {key for _, _, keys in groups for key in keys}
            exact = term in keys_all
            prefix = query.startswith("/") and any(k.startswith(term) for k in keys_all)
            entering_args = False
            if (
                query.startswith("/")
                and " " in query
                and term.split(" ")[0] in keys_all
            ):
                key = term.split(" ")[0]
                empty.update(self.app.t(key) + "   ·   " + self.app.t("args_hint"))
                if command(key).endswith(" ") or " " in term:
                    entering_args = True
            for zh, en, keys in [] if entering_args else groups:
                heading = zh if self.app.lang == "zh" else en
                first = True
                for k in keys:
                    if prefix and not k.startswith(term):
                        continue
                    if exact and k != term:
                        continue
                    if (
                        k not in LABELS
                        or term not in " ".join((k, *LABELS[k], heading)).casefold()
                    ):
                        continue
                    if first:
                        rows.append(Option(Text(heading, style=muted), disabled=True))
                        first = False
                    label = Text(self.app.t(k), style="bold")
                    label.truncate(max(1, width - len(k) - 4), overflow="ellipsis")
                    label.pad_right(max(2, width - label.cell_len - len(k) - 1))
                    label.append("/" + k, style=muted)
                    add(label, command(k))
        self.listing.set_options(rows)
        self.query_one("#no_commands").display = not rows
        self.listing.display = bool(rows)
        if rows:
            self.listing.highlighted = self.indices[self.active if not term else 0]
            self.listing.scroll_home(animate=False)
            if self.active and not term:
                self.listing.scroll_to_highlight()

    @on(Input.Changed)
    def update_query(self, event):
        event.stop()
        self.filter(event.value)

    def action_step(self, amount):
        if self.items:
            index = self.indices.index(self.listing.highlighted)
            self.listing.highlighted = self.indices[(index + amount) % len(self.items)]
            self.listing.scroll_to_highlight()

    def action_dismiss_picker(self):
        self.dismiss(None)

    def action_complete(self):
        if self.items and self.rows is None:
            field = self.query_one(Input)
            field.value = (
                self.items[self.indices.index(self.listing.highlighted)].rstrip() + " "
            )
            field.cursor_position = len(field.value)

    @on(Input.Submitted)
    @on(OptionList.OptionSelected)
    def select_command(self, event):
        event.stop()
        raw = self.query_one(Input).value.strip()
        if self.rows is None and raw.startswith("/") and " " in raw:
            self.dismiss(raw)
        elif self.items:
            self.dismiss(self.items[self.indices.index(self.listing.highlighted)])
