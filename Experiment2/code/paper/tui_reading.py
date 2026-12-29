"""Resolve named papers in the active library for Chat's reading commands."""

from pathlib import Path
import shlex

from .web import snapshot


def reading_command(session, line, lang):
    command, _, arguments = line.partition(" ")
    if command not in ("/compare", "/review"):
        return line
    args = shlex.split(arguments)
    # Existing numbered references belong to a previous results snapshot.
    if not args or args[0].startswith("@") or args[0].isdigit():
        return line
    count = 2 if command == "/compare" else 1
    if len(args) < count:
        raise ValueError(
            "请指定两篇论文的文件名或标题"
            if lang == "zh"
            else "Specify two paper filenames or titles."
        )
    docs = [row for row in session.lib.items() if "document_id" in row]
    picked = []
    for name in args[:count]:
        matches = []
        for row in docs:
            path = Path(row["path"])
            names = (path.name, path.stem, row["title"], row["document_id"])
            if any(name.casefold() == value.casefold() for value in names):
                matches.append(row)
        if len(matches) != 1:
            if lang == "zh":
                raise ValueError(
                    f"无法唯一定位「{name}」，请输入库内完整文件名或用引号括起完整标题。"
                )
            raise ValueError(
                f'No unique match for "{name}". Use a library filename or a quoted full title.'
            )
        picked.append(matches[0])
    if len({x["document_id"] for x in picked}) != count:
        raise ValueError(
            "比较需要至少两篇不同的论文"
            if lang == "zh"
            else "Select two distinct papers."
        )
    # Validate both originals before changing the previous selection.
    for i, row in enumerate(picked, 1):
        session.lib.path(row["document_id"])
        row["rank"] = i
    session.show(dict(snapshot(session.lib,picked,line),agent_context=True))
    refs = ["@" + str(i) for i in range(1, count + 1)]
    question = " ".join(args[count:]) or " / ".join(row["title"] for row in picked)
    return shlex.join([command, *refs, question])
