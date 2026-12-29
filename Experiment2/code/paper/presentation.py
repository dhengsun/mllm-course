"""Human-readable terminal summaries. Do not mutate stored data or machine output."""

import json
import re
from pathlib import Path


def brief(value, limit=115):
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def summary(result, en=False, *, compact=False):
    """Return compact terminal lines, or None for uncommon diagnostic commands."""

    def tr(zh, english):
        return english if en else zh

    lines = []
    if (
        "text" in result
        and "vision" in result
        and all(
            isinstance(result[k], dict) and "missing" in result[k]
            for k in ("text", "vision")
        )
    ):
        for k, zh in (("text", "文本"), ("vision", "视觉")):
            item = result[k]
            status = (
                tr("就绪", "Ready")
                if not item["missing"]
                else tr("缺少文件", "Missing files") + f" × {len(item['missing'])}"
            )
            lines.append(
                "  ·  ".join([tr(zh, k), item["version"].split("@")[0], status])
            )
        return lines
    if "query" in result:
        for row in result["results"]:
            path = Path(row["path"]).absolute()
            title = " ".join((row.get("title") or path.name).split())
            meta = [str(row["year"])] if row.get("year") else []
            if row.get("number"):
                meta.append(f"{row['source'].title()} {row['number']}")
            if row.get("topic"):
                meta.append(row["topic"])
            hits = row.get("matches") or []
            if hits and hits[0].get("page"):
                meta.append(f"p.{hits[0]['page']}")
            elif hits and hits[0].get("text"):
                meta.append(tr("摘要", "Abstract"))
            lines.append("  ·  ".join([f"#{row['rank']}  {title}", *meta]))
            lines.append(f"    {path}")
            if not compact and hits and hits[0].get("text"):
                lines.append("    " + brief(hits[0]["text"], 95))
        return lines or [tr("没有匹配结果", "No matches")]
    if "added" in result:
        fields = [
            ("added", "新增"),
            ("reused", "复用"),
            ("updated", "更新"),
            ("missing", "缺失"),
            ("failed", "失败"),
        ]
        lines.append(
            "  ·  ".join(
                f"{tr(zh, k)} {result.get(k, 0)}"
                for k, zh in fields
                if k in ("added", "reused", "failed") or result.get(k)
            )
        )
        if result.get("needs_review"):
            lines.append(
                tr("待复核", "Review") + " " + str(len(result["needs_review"]))
            )
        if result.get("ocr"):
            lines.append(f"OCR  × {len(result['ocr'])}")
    elif "restored" in result:
        lines.append(
            f"{tr('已恢复', 'Restored')} {result['restored']}  ·  {tr('失败', 'Failed')} {result['failed']}"
        )
    elif "batch" in result and "results" in result:
        rows = result["results"]
        dry = result.get("dry_run")
        lines.append(
            f"{tr('预览', 'Preview') if dry else tr('已处理', 'Processed')} {len(rows)}  ·  {tr('失败', 'Failed')} {result['failed']}"
        )
        for row in rows:
            src, dst = Path(row["src"]), Path(row["dst"])
            label = " ".join((row.get("title") or src.name).split())
            flags = [
                tr("待复核", "Review") if row.get("review") else "",
                tr("重名", "Conflict") if row.get("conflict") else "",
                tr("原位", "Unchanged") if row.get("unchanged") else "",
            ]
            lines.append("  ·  ".join(filter(None, [label, row.get("topic"), *flags])))
            lines.append(f"    {src.absolute()}")
            if src != dst:
                lines.append(f"  → {dst.absolute()}")
        if not dry and rows:
            lines.append(tr("批次", "Batch") + "  " + result["batch"])
    elif "built" in result and "figures" in result:
        lines.append(
            f"{tr('新增图表', 'New figures')} {result['figures']}  ·  {tr('新增区域', 'New regions')} {result.get('regions', 0)}"
        )
    else:
        return None
    for error in result.get("errors", []):
        lines.append(
            f"! {Path(error['path']).absolute()}  {brief(error['reason'])}"
            if isinstance(error, dict) and "path" in error and "reason" in error
            else brief(error)
        )
    return lines


def answer_text(text):
    """Unwrap legacy structured replies, keeping ordinary Markdown and code intact."""
    text = text.strip()
    text = re.sub(r"^<think>.*?</think>\s*(?=\S)", "", text, count=1, flags=re.S | re.I)
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S | re.I)
    candidate = fenced[1] if fenced else text
    if candidate.startswith("{"):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            return text
        if (
            isinstance(obj, dict)
            and isinstance(obj.get("answer"), str)
            and "citations" in obj
        ):
            return obj["answer"].strip()
    return text


def timeline(events):
    """Ignore internal agent snapshots. Unmarked old results are grouped with the following turn."""
    last_turn = max((i for i, (k, _) in enumerate(events) if k == "turn"), default=-1)
    return [
        (kind, row)
        for i, (kind, row) in enumerate(events)
        if kind == "turn"
        or (not row.get("agent_context") and (row.get("user_search") or i > last_turn))
    ]


def preview(text):
    if len(text) <= 650 and len(text.splitlines()) <= 13:
        return text
    lines = text[:540].splitlines()[:10]
    excerpt = "\n".join(lines).rstrip()
    boundary = excerpt.rfind("\n\n")
    if boundary >= 130:
        excerpt = excerpt[:boundary]
    return excerpt + " …"
