"""Local, bounded evidence preparation and citation coverage for reading tasks."""

import re

from . import workflows


def prepare(session, task, question, items):
    """Return evidence, required papers and whether a local-library answer was requested."""
    lib = session.lib
    if items:
        docs = list(
            dict.fromkeys(x["document_id"] for x in items if "document_id" in x)
        )
        if task == "compare" and len(docs) < 2:
            raise ValueError("比较需要至少两篇不同的论文")
        if len(items) > 6:
            raise ValueError("一次最多选择六条结果")
        return workflows.select(lib, items, task, include_document=True), docs, True

    previous = session.turns[-1].get("citations", []) if session.turns else []
    if (
        task == "ask"
        and previous
        and re.search(
            r"上文|刚才|上述|上面|前面|继续|追问|这篇|这两篇|这些|它们|该文|这张图|这项|刚刚|为什么|具体呢|\b(?:above|previous|follow[- ]?up|those papers|continue|these papers)\b",
            question,
            re.I,
        )
    ):
        # Re-open the cited chunks in this workspace. Old answers are not evidence.
        rows = []
        for ref in previous[:6]:
            piece = lib.get_evidence(ref["evidence_id"])
            rows.append(dict(piece, title=ref.get("title", "")))
        return rows, [], True

    if task == "research" or (
        task == "ask"
        and re.search(
            r"本库|库中|库里|文献库|当前工作区|我的论文|\b(?:my|this|the|local) library\b",
            question,
            re.I,
        )
    ):
        query = re.sub(
            r"^(?:请)?(?:帮我)?(?:检索|搜索|查找|根据|在|从)?(?:我的)?(?:本库|文献库|当前工作区)(?:中|里|的)?",
            "",
            question,
        ).strip(" ，。")
        snap = lib.retrieve(
            query or question, "search" if task == "research" else "automatic", 5
        )
        snap["agent_context"]=True
        session.show(snap)
        return (
            workflows.select(lib, snap["results"], task, include_document=True),
            [],
            True,
        )
    return [], [], False


def diagnose(data, evidence, required):
    """Validate citations against local evidence and return (verified_refs, errors)."""
    # 校验引用出处、页码和逐字原文；这不能证明回答的推论成立。
    raw_citations = data.get("citations") or []
    errors = []
    verified = []
    for i, ref in enumerate(raw_citations, 1):
        if not isinstance(ref, dict):
            errors.append(f"citation #{i}: must be an object")
            continue
        eid = ref.get("evidence_id")
        row = evidence.get(eid)
        if not row:
            errors.append(f"citation #{i}: unknown evidence_id '{eid}'")
            continue
        page = ref.get("page")
        if row["page"] != page:
            errors.append(
                f"citation #{i}: page mismatch for '{eid}' (got {page}, expected {row['page']})"
            )
            continue
        quote = ref.get("quote")
        if not workflows.quote_matches(quote, row["text"]):
            errors.append(
                f"citation #{i}: quote not found verbatim in '{eid}' (page {row['page']})"
            )
            continue
        verified.append(
            {
                "evidence_id": row["evidence_id"],
                "quote": quote,
                "page": row["page"],
                "method": row["method"],
            }
        )
    if not raw_citations and (required or evidence):
        errors.append("no citations provided for local evidence")
    answer = data.get("answer") or ""
    if raw_citations:
        bad_marks = [
            n
            for n in re.findall(r"\[(\d+)\]", answer)
            if int(n) < 1 or int(n) > len(raw_citations)
        ]
        if bad_marks:
            errors.append(
                f"answer references [{', '.join(bad_marks)}] outside 1..{len(raw_citations)}"
            )
    covered = {evidence[x["evidence_id"]]["document_id"] for x in verified}
    missing = [doc for doc in required if doc not in covered]
    if missing:
        errors.append(
            "missing citation for required document_id(s): " + ", ".join(missing)
        )
    if errors or not verified:
        return [], errors
    return verified, []


def check(data, evidence, required):
    refs, errors = diagnose(data, evidence, required)
    return refs if not errors else []


def sources(lib, refs):
    """Revalidate saved quotes and paths before opening the corresponding pages."""
    rows = []
    for ref in refs:
        piece = lib.get_evidence(ref["evidence_id"])
        if not workflows.verify({"citations": [ref]}, [piece]):
            raise ValueError("引用已失效，请重新检索")
        rows.append(
            dict(
                document_id=piece["document_id"],
                title=ref.get("title"),
                path=piece["path"],
                page=piece["page"],
                matches=[
                    dict(
                        page=piece["page"],
                        text=ref["quote"],
                        bbox=piece.get("bbox"),
                        evidence_id=ref["evidence_id"],
                    )
                ],
            )
        )
    if not rows:
        raise ValueError("当前回答没有可核验引用")
    return rows
