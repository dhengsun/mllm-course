"""Small offline intent classifier. No corpus IDs or test prompts."""

import re
import os
from pathlib import Path
from time import perf_counter
from functools import lru_cache
from . import models
import numpy as np

SEEDS = [
    "基于深度学习的神经网络算法与论文",
    "图像分类和视觉编码器的训练方法",
    "自然语言处理与生成式人工智能",
    "a research paper on machine learning",
    "image feature extraction models",
    "孩子们在公园里放风筝",
    "海边的红色帆船",
    "路边正在吃东西的动物",
    "a woman in a restaurant with pizza",
    "a big animal next to a car",
]


@lru_cache(maxsize=1)
def prototypes():
    mat = models.encode(SEEDS, "query").reshape(2, 5, -1).mean(1)
    return mat / np.linalg.norm(mat, axis=1, keepdims=True)


def route(q, sim=None):
    if re.search(
        r"结构图|热力图|柱状图|散点图|折线图|架构图|图表|图示|流程图|示意图|曲线图|表格|[图表]\s*[A-Z]?\d|\b(?:diagram|figure|chart|architecture|pseudocode)\b|\b(?:fig\.?|table)\s*\d",
        q,
        re.I,
    ):
        return "figure"
    if re.search(r"论文|文献|\bpapers?\b", q, re.I):
        return "search"
    if re.search(r"照片|相片|图片中|图片里|\b(?:photos?|photographs?)\b", q, re.I):
        return "image"
    if sim is None:
        if models.status()["text"]["missing"]:
            return "search"
        sim = models.encode([q], "query")[0] @ prototypes().T
    return "image" if sim[1] > sim[0] + 0.01 else "search"


def score(q, ranks):
    """融合通道名次，避免直接比较不同向量空间的相似度。"""
    question = bool(re.search(r"[\u4e00-\u9fff]", q))
    experiment = bool(
        re.search(r"消融|实验|表格|数据集|ablation|experiment|table\s*\d", q, re.I)
    )
    weights = {
        "body": 1,
        "abstract": 0.2 if experiment else 1,
        "lexical": 0.4 if question and not experiment else 1,
    }
    return sum(weights[k] / (3 + r) for k, r in ranks.items())


def plan(q, scope="automatic", limit=10):
    """Keep explicit types authoritative; parse only explicit year/count constraints."""
    text = q.strip()
    number = re.search(
        r"(?:前\s*([一二两三四五六七八九十]|\d+)\s*[篇张个条]|\btop\s*(\d+)\b)",
        text,
        re.I,
    )
    if number:
        v = number[1] or number[2]
        limit = (
            int(v)
            if v.isdigit()
            else "零一二三四五六七八九十".index(v.replace("两", "二"))
        )
        text = text.replace(number[0], " ")
    if not 1 <= limit <= 100:
        raise ValueError("top-k 1–100")
    years = {}
    date = re.search(
        r"((?:19|20)\d\d)\s*年\s*(之后|以后|以前|之前|以来|及以后|及以前)", text
    )
    period = re.search(
        r"((?:19|20)\d{2})\s*年?\s*(?:到|至|[-–])\s*((?:19|20)\d{2})\s*年", text
    )
    if period:
        years = dict(year_min=int(period[1]), year_max=int(period[2]))
        if years["year_min"] > years["year_max"]:
            raise ValueError("Invalid year range")
        text = text.replace(period[0], " ")
    elif date:
        before = date[2].endswith("前")
        years["year_max" if before else "year_min"] = int(date[1]) + (
            0 if date[2].startswith("及") or date[2] == "以来" else -1 if before else 1
        )
        text = text.replace(date[0], " ")
    text = re.sub(
        r"^(?:请)?(?:帮我)?(?:搜索|查找|找一下|找出|搜一下|给我找一下|找)\s*", "", text
    ).strip(" ，。")
    if not text:
        text = q.strip()
    if not text:
        raise ValueError("Empty query")
    if scope == "all":
        targets = ["search", "figure", "image"]
    elif scope == "automatic":
        primary = route(text)
        targets = [primary]
        # Keep a second lane for requests that could refer to a paper or its illustrations.
        if (
            primary == "search"
            and not re.search(r"论文|文献|\bpapers?\b", text, re.I)
            and re.search(
                r"架构|概览|流程|消融|曲线|对比|实验结果|基准测试|结构图|示意|折线|柱状|散点|热力图|\b(?:overview|framework|pipeline|procedures?|results?|benchmark|comparison|comparing|ablation|graphical|schematic|plots?)\b",
                text,
                re.I,
            )
        ):
            targets.append("figure")
        if re.search(r"和|以及|同时|还有|与|\band\b", text, re.I):
            if (
                re.search(r"论文|文献|\bpapers?\b", text, re.I)
                and "search" not in targets
            ):
                targets.append("search")
            if (
                re.search(r"照片|图片|\bphotos?\b", text, re.I)
                and "image" not in targets
            ):
                targets.append("image")
    else:
        targets = [scope]
    return text, targets, years, limit


def tool_search(lib, text, filters, limit, mode, scope):
    """Keep external tool limits authoritative even if the query contains a count."""
    if limit < 1:
        raise ValueError("top-k must be positive")
    if scope not in ("automatic", "all"):
        return ranked_papers(lib, text, filters, limit, mode, scope)
    if filters or mode != "hybrid":
        raise ValueError(
            "Mixed retrieval requires hybrid mode without separate filters"
        )
    return retrieve(lib, text, scope, limit, max_results=limit)


def ranked_papers(lib, text, filters=None, limit=10, mode="hybrid", scope="both"):
    """Keep the exact-match priority and Top-5 membership of the first stage."""
    if mode != "hybrid" or scope != "both":
        return lib.search_papers(text, filters, limit, mode, scope)
    if limit < 1:
        raise ValueError("top-k must be positive")
    result = lib.search_papers(text, filters, limit=max(5, limit))
    docs = result["results"]
    root = os.environ.get("PAPYRA_RERANKER_PATH")
    shortlist = docs[:5]
    if root and len(shortlist) > 1:
        from .reranker import scores

        inputs = [
            dict(title=d["title"], texts=[m["text"][:550] for m in d["matches"][:2]])
            for d in shortlist
        ]
        values = scores(Path(root).expanduser().resolve(strict=True), text, inputs)
    else:
        values = [score(text, d["channel_ranks"]) for d in shortlist]
    for d, value in zip(shortlist, values, strict=True):
        d["rerank_score"] = value
    docs[:5] = sorted(
        docs[:5], key=lambda d: (d["exact"], d["rerank_score"]), reverse=True
    )
    result["results"] = docs[:limit]
    for i, row in enumerate(result["results"], 1):
        row["rank"] = i
    result["returned_documents"] = len(result["results"])
    return result


def retrieve(lib, q, scope="automatic", limit=10, *, max_results=None):
    start = perf_counter()
    text, targets, years, limit = plan(q, scope, limit)
    if max_results is not None:
        limit = min(max_results, limit)
    if years and "image" in targets:
        # Standalone photos have no publication year. Never claim to filter them.
        targets = [t for t in targets if t != "image"]
        if not targets:
            raise ValueError("Photos cannot be filtered by publication year")
    batches = []
    for target in targets:
        if target == "search":
            result = ranked_papers(lib, text, years, limit)
        elif target == "figure":
            result = lib.search_figures(text, years, limit=limit)
        elif target == "image":
            result = lib.search_images(text, limit=limit)
        else:
            raise ValueError("Unknown search scope")
        batches.append(result)
    # Keep modality-specific scores separate. Round-robin preserves rank within each list.
    rows = [
        dict(batch["results"][i], target=t)
        for i in range(limit)
        for t, batch in zip(targets, batches)
        if i < len(batch["results"])
    ][:limit]
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    return dict(
        query=q,
        mode="auto",
        targets=targets,
        filters=years,
        results=rows,
        returned_documents=len(rows),
        candidate_documents=sum(b["candidate_documents"] for b in batches),
        elapsed_ms=round((perf_counter() - start) * 1000),
    )
