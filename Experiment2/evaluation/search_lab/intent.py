"""Measure semantic routing on unprefixed queries; explicit scopes always win."""

import numpy as np
from paper.models import encode
from evaluation.run import table
from pathlib import Path
import re
import torch

PROTOTYPES = {
    "search": [
        "研究论文提出的方法、模型和理论",
        "算法原理、数据集与实验结论",
        "research papers about machine learning methods",
    ],
    "image": [
        "日常生活中人物、动物、物体或者场景的照片",
        "街道上的交通工具、户外活动和自然风景",
        "a photograph of objects, people, animals or food",
    ],
    "figure": [
        "论文里的架构图、流程图、曲线或示意图",
        "模型对比表格和消融实验数据表",
        "diagram of a model architecture or benchmark results table",
    ],
}


def baseline(q):
    if re.search(
        r"架构图|图表|图示|[图表]\s*[A-Z]?\d|\b(?:diagram|figure|chart)\b|\b(?:fig\.?|table)\s*\d",
        q,
        re.I,
    ):
        return "figure"
    if not re.search(r"论文|文献|\bpapers?\b", q, re.I) and re.search(
        r"图片|照片|图像|\b(?:photos?|images?)\b", q, re.I
    ):
        return "image"
    return "search"


if __name__ == "__main__":
    torch.set_num_threads(4)
    rows = [
        x for x in table(Path("evaluation/v2.tsv")) if x["split"] == "test"
    ] + table(Path("evaluation/search_lab/queries.tsv"))
    p = encode(sum(PROTOTYPES.values(), []), "passage").reshape(3, 3, -1).mean(1)
    p = p / np.linalg.norm(p, axis=1, keepdims=True)
    s = encode([x["query"] for x in rows], "query") @ p.T
    for k, target in zip("PIFN", ["search", "image", "figure", "search"]):
        idx = [i for i, x in enumerate(rows) if x["id"][0] == k]
        print(
            k,
            len(idx),
            sum(baseline(rows[i]["query"]) == target for i in idx),
            sum(list(PROTOTYPES)[np.argmax(s[i])] == target for i in idx),
        )
    np.save("cache/search_lab/intent.npy", s)
