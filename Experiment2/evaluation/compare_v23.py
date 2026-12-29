"""Reproduce the offline regression comparison from Experiment2."""

from contextlib import closing
from pathlib import Path
import json
from .run import write, table
from .evidence import local
from paper.sdk import Library

OUT = Path("results/v23")
CFG = json.loads(Path("evaluation/v2.json").read_text())


def evaluate(lib, x, method, papers):
    query = x["query"]
    targets = x["target"].split(",")
    if x["id"][0] == "F":
        result = lib.search_figures(query, {"source": x["task"], "mode": method})
    elif x["id"][0] == "I":
        result = lib.search_images(query)
    else:
        filters = {"paper_id": papers[targets[0]]} if x["task"] == "within" else {}
        result = lib.search_papers(query, filters, mode=method)
    hits = []
    pairs = []
    for row in result["results"]:
        t = Path(row["path"]).stem
        if x["id"][0] == "I":
            t = str(int(t))
        pages = [m["page"] for m in row.get("matches", [])]
        correct = t in targets and (
            x["id"][0] != "F"
            or (
                row["figure_id"].partition(":")[2] == x["evidence"]
                and int(x["page"]) in pages
            )
        )
        pairs.extend((t, p) for p in pages if p)
        hits.append(dict(target=t, correct=correct, pages=pages))
    rank = next((i for i, h in enumerate(hits, 1) if h["correct"]), 99)
    page_hit = (
        any(
            t in targets and p == int(x["page"])
            for t, p in list(dict.fromkeys(pairs))[:5]
        )
        if x["task"] in ("experiment", "within")
        else None
    )
    return dict(
        id=x["id"],
        split=x["split"],
        method=method,
        hit1=int(rank == 1),
        hit5=int(rank <= 5),
        rr10=1 / rank if rank <= 10 else 0,
        page_hit=page_hit,
        hits=hits,
    )


def retrieval():
    rows = []
    with closing(Library(CFG["library"])) as lib:
        papers = {
            Path(x["path"]).stem: x["document_id"]
            for x in lib.items()
            if "document_id" in x
        }
        assert len(papers) == 50 and len(list(lib.items())) == 178
        for name in ("v2", "heldout"):
            for q in table(Path("evaluation") / (name + ".tsv")):
                methods = ["hybrid"] if name == "v2" else ["lexical", "dense", "hybrid"]
                for method in methods:
                    rows.append(evaluate(lib, q, method, papers))
    write(OUT / "predictions.json", rows)


def report():
    rows = json.loads((OUT / "predictions.json").read_text())
    old = [
        json.loads(line)
        for line in Path("results/v2/predictions.jsonl").read_text().splitlines()
    ]
    lines = [
        "# papyra V2.3 离线评测",
        "",
        "在 Experiment2 使用完整安装环境执行 `python -m evaluation.compare_v23`。复用 V2 的课程库及现有替代模型库。",
        "",
        "## 检索",
        "",
        "方法 | 题数 | Hit@1 | Hit@5 | MRR@10 | 前五证据页命中",
        "---|---:|---:|---:|---:|---:",
    ]

    def metrics(name, subset):
        n = len(subset)
        page = [r["page_hit"] for r in subset if r.get("page_hit") is not None]
        value = f"{sum(page)}/{len(page)}" if page else "—"
        lines.append(
            f"{name} | {n} | {sum(x['hit1'] for x in subset)} | {sum(x['hit5'] for x in subset)} | {sum(x['rr10'] for x in subset) / n:.4f} | {value}"
        )

    for prefix, title in zip("PIF", ["论文", "图片", "图表"]):
        for version, data in [("V2", old), ("V2.3", rows)]:
            subset = [
                x
                for x in data
                if x["id"].startswith(prefix)
                and x["split"] == "test"
                and x["method"] in ("hybrid", "chinese-clip")
            ]
            assert len(subset) == dict(P=40, I=16, F=8)[prefix]
            metrics(title + " " + version, subset)
    for method in ["lexical", "dense", "hybrid"]:
        metrics(
            "新题 " + method,
            [x for x in rows if x["split"] == "new" and x["method"] == method],
        )
    lines += [
        "",
        "V2 测试组已见，用于回归。新增 12 个中文查询在本次运行前按标题编写，目标论文未作为 v2.tsv 的检索答案。检索库仍相同，题目未经独立人工审核。图表命中同时要求文献、编号与页码正确。",
        "",
        "本次[首轮](first-pass.md)论文前五证据页仅命中 4/8。检查这些已见样例后，将文献级融合与证据级排序分开，保留页内关键词命中的 BM25 顺序。复测属于回归，不能视为盲测。新增中文题的纯向量首位命中多于混合检索，保留两种模式供选择。",
        "",
        "## 分类",
        "",
        "方法 | 正确 | Macro-F1 | 需复核 | 自动通过中正确",
        "---|---:|---:|---:|---:",
    ]
    for version in ["v2", "v23"]:
        d = json.loads(Path("results", version, "local.json").read_text())
        tests = [r for r in d["detail"] if r["split"] == "test"]
        accepted = [r for r in tests if not r["review"]]
        lines.append(
            f"{version} | {sum(x['truth'] == x['prediction'] for x in tests)}/40 | {d['macro_f1']:.4f} | {40 - len(accepted)} | {sum(x['truth'] == x['prediction'] for x in accepted)}/{len(accepted)}"
        )
    lines += [
        "",
        "每类前两篇用于开发，后八篇用于回归。按课程主类计分，跨领域论文可能存在多个合理类别。新版在前两类分差低于 0.02 或语义首选与综合首选不一致时标记复核。分数不是概率。",
        "",
        "## 独立物体检索",
        "",
        "方法 | 候选图 | 类别数 | Hit@1 | Hit@5",
        "---|---:|---:|---:|---:",
    ]
    gallery = None
    for method, title in [
        ("raw", "Chinese CLIP 中文类别"),
        ("prompt", "Chinese CLIP 中文提示集成"),
        ("clip", "CLIP 英文提示"),
    ]:
        d = json.loads((OUT / (method + ".json")).read_text())
        if gallery is None:
            gallery = d["candidates"]
        assert gallery == d["candidates"]
        tests = [x for x in d["detail"] if x["split"] == "test"]
        lines.append(
            f"{title} | {len(gallery)} | {len(tests)} | {sum(x['hit1'] for x in tests)} | {sum(x['hit5'] for x in tests)}"
        )
    lines += [
        "",
        "使用 COCO128 压缩包中的目标框类别，排除旧题目标图和缺标注文件。类别编号能被 5 整除的 14 类作开发，其余 56 类测试。每类一个查询，命中任一含该物体的图片即得分。英文提示对照同时改变语言与模型，不能归因于单一因素。此任务与原图像问句的难度不同。",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import subprocess, sys, os

    OUT.mkdir(exist_ok=True, parents=True)
    for method in ["raw", "prompt", "clip"]:
        output = subprocess.check_output(
            [sys.executable, "-m", "evaluation.objects", method],
            env=dict(os.environ, PAPER_VISION="clip" if method == "clip" else "vision"),
        )
        (OUT / (method + ".json")).write_bytes(output)
    retrieval()
    local(CFG, OUT)
    report()
