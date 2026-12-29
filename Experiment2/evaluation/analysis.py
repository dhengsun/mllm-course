"""Render the evidence appendix using only measured files."""

import json
from statistics import mean


def read(out, name):
    return json.loads((out / (name + ".json")).read_text())


def describe(out, summary):
    lines = []
    scores = [x for x in summary if x["split"] == "test" and x["group"] == "papers"]
    if scores:
        svg = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="300" viewBox="0 0 900 300"><rect width="900" height="300" fill="#f2f7f5"/><g font-family="system-ui,sans-serif" fill="#143c38" font-size="16"><text x="24" y="35" font-weight="bold">papyra</text><text x="165" y="35">Hit@5 · 40 题</text><text x="550" y="35">P95 · ms</text>'
        ]
        for i, r in enumerate(scores):
            y = 64 + 44 * i
            svg.append(f'<text x="24" y="{y + 15}">{r["method"]}</text>')
            for x, w, label, color in [
                (165, 300 * r["hit5"] / r["n"], f"{r['hit5']}/{r['n']}", "#137465"),
                (
                    550,
                    230 * r["p95_ms"] / max(s["p95_ms"] for s in scores),
                    f"{r['p95_ms']:.1f}",
                    "#af6229",
                ),
            ]:
                svg.append(
                    f'<rect x="{x}" y="{y}" width="{w:.1f}" height="20" fill="{color}"/><text x="{x + w + 8}" y="{y + 16}">{label}</text>'
                )
        (out / "quality.svg").write_text("".join(svg) + "</g></svg>")
        lines.extend(
            [
                "",
                "![不同方法的前五命中与逐题耗时](quality.svg)",
                "",
                "摘要、正文两行均保留 BM25。纯向量包含两条向量通道。各通道按论文去重取前 30，以 1/(60+名次) 融合。定位题按前五个去重文档页码对计分，其中四道指定论文。纯中文输入用离线术语词表扩展，保留原查询。",
            ]
        )
    if (out / "scopes.json").exists():
        scopes = read(out, "scopes")
        lines += [
            "",
            "## E2 独立重编码",
            "",
            "冻结全文与关键词索引，每组新建数据库副本并清空文本向量。耗时包含编码和写入，大小含共同的关键词、元数据与图片向量。后台有其他实验并发，不用于严格比较速度。",
            "",
            "|范围|编码秒数|库大小 MiB|测试题 P95 ms|前五命中|",
            "|---|---:|---:|---:|---:|",
        ]
        for name, x in scopes.items():
            results = {
                q["id"]: q
                for q in read(out, "retrieval")
                if q["method"] == ("hybrid" if name == "both" else name)
                and q["split"] == "test"
            }
            hits = sum(
                bool(set(results[k]["target"].split(",")) & set(ids[:5]))
                for k, ids in x["predictions"]
            )
            lines.append(
                f"|{name}|{x['seconds']:.2f}|{x['bytes'] / 2**20:.2f}|{x['p95_ms']:.1f}|{hits}/{len(results)}|"
            )
    if (out / "transcription.json").exists():
        test = [x for x in read(out, "transcription") if x["split"] == "test"]
        errors = sum(x["errors"] for x in test)
        chars = sum(x["chars"] for x in test)
        lines += [
            "",
            "## E3 科研图表与 OCR",
            "",
            f"从 10 个指定图表页按文字层坐标渲染图注首行。测试部分 {len(test)} 行，RapidOCR PP-OCRv4 的 CER 为 {errors}/{chars}（{errors / chars:.2%}）。NFKC、大小写折叠、忽略空白。参考来自 PDF 文字层，未人工转录。下方 ocr 字段另列 12 张合成图对照。",
        ]
    if (out / "panels.json").exists():
        rows = read(out, "panels")["predictions"]
        lines += [
            "",
            "另在 10 个题目目标与 10 个固定干扰项上做消融。视觉使用整页，按 OCR 词项重合度、图注词项重合度依次加入排名融合。这个候选池比全库小，结果单列。",
            "",
        ]
        for stage, title in zip(
            ("vision", "ocr", "caption"), ("整页视觉", "增加 OCR", "再加图注")
        ):
            ranks = [
                x["rank"] for x in rows if x["stage"] == stage and x["split"] == "test"
            ]
            lines.append(
                f"- {title}，Hit@1 为 {ranks.count(1)}/{len(ranks)}，Hit@5 为 {sum(r <= 5 for r in ranks)}/{len(ranks)}。"
            )
    if (out / "local.json").exists():
        data = read(out, "local")
        test = [x for x in data["detail"] if x["split"] == "test"]
        lines += [
            "",
            "## E4 实际归档分类器",
            "",
            f"五类各 8 篇测试。标题、摘要与代表性正文分别编码，准确率 {data['accuracy']:.1%}，Macro-F1 为 {data['macro_f1']:.4f}，待复核 {sum(x['review'] for x in test)}/{len(test)}，含解析每篇平均 {mean(x['seconds'] for x in test):.2f} 秒。只预测，零生成请求。下方 classification 另列标题、标题加摘要两个受控基线。",
            "",
            "|真实类别 / 预测|" + "|".join(data["labels"]) + "|",
            "|---|---|---|---|---|---|",
        ]
        for name, row in zip(data["labels"], data["matrix"]):
            lines.append("|" + name + "|" + "|".join(map(str, row)) + "|")
    if (out / "build.json").exists():
        lines += [
            "",
            "## E5 新库、增量与重扫",
            "",
            "|阶段|秒|新增|复用|编码向量数|索引 MiB|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k, r in read(out, "build").items():
            lines.append(
                f"|{k}|{r['seconds']:.2f}|{r['added']}|{r['reused']}|{r['vectors']}|{r['index_bytes'] / 2**20:.2f}|"
            )
        lines += [
            "",
            "冷启动按新进程测三次，未清空文件系统缓存。常驻预热后重复 30 次，单位毫秒。后台实验存在资源竞争。",
        ]
    return lines
