"""Fixed-query course evaluation. Independent processes isolate model choices."""

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pymupdf
from paper import models
from paper.documents import digest
from paper.sdk import Library


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def disk(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def manifest(cfg, out):
    rows = []
    for k in ("papers", "images"):
        for p in sorted(Path(cfg[k]).glob("*")):
            if p.suffix not in (".pdf", ".jpg"):
                continue
            item = {"name": p.name, "id": digest(p), "bytes": p.stat().st_size}
            if k == "papers":
                with pymupdf.open(p) as doc:
                    arxiv = re.search(r"arXiv:[\d.]+v\d+", doc[0].get_text())
                    item.update(
                        pages=len(doc),
                        pdf=doc.metadata["format"],
                        version=arxiv[0] if arxiv else None,
                    )
            rows.append(item)
    missing = sorted(
        {x["paper"] for x in table(Path("evaluation/categories.tsv"))}
        - {Path(r["name"]).stem for r in rows}
    )
    write(out / "manifest.json", {"files": rows, "missing": missing})
    return rows


def classify(lib, cfg):
    labels = table(Path("evaluation/categories.tsv"))
    cats = list(cfg["topics"])
    topic = models.encode(list(cfg["topics"].values()), "query")
    truth = {x["paper"]: x["primary"] for x in labels}
    docs = [
        (Path(x["path"]).stem, json.loads(x["meta"]))
        for x in lib.db.execute(
            "SELECT path,meta FROM docs JOIN paths USING(id) WHERE kind='text' ORDER BY path"
        )
    ]
    summary = {}
    for variant in ("title", "title_abstract"):
        vec = models.encode(
            [
                m["title"]
                + (" " + m["abstract"] if variant == "title_abstract" else "")
                for _, m in docs
            ],
            "query",
        )
        scores = vec @ topic.T
        matrix = np.zeros((len(cats), len(cats)), dtype=int)
        detail = []
        for (paper, _), s in zip(docs, scores):
            pred = int(s.argmax())
            matrix[cats.index(truth[paper]), pred] += 1
            detail.append(
                {
                    "paper": paper,
                    "truth": truth[paper],
                    "predicted": cats[pred],
                    "review": bool(max(s) - sorted(s)[-2] < 0.02),
                }
            )
        summary[variant] = {
            "n": len(docs),
            "accuracy": float(matrix.trace() / len(docs)),
            "macro_f1": float(
                np.mean(
                    2 * matrix.diagonal() / np.maximum(1, matrix.sum(0) + matrix.sum(1))
                )
            ),
            "review": sum(x["review"] for x in detail) / len(docs),
            "labels": cats,
            "matrix": matrix.tolist(),
            "detail": detail,
        }
    return summary


def evaluate(cfg, out, key):
    lib = Library(cfg[key])
    docs = {
        Path(x["path"]).stem: x["document_id"]
        for x in lib.items()
        if "document_id" in x
    }
    questions = table(Path(cfg.get("questions", "evaluation/questions.tsv")))
    alternative = key == "alternative"
    rows = []
    for split in ("dev", "test"):
        for x in questions:
            if x["split"] != split:
                continue
            typ = x["id"][0]
            query = x["query"]
            targets = x["target"].split(",")
            if typ == "I":
                modes = ["clip" if alternative else "chinese-clip"]
            elif typ == "F":
                modes = (
                    [] if alternative else ["vision", "caption", "context", "hybrid"]
                )
            else:
                modes = ["minilm"] if alternative else ["lexical", "dense", "hybrid"]
            if cfg.get("sections"):
                section = {"P": "retrieval", "I": "image", "F": "image"}[typ]
                if section not in cfg["sections"]:
                    continue
                if typ == "P":
                    modes += ["abstract", "body"]
            for mode in modes:
                if typ == "I":
                    result = lib.search_images(query)
                elif typ == "F":
                    result = lib.search_figures(
                        query, {"mode": mode, "source": x["task"]}
                    )
                else:
                    filters = (
                        {"paper_id": docs[targets[0]]} if x["task"] == "within" else {}
                    )
                    result = lib.search_papers(
                        query,
                        filters,
                        mode="dense"
                        if alternative
                        else "hybrid"
                        if mode in ("body", "abstract")
                        else mode,
                        scope=mode if mode in ("body", "abstract") else "both",
                    )
                hits = []
                for item in result["results"]:
                    target = Path(item["path"]).stem
                    if typ == "I":
                        target = str(int(target))
                    pages = [m["page"] for m in item.get("matches", [])]
                    fig = item.get("figure_id", "").partition(":")[2]
                    correct = target in targets and (
                        typ != "F" or fig == x["evidence"] and int(x["page"]) in pages
                    )
                    hits.append(
                        {
                            "target": target,
                            "rank": item["rank"],
                            "pages": pages,
                            "channels": item.get("channel_ranks", {}),
                            "figure": fig,
                            "correct": correct,
                        }
                    )
                ranks = [h["rank"] for h in hits if h["correct"]]
                rank = min(ranks, default=99)
                page_hit = (
                    any(
                        h["correct"] and h["rank"] <= 5 and int(x["page"]) in h["pages"]
                        for h in hits
                    )
                    if x["page"]
                    else None
                )
                if cfg.get("sections"):
                    pairs = list(
                        dict.fromkeys(
                            (h["target"], p) for h in hits for p in h["pages"] if p
                        )
                    )[:5]
                    page_hit = (
                        any(t in targets and p == int(x["page"]) for t, p in pairs)
                        if x["task"] in ("experiment", "within")
                        else None
                    )
                group = (
                    "image-en"
                    if typ == "I" and query.isascii()
                    else "image-zh"
                    if typ == "I"
                    else "figures"
                    if typ == "F"
                    else "papers"
                )
                rows.append(
                    dict(
                        **x,
                        group=group,
                        method=mode,
                        hit1=int(rank == 1),
                        hit5=int(rank <= 5),
                        rr10=1 / rank if rank <= 10 else 0,
                        recall5=len({h["target"] for h in hits[:5] if h["correct"]})
                        / len(targets),
                        page_hit=page_hit,
                        hits=hits,
                        ms=result["elapsed_ms"],
                    )
                )
        print(key, split, len(rows), flush=True)
    if cfg.get("sections"):
        return rows
    write(out / (key + ".json"), rows)
    write(out / (key + "-classification.json"), classify(lib, cfg))
    return rows


def performance(cfg, out):
    lib = Library(cfg["library"])
    metrics = {}
    for label, func, q, cmd in [
        ("paper", lib.search_papers, "masked autoencoder", "search_paper"),
        ("image", lib.search_images, "a zebra eating grass", "search_image"),
    ]:
        cold = []
        for _ in range(3):
            start = time.perf_counter()
            subprocess.run(
                [sys.executable, "../main.py", "--library", cfg["library"], cmd, q],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            cold.append(round((time.perf_counter() - start) * 1000))
        func(q)
        timings = []
        for _ in range(cfg["repeats"]):
            start = time.perf_counter()
            func(q)
            timings.append((time.perf_counter() - start) * 1000)
        metrics[label] = {
            "cold_ms": cold,
            "n": len(timings),
            "p50": float(np.percentile(timings, 50)),
            "p95": float(np.percentile(timings, 95)),
        }
    metrics.update(
        peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1048576 if sys.platform == "darwin" else 1024),
        api_requests=0,
    )
    write(out / "performance.json", metrics)


def summarize(out):
    rows = json.loads((out / "library.json").read_text()) + json.loads(
        (out / "alternative.json").read_text()
    )
    groups = sorted({(x["split"], x["group"], x["method"]) for x in rows})
    summary = []
    for split, g, m in groups:
        subset = [
            x for x in rows if (x["split"], x["group"], x["method"]) == (split, g, m)
        ]
        pages = [x for x in subset if x["page_hit"] is not None]
        summary.append(
            {
                "split": split,
                "group": g,
                "method": m,
                "n": len(subset),
                "hit1": sum(x["hit1"] for x in subset),
                "hit5": sum(x["hit5"] for x in subset),
                "recall5": round(float(np.mean([x["recall5"] for x in subset])), 4),
                "mrr10": round(float(np.mean([x["rr10"] for x in subset])), 4),
                "page_hits": sum(x["page_hit"] for x in pages),
                "page_n": len(pages),
            }
        )
    with (out / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    lines = [
        "# Paper 课程评测",
        "",
        "50 篇课程 PDF 与 128 张 COCO128 图片。标注由助手基于原文、课程分组和样本画面整理，尚未人工复核。多目标列表未穷举，Recall 仅对已标注集合计算。图表按论文、图号和页码联合判定。单篇内检索的目标论文由题目指定，需结合页码命中解读。",
        "",
        "|集合|任务|方法|题数|Hit@1|Hit@5|Recall@5|MRR@10|页命中|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            "|{split}|{group}|{method}|{n}|{hit1}|{hit5}|{recall5}|{mrr10}|".format(**r)
            + (f"{r['page_hits']}/{r['page_n']}" if r["page_n"] else "—")
            + "|"
        )
    lines += [
        "",
        "## 分类",
        "",
        "|后端|输入|篇数|准确率|Macro-F1|复核比例|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, model in [("library", "E5"), ("alternative", "MiniLM")]:
        for name, x in json.loads(
            (out / (key + "-classification.json")).read_text()
        ).items():
            lines.append(
                f"|{model}|{name}|{x['n']}|{x['accuracy']:.1%}|{x['macro_f1']:.3f}|{x['review']:.1%}|"
            )
    lines += ["", "## 失败样本", ""]
    for x in rows:
        if (
            x["split"] == "test"
            and x["method"] in ("hybrid", "chinese-clip")
            and (not x["hit5"] or x["page_hit"] is False)
        ):
            lines.append(
                f"- {x['id']} {x['query']}，目标 {x['target']}，首位 {x['hits'][0]['target'] if x['hits'] else '无命中'}，{'页码未命中' if x['hit5'] else '前五未命中'}。"
            )
    lines += ["", "## 资源与 OCR", ""]
    perf = json.loads((out / "performance.json").read_text())
    for k in ["paper", "image"]:
        v = perf[k]
        lines.append(
            f"- {k} 独立冷启动 {v['cold_ms']} ms，常驻 {v['n']} 次 P50 {v['p50']:.1f} ms，P95 {v['p95']:.1f} ms。"
        )
    lines.append(f"- 评测主进程峰值 {perf['peak_mb']:.1f} MiB。核心付费请求 0 次。")
    o = json.loads((out / "ocr.json").read_text())
    for k in ("rapidocr", "tesseract"):
        data = [r for r in o["rows"] if r["engine"] == k]
        lines.append(
            f"- {k} 合成转录 {len(data)} 条，CER {sum(x['errors'] for x in data) / sum(x['chars'] for x in data):.2%}，平均 {np.mean([x['seconds'] for x in data]):.3f} 秒，自动触发 {sum(x['route'] == 'scan' for x in data)} 页。"
        )
    lines += [
        "",
        "空白与原生对照页 4 张，路由结果为 "
        + str(o["controls"])
        + "。合成转录无法代表真实扫描件，人工转录组未测。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    if any(
        x in sys.argv
        for x in (
            "--all",
            "--retrieval",
            "--image",
            "--classification",
            "--performance",
            "--agent",
        )
    ):
        from evaluation.benchmark import run

        return run()
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument(
        "--stage", choices=["all", "alternative", "library", "summary"], default="all"
    )
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    out = Path(cfg["results"])
    out.mkdir(exist_ok=True, parents=True)
    if args.stage == "summary":
        return summarize(out)
    if args.stage == "alternative":
        return evaluate(cfg, out, "alternative")
    if args.stage == "all":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "evaluation.run",
                "--config",
                str(args.config),
                "--stage",
                "alternative",
            ],
            env=dict(os.environ, PAPER_TEXT="minilm", PAPER_VISION="clip"),
            check=True,
        )
    manifest(cfg, out)
    meta = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.machine(),
        "models": {k: models.version(k) for k in models.SPECS},
        "weights": {k: disk(models.folder_for(k)) for k in models.SPECS},
        "index_bytes": disk(Path(cfg["library"])),
        "environment_bytes": disk(Path(".venv")),
        "code": hashlib.sha256(
            b"".join(f.read_bytes() for f in sorted(Path("code/paper").glob("*.py")))
        ).hexdigest(),
        "config": cfg,
    }
    write(out / "environment.json", meta)
    evaluate(cfg, out, "library")
    performance(cfg, out)
    if args.stage == "all":
        from .ocr_eval import run

        run(out)
    summarize(out)


if __name__ == "__main__":
    main()
