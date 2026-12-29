"""Offline repeatable V2 regression suite. Keep completed sections independently."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from paper import models
from paper.sdk import Library
from paper.store import connect, index

from .run import classify, disk, evaluate, manifest, performance, table, write


def run():
    parser = argparse.ArgumentParser()
    sections = ["retrieval", "image", "classification", "performance", "agent"]
    for name in sections + ["all", "offline", "resume"]:
        parser.add_argument("--" + name, action="store_true")
    parser.add_argument("--config", type=Path, default=Path("evaluation/v2.json"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    cfg["questions"] = "evaluation/v2.tsv"
    out = Path(cfg["results"])
    out.mkdir(exist_ok=True, parents=True)
    if (out / "config.json").exists() and not args.resume:
        import time

        out = out.parent / (out.name + "-" + str(time.time_ns()))
        out.mkdir()
    print("results", out, flush=True)
    files = manifest(cfg, out)
    if len(files) != 178 or len(list(Library(cfg["library"]).items())) != 178:
        raise ValueError("请先准备 50 篇论文、128 张图并建库")
    config = dict(
        cfg,
        platform=platform.platform(),
        models={k: models.version(k) for k in models.SPECS},
        questions_hash=hashlib.sha256(Path(cfg["questions"]).read_bytes()).hexdigest(),
        corpus=hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest(),
    )
    lock = out / "config.json"
    if lock.exists() and json.loads(lock.read_text()) != config:
        raise ValueError("配置变化，请指定新的 results 目录")
    write(lock, config)
    for name in sections:
        if not (args.all or getattr(args, name)):
            continue
        path = out / (name + ".json")
        required = {
            "retrieval": ["scopes"],
            "image": ["panels", "transcription"],
            "classification": ["local"],
            "performance": ["build", "scan"],
            "agent": [],
        }
        if (
            args.resume
            and path.exists()
            and all((out / (f + ".json")).exists() for f in required[name])
        ):
            continue
        print(name, flush=True)
        if name in ("retrieval", "image"):
            write(path, evaluate(dict(cfg, sections=[name]), out, "library"))
            if name == "retrieval":
                from .scopes import run as scopes

                scopes(cfg, out)
            else:
                from .panels import run as panels
                from .evidence import crops

                crops(cfg, out)
                panels(cfg, out)
            if (
                name == "image"
                and Path("cache/alternatives/tess/eng.traineddata").exists()
            ):
                from .ocr_eval import run as ocr

                ocr(out)
        elif name == "classification":
            lib = Library(cfg["library"])
            result = classify(lib, cfg)
            for variant in result.values():
                matrix = np.zeros((5, 5), dtype=int)
                labels = variant["labels"]
                dev = {
                    x["paper"]
                    for i, x in enumerate(table(Path("evaluation/categories.tsv")))
                    if i % 10 < 2
                }
                for x in variant["detail"]:
                    x["split"] = "dev" if x["paper"] in dev else "test"
                    if x["split"] == "test":
                        matrix[
                            labels.index(x["truth"]), labels.index(x["predicted"])
                        ] += 1
                variant["test"] = dict(
                    matrix=matrix.tolist(),
                    n=int(matrix.sum()),
                    accuracy=float(matrix.trace() / matrix.sum()),
                    macro_f1=float(
                        np.mean(
                            2
                            * matrix.diagonal()
                            / np.maximum(1, matrix.sum(0) + matrix.sum(1))
                        )
                    ),
                )
            write(path, result)
            from .evidence import local

            local(cfg, out)
        elif name == "performance":
            db = connect(Path(cfg["library"]))
            scan = {}
            for key, kind in [("papers", "text"), ("images", "vision")]:
                start = perf_counter()
                r = index(
                    db, Path(cfg[key]).resolve(), kind, Path(cfg["library"]).resolve()
                )
                scan[key] = dict(
                    seconds=perf_counter() - start,
                    **{
                        k: r[k]
                        for k in ["added", "updated", "reused", "failed", "missing"]
                    },
                )
            db.close()
            write(out / "scan.json", dict(scan, bytes=disk(Path(cfg["library"]))))
            performance(cfg, out)
            from .profile_v2 import profile

            profile(cfg, out)
        else:
            from .agent import run as scenarios

            scenarios(cfg, out)
        report(out)


def report(out):
    rows = []
    for name in ["retrieval", "image"]:
        f = out / (name + ".json")
        if f.exists():
            rows.extend(json.loads(f.read_text()))
    with (out / "predictions.jsonl").open("w") as f:
        for x in rows:
            print(json.dumps(x, ensure_ascii=False), file=f)
    summary = []
    for split, group, method in sorted(
        {(x["split"], x["group"], x["method"]) for x in rows}
    ):
        samples = [
            x
            for x in rows
            if (x["split"], x["group"], x["method"]) == (split, group, method)
        ]
        pages = [int(x["page_hit"]) for x in samples if x["page_hit"] is not None]
        summary.append(
            dict(
                split=split,
                group=group,
                method=method,
                n=len(samples),
                hit1=sum(x["hit1"] for x in samples),
                hit5=sum(x["hit5"] for x in samples),
                mrr=round(mean(x["rr10"] for x in samples), 4),
                recall=round(mean(x["recall5"] for x in samples), 4),
                page=f"{sum(pages)}/{len(pages)}" if pages else "-",
                p95_ms=float(np.percentile([x["ms"] for x in samples], 95)),
            )
        )
    write(out / "metrics.json", summary)
    if summary:
        with (out / "summary.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=summary[0])
            w.writeheader()
            w.writerows(summary)
    lines = [
        "# papyra 本地回归实测",
        "",
        "E5-small 与 Chinese-CLIP。80 题含 V1 已见样本，标注待人工复核。按开发和测试分组报告，不能推断独立泛化。E2 查询消融与独立重编码分表展示。",
        "",
        "在 Experiment2 运行 `python -m evaluation.run --all --offline`。",
        "",
        "|集合|任务|方法|Hit@1|Hit@5|MRR@10|页命中|P95 ms|",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        lines.append(
            "|{split}|{group}|{method}|{hit1}/{n}|{hit5}/{n}|{mrr}|{page}|{p95_ms:.1f}|".format(
                **r
            )
        )
    from .analysis import describe

    lines += describe(out, summary)
    for name in ["classification", "performance", "scan", "agent", "ocr"]:
        f = out / (name + ".json")
        if f.exists():
            data = json.loads(f.read_text())
            if name == "classification":
                data = {k: v["test"] for k, v in data.items()}
            if name == "ocr":
                data = {
                    k: sum(x["errors"] for x in data["rows"] if x["engine"] == k)
                    / sum(x["chars"] for x in data["rows"] if x["engine"] == k)
                    for k in ["rapidocr", "tesseract"]
                }
            lines.extend(
                [
                    "",
                    "## " + name,
                    "",
                    "```json",
                    json.dumps(data, ensure_ascii=False, indent=2),
                    "```",
                ]
            )
    lines += ["", "## 未命中样本", ""]
    for x in rows:
        if not x["hit5"] and x["method"] in ("hybrid", "chinese-clip"):
            lines.append(
                f"- {x['id']} {x['query']}，期望 {x['target']}，首位 {next((h['target'] for h in x['hits']), '空')}。"
            )
    if (out / "analysis.md").exists():
        lines.extend(["", (out / "analysis.md").read_text()])
    (out / "report.md").write_text("\n".join(lines) + "\n")
