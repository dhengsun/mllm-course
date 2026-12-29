"""Re-encode each ablation from the same frozen lexical chunks."""

import json
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
from paper import models
from paper.documents import split
from paper.sdk import Library
from .run import table, write


def run(cfg, out):
    lib = Library(cfg["library"])
    token = models.load("text")[1]
    rows = lib.db.execute(
        "SELECT id,meta FROM docs WHERE kind='text' ORDER BY id"
    ).fetchall()
    results = {}
    for scope in ("abstract", "body", "both"):
        root = Path(tempfile.mkdtemp(dir="cache", prefix="scope-"))
        db = sqlite3.connect(root / "paper.sqlite")
        lib.db.backup(db)
        db.execute(
            "UPDATE chunks SET vec=NULL WHERE doc IN (SELECT id FROM docs WHERE kind='text')"
        )
        db.execute("DELETE FROM summaries")
        db.commit()
        db.execute("VACUUM")
        start = time.perf_counter()
        for uid, meta in rows:
            info = json.loads(meta)
            if scope != "body" and info["title"] + info["abstract"]:
                parts = list(
                    split(
                        [
                            dict(
                                text=info["title"] + " " + info["abstract"],
                                section="",
                                page=1,
                                bbox=[0] * 4,
                            )
                        ],
                        token,
                    )
                )
                v = models.encode([x["text"] for x in parts]).mean(0)
                v /= max(np.linalg.norm(v), 1e-9)
                db.execute(
                    "INSERT INTO summaries VALUES(?,?,?)",
                    (uid, v.tobytes(), models.version("text")),
                )
            if scope != "abstract":
                pieces = sorted(
                    (
                        (key, json.loads(raw)["text"])
                        for key, raw in db.execute(
                            "SELECT id,data FROM chunks WHERE doc=?", (uid,)
                        )
                    ),
                    key=lambda x: len(x[1]),
                )
                vectors = models.encode([x[1] for x in pieces])
                db.executemany(
                    "UPDATE chunks SET vec=? WHERE id=?",
                    [
                        (v.tobytes(), k)
                        for (k, _), v in zip(pieces, vectors, strict=True)
                    ],
                )
            db.commit()
        seconds = time.perf_counter() - start
        db.close()
        test = Library(root)
        docs = {
            Path(x["path"]).stem: x["document_id"]
            for x in test.items()
            if "document_id" in x
        }
        elapsed = []
        predictions = []
        test.search_papers("model", scope=scope)
        for q in table(Path("evaluation/v2.tsv")):
            if q["split"] != "test" or not q["id"].startswith("P"):
                continue
            filters = {"paper_id": docs[q["target"]]} if q["task"] == "within" else {}
            result = test.search_papers(q["query"], filters, scope=scope)
            elapsed.append(result["elapsed_ms"])
            predictions.append(
                [q["id"], [Path(x["path"]).stem for x in result["results"]]]
            )
        test.close()
        results[scope] = dict(
            seconds=seconds,
            bytes=(root / "paper.sqlite").stat().st_size,
            p95_ms=float(np.percentile(elapsed, 95)),
            predictions=predictions,
        )
        write(out / "scopes.json", results)
        print(scope, seconds, flush=True)


if __name__ == "__main__":
    cfg = json.loads(Path("evaluation/v2.json").read_text())
    run(cfg, Path(cfg["results"]))
