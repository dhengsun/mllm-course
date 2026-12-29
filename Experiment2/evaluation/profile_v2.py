"""Time a clean build, a one-file update and an unchanged scan of public copies."""

import resource
import shutil
import tempfile
import time
from pathlib import Path

from paper import models
from paper.store import connect, index
from .run import disk, write


def profile(cfg, out):
    root = Path(tempfile.mkdtemp(prefix="profile-", dir="cache")).resolve()
    papers = root / "papers"
    papers.mkdir()
    paths = sorted(Path(cfg["papers"]).glob("*.pdf"))
    for path in paths[:-1]:
        shutil.copyfile(path, papers / path.name)
    db = connect(root / "library")
    details = {}
    original = models.encode

    def timed(values, *args, **kwargs):
        t = time.perf_counter()
        vectors = original(values, *args, **kwargs)
        counters["encode_s"] += time.perf_counter() - t
        counters["vectors"] += len(values)
        return vectors

    models.encode = timed
    for name in ("papers49", "increment", "rescan", "images", "images_rescan"):
        if name == "increment":
            shutil.copyfile(paths[-1], papers / paths[-1].name)
        images = name.startswith("images")
        counters = dict(encode_s=0, vectors=0)
        start = time.perf_counter()
        report = index(
            db,
            Path(cfg["images"]).resolve() if images else papers,
            "vision" if images else "text",
            root / "library",
            "auto",
        )
        details[name] = dict(
            counters,
            seconds=time.perf_counter() - start,
            added=report["added"],
            reused=report["reused"],
            failed=report["failed"],
            index_bytes=disk(root / "library"),
            peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        print(name, details[name], flush=True)
        write(out / "build.json", details)
    models.encode = original
    db.close()


if __name__ == "__main__":
    import json

    cfg = json.loads(Path("evaluation/v2.json").read_text())
    profile(cfg, Path(cfg["results"]))
