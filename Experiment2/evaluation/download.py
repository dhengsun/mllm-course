"""Fetch only the PDFs listed by the course. Run from Experiment2."""

import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf


def fetch(uid):
    output = Path("data/course") / (uid + ".pdf")
    sample = Path("data/papers") / output.name
    if not output.exists():
        if sample.exists():
            shutil.copyfile(sample, output)
        else:
            part = output.with_suffix(".part")
            code = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "180",
                    "https://arxiv.org/pdf/" + uid,
                    "-o",
                    str(part),
                ],
                check=False,
            )
            if code.returncode or not part.read_bytes().startswith(b"%PDF"):
                print("failed", uid, flush=True)
                return
            with pymupdf.open(stream=part.read_bytes(), filetype="pdf") as doc:
                assert len(doc)
            part.rename(output)
    print(uid, output.stat().st_size, flush=True)


if __name__ == "__main__":
    Path("data/course").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                fetch,
                re.findall(
                    r"arxiv.org/pdf/([\d.]+)", Path("Experiment2.md").read_text()
                ),
            )
        )
