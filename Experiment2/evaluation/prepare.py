"""Optional baselines only. Never called by the core installer."""

import subprocess
from concurrent.futures import ThreadPoolExecutor

from paper.models import ALTERNATIVES, ROOT


def download(args):
    url, path = args
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", url, "-o", str(tmp)], check=True
        )
        tmp.rename(path)


if __name__ == "__main__":
    todo = []
    for key, (repo, rev, files, _) in ALTERNATIVES.items():
        for f in files.split():
            todo.append(
                (
                    f"https://huggingface.co/{repo}/resolve/{rev}/{f}",
                    ROOT.parent / "alternatives" / key / f,
                )
            )
    for lang in ["eng", "chi_sim"]:
        f = lang + ".traineddata"
        todo.append(
            (
                "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/"
                + f,
                ROOT.parent / "alternatives/tess" / f,
            )
        )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, todo))
