"""Explicit optional weights only. Never download during a search."""

import argparse
from pathlib import Path
import requests
from paper import models
from paper.documents import digest

CACHE = Path("cache/search_lab")
LAYOUT = (
    "PaddlePaddle/PP-DocLayoutV3_onnx/resolve/46bbdf188bb0a772c08aed74882ce7e51a8f1ea6"
)
RANKER = "Qwen/Qwen3-Reranker-0.6B/resolve/e61197ed45024b0ed8a2d74b80b4d909f1255473"
FILES = {
    "config.json": "d479c427a9ca5295218063d4f9aca4f297ab4ac27487cca7af42c84643d51ef0",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "model.safetensors": "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b",
}
SHA = "45bf71750b00739a41fc209f132eb104a4d6b5bb29483c9078164d8b87cf28ba"


def fetch(remote, path, sha):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_suffix(path.suffix + ".partial")
        with requests.get(
            "https://huggingface.co/" + remote, timeout=180, stream=True
        ) as response:
            response.raise_for_status()
            with part.open("wb") as f:
                for block in response.iter_content(1024 * 1024):
                    f.write(block)
        if digest(part) != sha:
            raise ValueError(f"Checksum mismatch: {part}")
        part.replace(path)
    if digest(path) != sha:
        raise ValueError(f"Checksum mismatch: {path}")
    print(path, sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=["layout", "reranker"])
    parser.add_argument(
        "--enable",
        action="store_true",
        help="Enable the optional layout detector for Web UI",
    )
    args = parser.parse_args()
    if args.target == "layout":
        path = CACHE / "layout.onnx"
        fetch(LAYOUT + "/inference.onnx", path, SHA)
        if args.enable:
            import shutil

            dest = models.ROOT / "layout.onnx"
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.exists():
                shutil.copyfile(path, dest)
            if digest(dest) != SHA:
                raise ValueError(f"Unexpected layout model at {dest}")
    else:
        for name, sha in FILES.items():
            fetch(RANKER + "/" + name, CACHE / "qwen" / name, sha)
