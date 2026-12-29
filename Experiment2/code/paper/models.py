"""Pinned, local-only inference. Only prepare() accesses the network."""

from .control import checkpoint
import os
import sys
from functools import lru_cache
from pathlib import Path

from .profile import home

legacy = Path(__file__).resolve().parents[2] / "cache/models"
ROOT = Path(
    os.environ.get(
        "PAPER_MODELS", legacy if (legacy / "text").exists() else home() / "models"
    )
)
SPECS = {
    "text": (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "model.safetensors config.json tokenizer.json special_tokens_map.json tokenizer_config.json sentencepiece.bpe.model",
        384,
    ),
    "vision": (
        "OFA-Sys/chinese-clip-vit-base-patch16",
        "36e679e65c2a2fead755ae21162091293ad37834",
        "pytorch_model.bin config.json preprocessor_config.json vocab.txt",
        512,
    ),
}


ALTERNATIVES = {
    "minilm": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt",
        384,
    ),
    "clip": (
        "openai/clip-vit-base-patch32",
        "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "pytorch_model.bin config.json preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json",
        512,
    ),
}
BACKENDS = {
    "text": os.getenv("PAPER_TEXT", "text"),
    "vision": os.getenv("PAPER_VISION", "vision"),
}
for kind, alt in BACKENDS.items():
    if alt != kind:
        if (kind, alt) not in [("text", "minilm"), ("vision", "clip")]:
            raise ValueError("未知编码器")
        SPECS[kind] = ALTERNATIVES[alt]


def folder_for(k):
    return ROOT / k if BACKENDS[k] == k else ROOT.parent / "alternatives" / BACKENDS[k]


def version(kind):
    name, rev, _, dim = SPECS[kind]
    return f"{name}@{rev}:fp32:{dim}:l2:v1"


def status():
    return {
        k: {
            "version": version(k),
            "path": str(folder_for(k)),
            "missing": [f for f in files.split() if not (folder_for(k) / f).is_file()],
        }
        for k, (_, _, files, _) in SPECS.items()
    }


def prepare():
    import requests

    from .documents import digest

    checksums = {
        "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
        "pytorch_model.bin": "7b7b583c210c867410bc6bdb8a55fe14eec62999e0a9ea31ff222dc501f9cfbe",
    }
    print("Hugging Face · 约 1 GB", status(), file=sys.stderr)
    for k, item in status().items():
        repo, rev, *_ = SPECS[k]
        folder = folder_for(k)
        folder.mkdir(parents=True, exist_ok=True)
        for f in item["missing"]:
            out = folder / f
            tmp = folder / (f + ".part")
            with requests.get(
                f"https://huggingface.co/{repo}/resolve/{rev}/{f}",
                stream=True,
                timeout=120,
            ) as res:
                res.raise_for_status()
                with tmp.open("wb") as dst:
                    for chunk in res.iter_content(1024**2):
                        dst.write(chunk)
            if BACKENDS[k] == k and f in checksums and digest(tmp) != checksums[f]:
                raise ValueError(f"模型校验失败 {f}")
            tmp.replace(out)
    return status()


@lru_cache(maxsize=2)
def load(kind):
    if status()[kind]["missing"]:
        raise RuntimeError(
            f"缺少 {kind} 模型，请执行 python main.py models prepare --group core"
        )
    import torch
    from transformers import (
        AutoModel,
        AutoTokenizer,
        BertTokenizer,
        ChineseCLIPImageProcessor,
    )

    torch.set_num_threads(min(4, torch.get_num_threads()))
    path = folder_for(kind)
    if os.getenv("PAPYRA_VERBOSE") == "1":
        print("Loading", version(kind), file=sys.stderr)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval()
    if kind == "text":
        return model, AutoTokenizer.from_pretrained(path, local_files_only=True), None
    if BACKENDS[kind] == "clip":
        from transformers import CLIPImageProcessor

        return (
            model,
            AutoTokenizer.from_pretrained(path, local_files_only=True),
            CLIPImageProcessor.from_pretrained(path, local_files_only=True),
        )
    return (
        model,
        BertTokenizer(vocab_file=str(path / "vocab.txt")),
        ChineseCLIPImageProcessor.from_pretrained(path, local_files_only=True),
    )


def encode(values, mode="passage"):
    kind = "text" if mode in ("passage", "query") else "vision"
    model, tok, processor = load(kind)
    import torch

    rows = []
    with torch.inference_mode():
        for start in range(0, len(values), 12):
            checkpoint()
            batch = values[start : start + 12]
            if mode == "image":
                features = model.get_image_features(
                    **processor(images=batch, return_tensors="pt")
                )
            elif mode == "caption":
                inputs = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=52,
                    return_tensors="pt",
                )
                # Match ChineseCLIPModel.forward: this checkpoint has no text pooler.
                features = (
                    model.get_text_features(**inputs)
                    if BACKENDS[kind] == "clip"
                    else model.text_projection(
                        model.text_model(**inputs).last_hidden_state[:, 0]
                    )
                )
            else:
                inputs = tok(
                    batch
                    if BACKENDS[kind] == "minilm"
                    else [mode + ": " + v for v in batch],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                states = model(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1)
                features = (states * mask).sum(1) / mask.sum(1)
            assert (
                features.shape[1] == SPECS[kind][3] and torch.isfinite(features).all()
            )
            rows.append(torch.nn.functional.normalize(features).numpy())
    import numpy as np

    return np.concatenate(rows)
