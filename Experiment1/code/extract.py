import argparse
import contextlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from prompts import CLEAN_NAMES, build_prompts

# 激活函数不匹配会静默降低精度，直接按报错处理
warnings.filterwarnings("error", message=".*QuickGELU mismatch.*")


def load_infos(data_root):
    root = Path(data_root)
    items = json.loads((root / "experiment_1_infos.json").read_text())
    filenames = [x["filename"] for x in items]
    labels = [x["annotation_cls"] for x in items]
    classes = sorted(set(labels))
    return root / "Experiment1_Image", filenames, classes


def amp_ctx(device):
    if device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def extract_images(model, preprocess, img_dir, filenames, device, batch_size):
    feats = []
    for i in range(0, len(filenames), batch_size):
        batch_imgs = [Image.open(img_dir / f).convert("RGB") for f in filenames[i : i + batch_size]]
        x = torch.stack([preprocess(im) for im in batch_imgs]).to(device)
        with amp_ctx(device):
            f = model.encode_image(x)
        feats.append(F.normalize(f.float(), dim=-1).cpu())
    out = torch.cat(feats, dim=0).numpy()
    assert np.isfinite(out).all()
    return out


@torch.no_grad()
def extract_texts(model, tokenizer, classes, mode, device):
    rows = []
    for cls in classes:
        prompts = build_prompts(cls, mode)
        tokens = tokenizer(prompts).to(device)
        with amp_ctx(device):
            f = model.encode_text(tokens)
        f = F.normalize(f.float(), dim=-1).mean(dim=0)
        rows.append(F.normalize(f, dim=-1).cpu())
    out = torch.stack(rows, dim=0).numpy()
    assert np.isfinite(out).all()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/config.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-dir", default="cache")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    spec = cfg["models"][args.model]
    img_dir, filenames, classes = load_infos(cfg["data_root"])
    assert set(CLEAN_NAMES).issubset(classes)

    save_dir = Path(args.cache_dir) / args.model
    save_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model, _, preprocess = open_clip.create_model_and_transforms(
        spec["arch"], pretrained=spec["pretrained"], device=args.device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(spec["arch"])
    print(f"[{args.model}] loaded {spec['arch']}/{spec['pretrained']} ({time.time() - t0:.1f}s)", flush=True)

    t0 = time.time()
    img_feats = extract_images(model, preprocess, img_dir, filenames, args.device, cfg["batch_size"])
    np.save(save_dir / "image.npy", img_feats)
    print(f"[{args.model}] image {img_feats.shape} ({time.time() - t0:.1f}s)", flush=True)

    for mode in cfg["prompt_modes"]:
        t0 = time.time()
        txt_feats = extract_texts(model, tokenizer, classes, mode, args.device)
        np.save(save_dir / f"text_{mode}.npy", txt_feats)
        print(f"[{args.model}] text_{mode} {txt_feats.shape} ({time.time() - t0:.1f}s)", flush=True)

    meta = {
        "model": args.model,
        "arch": spec["arch"],
        "pretrained": spec["pretrained"],
        "dim": int(img_feats.shape[1]),
        "filenames": filenames,
        "classes": classes,
    }
    (save_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[{args.model}] done", flush=True)


if __name__ == "__main__":
    main()
