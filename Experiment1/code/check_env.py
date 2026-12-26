import argparse
import importlib.metadata as md
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

REQUIRED = {
    "torch": ("torch", "2.0"),
    "torchvision": ("torchvision", None),
    "open_clip_torch": ("open_clip", "2.24.0"),
    "timm": ("timm", "0.9.0"),
    "transformers": ("transformers", None),
    "sentencepiece": ("sentencepiece", None),
    "huggingface_hub": ("huggingface_hub", None),
    "ftfy": ("ftfy", None),
    "regex": ("regex", None),
    "numpy": ("numpy", None),
    "scikit-learn": ("sklearn", None),
    "pandas": ("pandas", None),
    "tabulate": ("tabulate", None),
    "matplotlib": ("matplotlib", None),
    "pillow": ("PIL", None),
    "pyyaml": ("yaml", None),
}


def ver_tuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def find_missing():
    specs = []
    for pkg, (mod, min_v) in REQUIRED.items():
        if importlib.util.find_spec(mod) is None:
            specs.append(pkg if min_v is None else f"{pkg}>={min_v}")
        elif min_v is not None and ver_tuple(md.version(pkg)) < ver_tuple(min_v):
            specs.append(f"{pkg}>={min_v}")
    return specs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/config.yaml")
    parser.add_argument("--gpus", default="2,3,4,5")
    parser.add_argument("--print-missing", action="store_true")
    args = parser.parse_args()

    missing = find_missing()
    if args.print_missing:
        print(" ".join(m for m in missing if not m.startswith("torch")))
        return

    print(f"python: {sys.version.split()[0]} ({sys.executable})")
    for pkg, (mod, _) in REQUIRED.items():
        v = md.version(pkg) if importlib.util.find_spec(mod) else "MISSING"
        print(f"  {pkg:<16} {v}")
    if missing:
        print(f"\n[FAIL] missing: {' '.join(missing)}")
        sys.exit(1)

    import matplotlib.font_manager as fm
    import open_clip
    import torch
    import yaml

    problems = []
    cfg = yaml.safe_load(Path(args.config).read_text())
    available = set(open_clip.list_pretrained())
    for tag, spec in cfg["models"].items():
        ok = (spec["arch"], spec["pretrained"]) in available
        print(f"  model {tag:<20} {spec['arch']}/{spec['pretrained']}: {'ok' if ok else 'MISSING'}")
        if not ok:
            problems.append(f"model {tag} not found in open_clip")

    fonts = {f.name for f in fm.fontManager.ttflist}
    has_font = "Noto Sans CJK SC" in fonts
    print(f"  font Noto Sans CJK SC: {'ok' if has_font else 'MISSING'}")
    if not has_font:
        problems.append("font Noto Sans CJK SC not found")

    n_img = len([p for p in (Path(cfg["data_root"]) / "Experiment1_Image").iterdir() if not p.name.startswith(".")])
    print(f"  images: {n_img}")
    if n_img != 441:
        problems.append(f"expected 441 images, found {n_img}")

    probe = (
        "import torch; "
        "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "assert torch.cuda.device_count() == 1, f'device_count={torch.cuda.device_count()}'; "
        "x = torch.randn(1024, 1024, device='cuda:0', dtype=torch.float16); "
        "y = (x @ x.T).float(); "
        "assert torch.isfinite(y).all(); "
        "free, total = torch.cuda.mem_get_info(0); "
        "print(f'{torch.cuda.get_device_name(0)}, free {free/2**30:.1f}/{total/2**30:.1f} GiB')"
    )
    for g in [x.strip() for x in args.gpus.split(",") if x.strip()]:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": g, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        r = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"  GPU {g}: {r.stdout.strip()} -> ok")
        else:
            msg = (r.stderr or r.stdout).strip().splitlines()[-1]
            print(f"  GPU {g}: FAIL ({msg})")
            problems.append(f"GPU {g}: {msg}")

    if problems:
        print("\n[FAIL]\n  - " + "\n  - ".join(problems))
        sys.exit(1)
    print("\n[OK] ready")


if __name__ == "__main__":
    main()
