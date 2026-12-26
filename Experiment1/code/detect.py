import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def run_one(img_feats, txt_feats, filenames, labels, classes, k_select):
    cls2id = {c: i for i, c in enumerate(classes)}
    y = np.array([cls2id[l] for l in labels], dtype=np.int64)
    idx = np.arange(len(y))

    # 441 x 97 图文余弦相似度矩阵
    sim = img_feats @ txt_feats.T
    own_score = sim[idx, y]

    # 其余 96 类里的最高分和对应类别
    other_sim = sim.copy()
    other_sim[idx, y] = -np.inf
    best_other_id = other_sim.argmax(axis=1)
    best_other_score = other_sim[idx, best_other_id]

    # 可疑度 = 其余类最高分 - 当前标注类分数（越大越可疑）
    margin = best_other_score - own_score
    order = np.argsort(-margin, kind="stable")

    flagged = np.zeros(len(y), dtype=bool)
    flagged[order[:k_select]] = True
    rank = np.empty(len(y), dtype=np.int64)
    rank[order] = np.arange(1, len(y) + 1)

    argmax_id = sim.argmax(axis=1)
    df = pd.DataFrame({
        "filename": filenames,
        "given_label": labels,
        "suspicion_score": margin,
        "rank": rank,
        "flagged": flagged,
        "predicted_true_label": [classes[i] for i in best_other_id],
        "argmax_label": [classes[i] for i in argmax_id],
        "given_sim": own_score,
        "pred_sim": best_other_score,
    })
    return df.sort_values("rank").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/config.yaml")
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    items = json.loads((Path(cfg["data_root"]) / "experiment_1_infos.json").read_text())
    filenames = [x["filename"] for x in items]
    labels = [x["annotation_cls"] for x in items]
    classes = sorted(set(labels))

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    exp_root = out_dir / "experiments"

    for exp_id, spec in cfg["experiments"].items():
        m_dir = cache_dir / spec["model"]
        meta = json.loads((m_dir / "meta.json").read_text())
        assert meta["filenames"] == filenames and meta["classes"] == classes

        img_feats = np.load(m_dir / "image.npy")
        txt_feats = np.load(m_dir / f"text_{spec['prompt']}.npy")
        df = run_one(img_feats, txt_feats, filenames, labels, classes, cfg["k_select"])

        save_dir = exp_root / exp_id
        save_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_dir / "scores.csv", index=False)
        cols = ["filename", "given_label", "predicted_true_label", "suspicion_score"]
        df[df["flagged"]][cols].to_csv(save_dir / "noisy_labels.csv", index=False)
        print(f"[detect] {exp_id:<18} -> {save_dir}", flush=True)

    final_exp = cfg["final_exp"]
    shutil.copy(exp_root / final_exp / "noisy_labels.csv", out_dir / "noisy_labels.csv")
    print(f"[detect] final noisy_labels.csv <- {final_exp}", flush=True)


if __name__ == "__main__":
    main()
