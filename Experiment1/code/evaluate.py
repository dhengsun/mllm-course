import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score


def build_ground_truth(filenames, labels, classes):
    """仅用于评测：按文件名 WordNet ID 前缀多数投票恢复真实标签。"""
    wnids = [f.split("_")[0] for f in filenames]
    votes = defaultdict(Counter)
    for w, l in zip(wnids, labels):
        votes[w][l] += 1

    wnid2cls = {}
    for w, cnt in votes.items():
        top_cls, top_n = cnt.most_common(1)[0]
        if len(cnt) > 1:
            assert cnt.most_common(2)[1][1] < top_n, f"tie for {w}"
        wnid2cls[w] = top_cls

    cls2id = {c: i for i, c in enumerate(classes)}
    return np.array([cls2id[wnid2cls[w]] for w in wnids], dtype=np.int64)


def eval_experiment(df, filenames, y_given, y_true, classes):
    df = df.set_index("filename").loc[filenames]
    cls2id = {c: i for i, c in enumerate(classes)}

    is_noisy = y_given != y_true
    flagged = df["flagged"].to_numpy()
    pred = np.array([cls2id[c] for c in df["predicted_true_label"]])
    tp = flagged & is_noisy
    cleaned = np.where(flagged, pred, y_given)

    return {
        "tp": int(tp.sum()),
        "precision": float(tp.sum() / flagged.sum()),
        "recall": float(tp.sum() / is_noisy.sum()),
        "auroc": float(roc_auc_score(is_noisy, df["suspicion_score"])),
        "ap": float(average_precision_score(is_noisy, df["suspicion_score"])),
        "corr_acc": float((pred[tp] == y_true[tp]).mean()),
        "label_acc_after": float((cleaned == y_true).mean()),
    }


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
    cls2id = {c: i for i, c in enumerate(classes)}
    y_given = np.array([cls2id[l] for l in labels], dtype=np.int64)
    y_true = build_ground_truth(filenames, labels, classes)
    assert int((y_given != y_true).sum()) == cfg["k_select"]

    out_dir = Path(args.out_dir)
    summary_dir = out_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for exp_id, spec in cfg["experiments"].items():
        df = pd.read_csv(out_dir / "experiments" / exp_id / "scores.csv")
        m = eval_experiment(df, filenames, y_given, y_true, classes)
        rows.append({"exp_id": exp_id, "model": spec["model"], "prompt": spec["prompt"], **m})

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(summary_dir / "metrics_table.csv", index=False)

    # 零样本 top-1 准确率矩阵（模型 x 文本写法）
    cache_dir = Path(args.cache_dir)
    zs_rows = []
    for m in cfg["models"]:
        img = np.load(cache_dir / m / "image.npy")
        row = {"model": m}
        for mode in cfg["prompt_modes"]:
            txt = np.load(cache_dir / m / f"text_{mode}.npy")
            row[mode] = float(((img @ txt.T).argmax(axis=1) == y_true).mean())
        zs_rows.append(row)
    zs_df = pd.DataFrame(zs_rows)
    zs_df.to_csv(summary_dir / "zero_shot_accuracy.csv", index=False)

    # 最终提交结果的逐条核对表
    truth_map = {f: classes[t] for f, t in zip(filenames, y_true)}
    final_df = pd.read_csv(out_dir / "noisy_labels.csv")
    final_df["true_label"] = final_df["filename"].map(truth_map)
    final_df["is_noisy"] = final_df["given_label"] != final_df["true_label"]
    final_df["correction_ok"] = final_df["predicted_true_label"] == final_df["true_label"]
    final_df.to_csv(summary_dir / "final_vs_truth.csv", index=False)

    # 汇总 markdown
    show_cols = ["exp_id", "precision", "recall", "auroc", "ap", "corr_acc", "label_acc_after"]
    md = [
        "# 实验结果汇总",
        "",
        f"最终提交模型：`{cfg['final_exp']}`",
        "",
        metrics_df[show_cols].to_markdown(index=False, floatfmt=".3f"),
        "",
        "## 零样本 Top-1 准确率（模型 × 文本配置）",
        "",
        zs_df.to_markdown(index=False, floatfmt=".3f"),
        "",
    ]
    (summary_dir / "summary.md").write_text("\n".join(md))

    print(metrics_df[show_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
    print(zs_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
