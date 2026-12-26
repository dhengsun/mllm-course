import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.metrics import precision_recall_curve

from evaluate import build_ground_truth

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def short_name(label):
    return label.split(",")[0]


def plot_exp_comparison(metrics_df, save_path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(metrics_df))
    w = 0.35
    b1 = ax.bar(x - w / 2, metrics_df["recall"], w, label="检测 Recall@50")
    b2 = ax.bar(x + w / 2, metrics_df["corr_acc"], w, label="纠错准确率")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, metrics_df["exp_id"], rotation=30, ha="right")
    ax.set_ylim(0.85, 1.03)
    ax.set_ylabel("准确率")
    ax.set_title("各单模型实验：噪声检测与纠错准确率对比")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_zero_shot_heatmap(zs_df, save_path):
    data = zs_df.set_index("model")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    im = ax.imshow(data.to_numpy(), cmap="viridis", aspect="auto", vmin=0.92, vmax=1.0)
    ax.set_xticks(range(data.shape[1]), data.columns, rotation=20, ha="right")
    ax.set_yticks(range(data.shape[0]), data.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data.iat[i, j]
            color = "black" if val > 0.975 else "white"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=color, fontsize=9)
    ax.set_title("零样本 Top-1 准确率（5 个模型 × 5 种文本配置）")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_score_dist_pr(scores_df, is_noisy, k_select, title_prefix, save_path):
    s = scores_df["suspicion_score"].to_numpy()
    thr = np.sort(s)[::-1][k_select - 1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(s.min(), s.max(), 36)
    axes[0].hist(s[~is_noisy], bins=bins, alpha=0.65, label="标注正确 (391)")
    axes[0].hist(s[is_noisy], bins=bins, alpha=0.75, label="标注错误 (50)")
    axes[0].axvline(thr, color="black", ls="--", label=f"Top-{k_select} 阈值 ({thr:.3f})")
    axes[0].set_xlabel("可疑度分数（其余类最高分 − 原标注分）")
    axes[0].set_ylabel("样本数")
    axes[0].set_title(f"{title_prefix} 可疑度分布")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    p, r, _ = precision_recall_curve(is_noisy, s)
    axes[1].plot(r, p, lw=2)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"{title_prefix} PR 曲线")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_error_cases(cfg, out_dir, img_dir, truth_map, save_path):
    """汇总 5 个单模型（clean_t80）中所有纠错失败的案例。"""
    cases = []
    for exp_id, spec in cfg["experiments"].items():
        if spec["prompt"] != "clean_t80":
            continue
        df = pd.read_csv(out_dir / "experiments" / exp_id / "noisy_labels.csv")
        for _, r in df.iterrows():
            gt = truth_map[r["filename"]]
            if r["predicted_true_label"] != gt:
                cases.append((spec["model"], r["filename"], r["given_label"], r["predicted_true_label"], gt))

    if not cases:
        return
    ncol = min(len(cases), 4)
    nrow = int(np.ceil(len(cases) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 4.0 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (model, fname, given, pred, gt) in zip(axes.flat, cases):
        ax.imshow(Image.open(img_dir / fname).convert("RGB"))
        ax.set_title(
            f"模型: {model}\n原标: {short_name(given)}\n误判: {short_name(pred)}\n真值: {short_name(gt)}",
            fontsize=8.5,
        )
    fig.suptitle("各单模型（clean_t80）纠错失败案例", fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/config.yaml")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(cfg["data_root"])
    items = json.loads((root / "experiment_1_infos.json").read_text())
    filenames = [x["filename"] for x in items]
    labels = [x["annotation_cls"] for x in items]
    classes = sorted(set(labels))
    cls2id = {c: i for i, c in enumerate(classes)}
    y_given = np.array([cls2id[l] for l in labels], dtype=np.int64)
    y_true = build_ground_truth(filenames, labels, classes)
    truth_map = {f: classes[t] for f, t in zip(filenames, y_true)}

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "summary" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.read_csv(out_dir / "summary" / "metrics_table.csv")
    zs_df = pd.read_csv(out_dir / "summary" / "zero_shot_accuracy.csv")

    plot_exp_comparison(metrics_df, fig_dir / "exp_comparison.png")
    plot_zero_shot_heatmap(zs_df, fig_dir / "zero_shot_heatmap.png")

    final_exp = cfg["final_exp"]
    scores_df = pd.read_csv(out_dir / "experiments" / final_exp / "scores.csv")
    scores_df = scores_df.set_index("filename").loc[filenames].reset_index()
    plot_score_dist_pr(scores_df, y_given != y_true, cfg["k_select"], final_exp, fig_dir / "final_score_dist_pr.png")
    plot_error_cases(cfg, out_dir, root / "Experiment1_Image", truth_map, fig_dir / "error_cases.png")
    print(f"[plot] figures -> {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
