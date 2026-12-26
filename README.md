# 实验一：基于预训练多模态模型的噪声标签检测与纠错

## 任务简介

针对包含 **441 张图像 / 97 个类别（含 50 张错标图像）** 的数据集，在**完全不微调模型（Training-free）**且**不做多模型集成**的前提下，利用预训练图文对齐模型计算 `441 × 97` 余弦相似度矩阵，基于无超参数的 Signed Margin 可疑度分数：

$$m_i = \max_{c \ne y_i} S_{i,c} - S_{i,y_i}$$

按降序选取 Top-50 作为检出的噪声标签，并取其余类别中最高分者 $\hat{y}_i = \arg\max_{c \ne y_i} S_{i,c}$ 作为纠错结果。

- **完整实验报告**：[Experiment1/report/report.md](Experiment1/report/report.md)
- **最终提交结果**：[Experiment1/results/noisy_labels.csv](Experiment1/results/noisy_labels.csv)（基于单模型 `siglip_so400m_384` + `clean_t80`）

## 目录结构

```text
Experiment1/
├── code/                   # 特征提取、检测、评测、可视化代码与配置
│   ├── config.yaml         # 模型列表与 9 组对照实验配置
│   ├── prompts.py          # 5 种提示词构造与 80 模板消歧词表
│   ├── extract.py          # 图像/文本特征提取与缓存
│   ├── detect.py           # 相似度矩阵计算、Top-50 检出与纠错
│   ├── evaluate.py         # 指标评测（仅此脚本读取文件名前缀真值）
│   ├── plot.py             # 实验结果可视化
│   └── check_env.py        # 环境依赖与 GPU 自检
├── results/
│   ├── noisy_labels.csv    # 最终清洗结果（50/50 检出 + 50/50 纠错）
│   ├── experiments/        # 各单模型对照实验原始输出
│   └── summary/            # 指标汇总表与可视化图表
├── report/
│   └── report.md           # 完整实验报告
├── requirements.txt        # Python 依赖（不含 torch）
└── run.sh                  # 云端一键运行脚本
```

> 注：数据集 `Experiment1/data/`、特征缓存 `Experiment1/cache/`、运行日志 `Experiment1/logs/` 等本地大文件已通过 `.gitignore` 忽略，复现时将原始数据放回 `Experiment1/data/` 即可。

## 实验设计与核心结果

实验分为两组对照（共 9 组单模型实验）：
1. **文本提示词消融**（固定 `CLIP ViT-B/32`）：`raw_single` / `first_single` / `syn_single` / `syn_t80` / `clean_t80`
2. **5 个预训练单模型横向对比**（统一 `clean_t80`）：`CLIP B/32`、`CLIP L/14@336`、`SigLIP SO400M@384`、`EVA02-L/14@336`、`DFN5B-H/14@378`

| 实验编号 | 模型 | 文本配置 | P/R@50 | AUROC / AP | 纠错准确率 | 清洗后准确率 | 安全间隔 (Gap) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `b32_raw` | `clip_b32` | `raw_single` | 1.000 | 1.000 | 0.980 (49/50) | 0.998 | 0.0965 |
| `b32_first` | `clip_b32` | `first_single` | 1.000 | 1.000 | 0.940 (47/50) | 0.993 | 0.0123 |
| `b32_syn` | `clip_b32` | `syn_single` | 1.000 | 1.000 | 0.940 (47/50) | 0.993 | 0.0551 |
| `b32_syn_t80` | `clip_b32` | `syn_t80` | 1.000 | 1.000 | 0.920 (46/50) | 0.991 | 0.0572 |
| `b32_clean_t80` | `clip_b32` | `clean_t80` | 1.000 | 1.000 | 0.960 (48/50) | 0.995 | 0.0626 |
| `l14_clean_t80` | `clip_l14_336` | `clean_t80` | 1.000 | 1.000 | 0.980 (49/50) | 0.998 | 0.1024 |
| **`siglip_clean_t80`** | **`siglip_so400m_384`** | **`clean_t80`** | **1.000** | **1.000** | **1.000 (50/50)** | **1.000** | **0.0713** |
| `eva02_clean_t80` | `eva02_l14_336` | `clean_t80` | 1.000 | 1.000 | 0.980 (49/50) | 0.998 | 0.0771 |
| `dfn5b_clean_t80` | `dfn5b_h14_378` | `clean_t80` | 1.000 | 1.000 | 0.980 (49/50) | 0.998 | 0.1418 |

- **核心结论**：全部 9 组实验均实现 50/50 噪声检出；**`siglip_so400m_384`（`clean_t80`）** 为唯一实现 **50/50 检测 + 50/50 纠错全对** 的单模型，将全数据集标注准确率由 88.7%（391/441）恢复至 **100%（441/441）**。

![各单模型实验检测与纠错准确率对比](Experiment1/results/summary/figures/exp_comparison.png)

![siglip_clean_t80 可疑度分布与 PR 曲线](Experiment1/results/summary/figures/final_score_dist_pr.png)

## 复现方式

```bash
cd Experiment1
bash run.sh check          # 环境依赖与 GPU 自检（默认 GPU 2,3,4,5）
bash run.sh install        # 安装缺失依赖（不动 torch）
FORCE=1 bash run.sh        # 在 tmux 会话 exp1 中重新完整推理
bash run.sh analyze        # 特征已缓存时，仅重跑检测/评测/画图
```

---

# 实验二

> 待完成。
