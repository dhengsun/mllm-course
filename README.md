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

# 实验二：papyra 本地多模态科研助手

## 1. 项目简介与核心功能

**papyra** 是面向本地论文（PDF）与图像资料的多模态检索与管理助手。默认在离线 CPU 环境下运行，由单一核心库 `paper.sdk.Library` 统一驱动 **课程 CLI（`main.py`）**、**全屏终端 TUI（`papyra`）**、**本地 Web 工作台（`papyra web`）** 与 **只读 MCP 服务（`main.py mcp`）**。每个工作目录通过 `.papyra-agent/` 独立保存索引、会话与文件操作日志。

![papyra 系统总体架构图](Experiment2/report/architecture.png)

> 完整算法原理、架构设计与评测分析见 [技术与实验报告](Experiment2/report/REPORT.md)；全模块实机操作与 23 张运行截图见 [功能演示文档](Experiment2/report/DEMO.md)。

### 核心功能列表

| 模块 | 核心能力 |
| :--- | :--- |
| **增量文献与图像索引** | 批量导入 PDF 与常见图片格式（JPG/PNG/WebP），自动解析标题、作者、年份、章节结构、物理页码与坐标；基于 SHA-256 内容哈希实现增量复用（未修改文件零重复编码），支持损坏文件隔离与可选扫描页 OCR |
| **跨语言论文语义检索** | 支持中英文跨语言语义检索、全文关键词匹配（BM25）、混合检索与多维过滤（年份、作者、主题、标签、论文 ID），支持 `--files-only` 路径列表与 `--format json` 结构化输出，返回精确物理页码与原文片段 |
| **以文搜图与以图搜图** | 基于跨语言图文对齐模型实现自然语言以文搜图，并支持基于已有图片查找相似图像 |
| **科研图表检索与截图反查** | 自动提取论文图表编号、图注、正文引用上下文、图内文字（PDF 文字层）及图表区域视觉特征，支持文本查图与上传局部截图反查原论文及物理页码 |
| **自动路由与跨模态联合检索** | 自动识别自然语言查询意图（论文 / 图表 / 独立图片）并解析年份区间与 Top-K 数量约束；支持 `/all` 跨模态联合召回 |
| **智能分类与可逆归档** | 支持单篇分类与目录批量整理，可自定义主题与映射描述；提供 `--dry-run` 预览、`move / copy / link` 三种模式、人工主分类/标签覆盖，以及基于操作日志的按批次无损撤销（`undo`） |
| **全屏 TUI 与 Web 工作台** | TUI 支持中英双语、深浅主题、`Shift+Tab` 检索/对话双模式切换、命令面板（`Ctrl+P`）、斜杠补全与多会话标签；Web 工作台提供画廊检索、同页 PDF 原页渲染与证据高亮、批量分类及目录变更对比预览 |
| **证据驱动 Agent 与 MCP 生态** | 接入 DeepSeek（Flash / Pro，支持思考强度调节）后支持多步工具调用、精准图表裁剪查看、`/review` 精读、`/compare` 对比、`/research` 综述与多轮追问；强制校验引用 `evidence_id`、页码与原文摘录，支持一键 `/sources` 原页溯源；另提供 11 个只读 MCP 工具供外部 Agent 调用 |

---

## 2. 环境配置与依赖安装

### 环境要求
- **操作系统**：macOS / Linux / Windows（实测验证环境：macOS arm64，CPU 运行）
- **Python 版本**：Python 3.11–3.13（推荐 Python 3.12）
- **工具与系统依赖**：[uv](https://docs.astral.sh/uv/getting-started/installation/)、支持 FTS5 的 SQLite
- **内存与存储**：建议 8 GB 及以上内存；首次下载核心检索权重约需 1.2 GB 磁盘空间

### 安装步骤（仓库根目录执行）

```bash
# 1. 使用锁文件安装全部依赖（--all-extras 含 OCR、MCP、评测等可选依赖，仅用核心功能可省略）
uv sync --project Experiment2 --locked --python 3.12 --all-extras

# 2. 激活虚拟环境（macOS / Linux）
source Experiment2/.venv/bin/activate
# Windows PowerShell:
# Experiment2\.venv\Scripts\Activate.ps1

# 3. 下载并检查核心本地检索模型（E5 + Chinese-CLIP）
python main.py models prepare --group core
python main.py models status
```

**说明**：
- 模型权重默认缓存在 `~/.papyra/models`（兼容复用旧目录 `Experiment2/cache/models`）；如需自定义目录，在准备模型和运行前设置环境变量 `PAPER_MODELS=/your/model/dir`。
- 可选增强模型：OCR 引擎可通过 `python main.py models prepare --group ocr` 准备；可选重排（Qwen3-Reranker-0.6B）与版面分析（PP-DocLayoutV3）配置见 [算法复现说明](Experiment2/evaluation/search_lab/README.md)。
- 测试数据集不随仓库分发，可直接使用自有 PDF/图片，或按 [Experiment2/Experiment2.md](Experiment2/Experiment2.md) 附录准备 50 篇公开论文与 COCO128 图片。

---

## 3. 详细使用说明

### 3.1 课程评测 CLI（统一入口 `main.py`）

以下命令均在**仓库根目录**执行，通过 `--library` 指定独立索引目录（同一路径即同一个库；若需直接操作 TUI 创建的工作空间，将 `--library` 指向该目录下的 `.papyra-agent` 即可）。

#### 1) 导入论文库与图片库
```bash
library="$PWD/Experiment2/cache/demo-lib"
papers="/absolute/path/to/papers"
images="/absolute/path/to/images"

# 导入论文（--ocr 支持 auto|off|force，默认 auto 仅对扫描页/乱码页启用 OCR）
python main.py --library "$library" index_papers "$papers" --ocr auto

# 导入图片
python main.py --library "$library" index_images "$images"

# 为已入库论文建立图表区域索引（用于图表定位与截图反查）
python main.py --library "$library" figures
```
> 重复执行 `index_papers` / `index_images` 会按内容哈希自动跳过未变化文件，实现秒级增量更新。

#### 2) 语义检索论文、以文搜图与图表检索
```bash
# 中文跨语言语义搜索论文（默认 hybrid 混合检索）
python main.py --library "$library" search_paper "只编码可见图像块再重建" --top-k 3

# 按模式与元数据组合过滤（mode 支持 lexical|dense|hybrid，另支持 --topic / --tag / --paper-id）
python main.py --library "$library" search_paper "attention" --mode lexical --author Vaswani --year 2017

# 不同输出格式（--brief 省略摘录，--files-only 仅输出路径，--format json 返回完整结构化结果）
python main.py --library "$library" search_paper "Transformer" --brief
python main.py --library "$library" search_paper "Transformer" --files-only
python main.py --library "$library" search_paper "Transformer" --format json

# 以文搜图（支持中英文描述）
python main.py --library "$library" search_image "彩色便当盒里有西兰花和水果" --top-k 5
python main.py --library "$library" search_image "a giraffe standing next to trees" --top-k 5

# 检索论文图表（支持 --source figure|table、--mode hybrid|caption|labels|context|vision）
python main.py --library "$library" search_figure "MAE Figure 5 masking ratio" --source figure --top-k 3
```

#### 3) 单篇分类、批量整理与无损撤销
> 建议先加 `--dry-run` 预览目标路径，核对无误后再去掉 `--dry-run` 执行真实归档；支持 `--move`（默认）、`--copy`、`--link` 三种操作方式，以及 `--dest` 自定义目标根目录。

```bash
# 单篇论文分类预览与执行
python main.py --library "$library" add_paper "$papers/2111.06377.pdf" --topics "CV,NLP,RL" --dry-run
python main.py --library "$library" add_paper "$papers/2111.06377.pdf" --topics "CV,NLP,RL"

# 批量整理整个目录（主题可写为 "视觉=computer vision,语言=natural language processing,强化学习"）
python main.py --library "$library" organize_papers "$papers" --topics "CV,NLP,RL" --dry-run
python main.py --library "$library" organize_papers "$papers" --topics "CV,NLP,RL"

# 按批次号无损撤销移动（将 BATCH_ID 替换为上面输出返回的 batch 字段）
python main.py --library "$library" undo BATCH_ID
```

#### 4) 其他实用 CLI 命令与退出码
```bash
python main.py --library "$library" preview "MAE masking ratio"   # 启动本地原页高亮预览服务
python main.py --library "$library" ocr <DOCUMENT_ID> --page 4    # 对指定文档单页补跑 OCR
python main.py --library "$library" mcp                           # 启动 stdio 只读 MCP 服务
python main.py --help && python main.py organize_papers --help    # 查看完整参数帮助
```
- **退出码约定**：`0` 成功、`1` 执行失败、`2` 参数错误、`3` 批处理部分文件失败（已隔离损坏样本）。

---

### 3.2 交互终端 TUI 与 Web 工作台

#### 启动与初始化工作空间
```bash
papyra /absolute/path/to/library        # 打开指定目录（首次启动自动创建 .papyra-agent/ 并提示扫描导入）
papyra . --lang zh                      # 在当前目录以中文界面启动
papyra . --local                        # 纯本地模式（禁用云端 Agent）
papyra web /absolute/path/to/library    # 直接启动该目录的本地 Web 工作台
```
- **双模式切换**：在 TUI 中按 `Shift+Tab` 可在 **「检索模式」**（纯本地毫秒级检索，支持 `/scope` 指定通道）与 **「对话模式」**（DeepSeek Agent 多步工具调用与证据问答）之间切换；任意模式下输入 `/` 触发斜杠命令补全，按 `Ctrl+P` 打开命令面板。

#### TUI 常用检索与浏览命令
```text
/import                                      # 扫描并增量索引当前工作空间的论文与图片
/figures                                     # 构建论文图表区域索引
/auto 2023年之后的前3篇多模态视觉语言模型论文   # 自动意图路由 + 年份与数量解析
/search 只编码可见图像块再重建                 # 论文混合检索
/grep masked autoencoders                    # 全文关键词匹配
/find Transformer                            # 标题/作者/年份元数据查找
/image 彩色便当盒里有西兰花和水果              # 以文搜图
/all MAE                                     # 论文 + 图表 + 图片跨模态联合检索
/figure MAE Figure 5 masking ratio           # 图表混合检索
/figure --mode labels Transformer Encoder    # 按图内文字线索检索图表
/screenshot /absolute/path/to/chart.png      # 局部截图反查原论文与页码
/similar 1                                   # 查找与当前第 1 条结果相似的论文或图片
/filter --year 2021                          # 对当前检索结果二次筛选
/web                                         # 在浏览器打开当前库的 Web 工作台
/preview                                     # 浏览器原页高亮预览当前结果
/export 1 2 --format html                    # 导出离线 HTML / markdown / bibtex / json
```

#### Agent 配置与结构化科研工作流
1. **接入模型**：在 TUI 输入 `/connect` 选择 `DeepSeek` 填入 API Key（macOS 自动写入系统钥匙串，不落入工作区；亦支持环境变量 `DEEPSEEK_API_KEY`）。随后通过 `/model` 选择 `Flash`（支持视觉看图）或 `Pro`，通过 `/thinking` 调节思考强度（`off / low / high / max`）。
2. **阅读与研究命令**（切换至对话模式后使用，普通自然语言直接提问即可）：
```text
请结合本库中 MAE 和 ViT 的原文与图表，说明 MAE 为什么采用 75% 掩码比例？
/review @1                                   # 对当前第 1 篇论文做结构化精读（也支持论文编号如 2111.06377）
/compare @1 @2                               # 按统一维度跨论文对照，明确不可比项
/research 视觉自监督学习中的掩码图像建模        # 基于本地候选文献撰写主题综述
/sources                                     # 在浏览器打开最近回答的全部引用原页并高亮摘录
/save                                        # 将带引用核验的回答保存至 .papyra-agent/notes/
```

| 常用快捷键 / 会话命令 | 功能 |
| :--- | :--- |
| `Shift+Tab` / `Ctrl+P` / `Ctrl+B` | 切换检索与对话模式 / 打开命令面板 / 切换侧边栏 |
| `Ctrl+N` / `Ctrl+C` / `Ctrl+Q` | 新建会话 / 取消当前任务或清空输入 / 退出 |
| `/sessions`、`/workspace`、`/settings` | 恢复历史会话、切换文献库、全局语言与主题设置 |
| `/cost`、`/compact`、`/help` | 查看本会话调用统计、压缩上下文、查看全部命令 |

---

## 4. 技术选型说明

系统默认使用轻量离线模型在 CPU 运行，可选组件按需启用，完整算法原理、模型对比与参考文献见 [技术与实验报告](Experiment2/report/REPORT.md)。

| 层次 | 选型方案 | 作用与选型理由 |
| :--- | :--- | :--- |
| **运行环境与打包** | Python 3.12 + `uv`（`pyproject.toml` / `uv.lock`） | CLI、SDK、TUI、Web 与 MCP 共用 `paper` 内核包，锁文件确保依赖可复现 |
| **文档与图像解析** | PyMuPDF (`fitz`) + Pillow | 高速抽取 PDF 文本块、物理页码、边界框坐标，生成缩略图并按页/区域实时渲染 |
| **存储与全文索引** | SQLite + FTS5 (BM25) + NumPy | 零外部数据库进程，单文件统一管理文档元数据、分块向量、路径映射、归档事务日志与会话记录 |
| **文本嵌入模型** | `intfloat/multilingual-e5-small`（384 维） | 轻量高效、原生支持中英文跨语言检索，兼顾论文语义搜索、查询路由与零样本主题分类 |
| **图文嵌入模型** | `OFA-Sys/chinese-clip-vit-base-patch16`（512 维） | 针对中文描述优化的图文对齐模型，同时支撑以文搜图、相似图片与图表区域截图反查 |
| **检索融合与排序** | 混合召回 + 倒数排名融合（RRF）+ 轻量重排 | 融合全文 BM25、摘要向量、正文分块向量及图注/上下文/图内文字多路信号，不同模态按排名轮询融合避免分数不可比 |
| **交互界面** | Textual + Rich（TUI）；Python `ThreadingHTTPServer` + 原生前端（Web） | TUI 提供低延迟全屏体验；Web 仅监听 `127.0.0.1` 并使用随机能力令牌隔离标签页，专注浏览、预览与整理 |
| **多模态 Agent 与协议** | Pydantic AI + DeepSeek API + FastMCP (`stdio`) | 8 个内置工具自主规划（含 `view_image(figure_id)` 精准裁剪看图）+ 严格引用核验（`evidence_id`/页码/归一化原文匹配）；MCP 仅暴露 11 个只读工具保障安全边界 |
| **可选增强组件** | RapidOCR (`PP-OCRv4`)、Qwen3-Reranker-0.6B、PP-DocLayoutV3 | 按需启用扫描页 OCR、Top-5 神经重排与科研图表版面精定位，不增加默认离线部署负担 |

- **扩展配置参考**：Python SDK 入口为 `paper.sdk.Library`；MCP 客户端配置见 [Experiment2/mcp.example.json](Experiment2/mcp.example.json)；自定义 OpenAI 兼容端点配置见 [Experiment2/agent.example.yaml](Experiment2/agent.example.yaml) 与 [Experiment2/api.example.json](Experiment2/api.example.json)。

---

## 5. 目录结构

```text
mllm-course/
├── main.py                           # 课程统一评测入口（转发至 Experiment2 CLI）
├── Experiment1/                      # 实验一
└── Experiment2/
    ├── pyproject.toml / uv.lock      # 包定义与锁定依赖
    ├── code/paper/
    │   ├── cli.py / sdk.py           # CLI 与统一文献库 SDK
    │   ├── documents.py / store.py   # PDF/图片解析、哈希增量存储与 SQLite FTS5
    │   ├── models.py / ocr.py        # 检索模型编码与可选 OCR
    │   ├── search.py / retrieval.py / ranking.py / reranker.py
    │   │                             # 混合检索、查询路由、融合与重排
    │   ├── figures.py / regions.py / region_index.py
    │   │                             # 图表抽取、版面区域与截图反查
    │   ├── planner.py / grounding.py / workflows.py / provider.py
    │   │                             # 多步 Agent、引用核验与模型接入
    │   ├── archive.py / catalog.py   # 智能分类、可逆归档与工作空间目录管理
    │   ├── tui.py / tui_controls.py / presentation.py
    │   │                             # 全屏终端界面与输出渲染
    │   ├── workbench.py / workbench.html / web.py
    │   │                             # 本地 Web 工作台与原页高亮预览
    │   ├── mcp_server.py             # 只读 MCP stdio 服务
    │   └── templates/                # ask / review / compare / research 模板
    ├── evaluation/                   # 评测脚本、固定题集与复现说明
    ├── results/                      # 脱敏评测指标与逐题输出
    └── report/                       # 评测报告、演示文档与运行截图
```

> 数据集（`data/`）、本地索引缓存（`cache/`）、测试演示目录（`demo/`）、运行日志（`logs/`）、虚拟环境（`.venv/`）与本地规范文件均已通过 `.gitignore` 忽略，不随仓库提交。

---

## 6. 评测结果与演示文档

在 50 篇课程论文与 128 张 COCO128 图片上的主要实测指标（macOS arm64、CPU、Python 3.12）：
- **论文检索**：中文回归 H 组 Top-1 达 **9/12**，验证 V 组 Top-1 **8/12**、Top-5 **11/12**；启用可选 Qwen3 重排后 P 组达 **32/36**、H 组 **12/12**。
- **图表与截图反查**：10 张图表截图区域反查 Top-1 由整页 **1/10** 提升至 **10/10**；45 篇论文扰动截图反查 Top-1 **39/45**、Top-5 **45/45**；图内文字检索 Top-1 **6/7**。
- **以文搜图与分类**：图片回归 Top-1 **13/16**、Top-5 **15/16**；56 类物体提示集成 Top-5 **51/56**；论文零样本分类 **31/40**（Macro-F1 **0.7653**）。

完整技术细节与演示见以下独立文档：
- **技术与实验报告**：[Experiment2/report/REPORT.md](Experiment2/report/REPORT.md)
- **功能演示与运行截图**：[Experiment2/report/DEMO.md](Experiment2/report/DEMO.md)
