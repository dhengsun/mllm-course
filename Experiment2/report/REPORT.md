# papyra：本地多模态科研文献与图像检索助手技术报告

## 1. 系统概述与总体架构

**papyra** 是一个面向本地科研文献（PDF）与图像资料的多模态检索与管理引擎。系统以离线 CPU 运行为默认形态，采用单一核心库 `paper.sdk.Library` 统一驱动四种交互入口：课程评测 CLI（`main.py`）、全屏终端 TUI（Textual）、本地 Web 工作台以及只读 MCP 服务。每个工作目录通过 `.papyra-agent/` 维护独立的索引库、会话记录与文件操作日志，实现多文献库隔离。

![papyra 系统总体架构图](architecture.png)

系统按数据流向划分为四个核心阶段：
1. **多模态解析与增量入库**：基于 PyMuPDF 与 Pillow 抽取文本块、物理页码、坐标框（`bbox`）及图像缩略图，按需调用 RapidOCR 与版面定位；所有文件以 SHA-256 内容哈希寻址，未变更文件零重复编码。
2. **双编码器表示与单文件存储**：使用 `multilingual-e5-small` [1] 编码文本，使用 `chinese-clip-vit-base-patch16` [2] 编码图像与论文图表区域；全部元数据、BM25 倒排索引 [5]、FP32 向量与事务日志统一存于单个 `SQLite + FTS5` 文件。
3. **多路混合检索与重排**：查询解析器自动提取年份/数量约束并判别检索模态，并行召回论文、图表与独立图片，经倒数排名融合（RRF）[6] 与两阶段重排输出精准文档与物理页码证据。
4. **证据驱动 Agent 与可逆归档**：基于 Pydantic AI 接入 DeepSeek 模型，提供 8 个内置工具（含图表精准裁剪查看）与严格原文引用核验；同时支持零样本主题分类、`dry-run` 预演与基于哈希日志的批次无损撤销。

---

## 2. 技术选型与模型配置

所有核心本地权重均在 [models.py](../code/paper/models.py) 中锁定 Hugging Face Commit SHA 与文件校验和，离线加载，不依赖外部数据库服务。

| 模块 | 默认选型 | 关键规格 / 对照与可选扩展 | 选型依据 |
| :--- | :--- | :--- | :--- |
| **文本嵌入** | `intfloat/multilingual-e5-small` [1] | 384 维，FP32，L2 归一化；对照：`all-MiniLM-L6-v2` [4] | 支持中英跨语言语义检索，采用 `query:` / `passage:` 非对称前缀，CPU 推理快且中文语义表达显著优于偏重英文的 MiniLM |
| **图文嵌入** | `OFA-Sys/chinese-clip-vit-base-patch16` [2] | 512 维，FP32，L2 归一化；对照：`openai/clip-vit-base-patch32` [3] | 针对中文描述预训练，ViT-B/16 较 ViT-B/32 提供更细粒度空间特征，兼顾以文搜图、相似图检索与图表截图反查 |
| **存储与全文索引** | SQLite + FTS5 (BM25 [5]) + NumPy | 单文件 `paper.sqlite` + 图表缓存 `.npz` | 零外部进程、原生支持事务与全文检索，向量矩阵直接由 NumPy 批量计算内积，中小规模个人文献库（百至千篇级）延迟在百毫秒内 |
| **解析与可选 OCR** | PyMuPDF (`fitz`) + Pillow | 可选：RapidOCR (`PP-OCRv4` [8]) | PyMuPDF 提供精确物理页码、文本块坐标与原页/裁剪渲染；`--ocr auto` 仅对扫描页或稀疏乱码页触发 OCR，控制建库开销 |
| **图表定位与精排** | 原生像素投影定位 + 轻量重排 | 可选：`PP-DocLayoutV3` [8]、`Qwen3-Reranker-0.6B` [7] | 默认方案兼顾精度与 CPU 延迟（~276 ms）；高精度场景可通过配置按需启用版面检测与神经重排 |
| **Agent 与协议** | Pydantic AI + DeepSeek (`Flash`/`Pro`) + FastMCP [9] | 8 个内置工具；11 个只读 stdio MCP 工具 | Pydantic AI 提供强类型结构化输出与校验重试机制；DeepSeek Flash 原生支持视觉输入；MCP 严格限制只读权限，保证外部客户端安全接入 |

---

## 3. 核心算法原理与实现

### 3.1 内容寻址与增量索引
入库流程对每个文件计算 SHA-256 作为全局唯一标识（`document_id` / `image_id`），并与当前编码器版本签名 `name@rev:fp32:dim:l2:v1` 绑定。重跑索引时若哈希与版本签名均未变化，则跳过编码并仅同步路径表 `paths`；若编码器发生切换，系统拒绝跨版本向量检索并提示重建。

PDF 解析按物理页（首页为 1）提取文本块，并按 E5 tokenizer 上限（512 tokens）切分为证据块 `evidence_id = "<doc_id>:<chunk_idx>"`，记录 `page`、`section` 与 `bbox`；同时单独对“标题 + 摘要”编码存入 `summaries` 表，供文档级摘要召回使用。

### 3.2 查询解析与意图路由
输入自然语言查询 $q$ 后，`retrieval.plan()` 按以下顺序完成结构化解析与路由：
1. **显式约束提取**：正则解析中文或英文数量表达（如 `前3篇`、`top 5`）与年份区间（如 `2021年之后`、`2022-2025年`），转换为 `limit` 与 `year_min / year_max` 过滤器。
2. **规则与双类原型混合路由**：若包含显式模态词（如“架构图/Figure/Table”→ `figure`、“论文/文献”→ `search`、“照片”→ `image`）则直接路由；否则计算 $q$ 与 5 条学术论文种子及 5 条自然场景照片种子均值原型的余弦相似度，当场景相似度高出论文相似度超过 `0.01` 时路由至 `image`，否则为 `search`。
3. **图表双通道补召回**：当主路由为 `search` 且查询包含“架构、流程、消融、曲线、对比”等词汇时，自动追加 `figure` 通道，解决未显式写出图号的图表查询漏检问题。跨模态联合检索（`/all`）分别召回三个通道后按通道轮流交错输出，避免跨向量空间直接比较原始余弦分。

### 3.3 论文三路混合召回与两阶段重排
论文检索并行执行词法、摘要与正文三路召回。针对中英混合场景，通过术语词典对查询做中英扩展 $q_{\text{exp}}$，构造加权密集查询向量：

$$\mathbf{v}_q = 0.45 \cdot \mathbf{e}(q) + 0.55 \cdot \mathbf{e}(q_{\text{exp}})$$

- **词法通道（`lexical`）**：SQLite FTS5 BM25，英文按词切分，中文按相邻双字（bigram）切分。
- **摘要通道（`abstract`）**：查询向量与 `summaries` 表摘要向量计算余弦相似度。
- **正文通道（`body`）**：批量计算正文分块内积，同时过滤长度过短、缺少句末标点或字母占比低于 65% 的噪声块（如孤立表格单元格或公式碎片），仅对纯短文档保留最佳兜底块。

排序阶段采用**文献级与证据级解耦 + 两阶段重排**：
1. **第一阶段（通道加权 RRF 融合）**：对各通道去重后的文档名次 $r$ 累加分数：
   $$c(r, \text{ch}, q) = \begin{cases} \dfrac{0.3}{60 + r}, & \text{ch}=\text{abstract 且 } q \text{ 含实验/消融/表格词} \\[6pt] \dfrac{11}{61(10 + r)}, & \text{其他情况} \end{cases}$$
   页内证据排序独立保留关键词 BM25 优先级，避免文档级融合淹没具体证据页。
2. **第二阶段（Top-5 重排）**：锁定精确标题或文档 ID 优先，仅在前 5 名候选内调整顺序以保持 Top-5 召回不变：
   - **默认轻量重排**：按 $S(d) = \sum_{k} \frac{w_k}{3 + r_k}$ 融合，其中中文非实验问句设 $w_{\text{lexical}} = 0.4$，实验/消融/表格类查询设 $w_{\text{abstract}} = 0.2$，其余权重为 $1.0$。
   - **可选神经重排（Qwen3-Reranker-0.6B [7]）**：将前 5 候选的标题与至多两段命中片段构造为判别输入，以首步输出 `logits["yes"] - logits["no"]` 重排。

### 3.4 以文搜图、科研图表定位与截图反查
1. **中文短词提示集成**：对于 1–8 字的中文图像查询，构造 3 个模板 `[q, "一张" + q + "的照片", "画面中有" + q]`，编码后取均值并 L2 归一化，提升短词与独立物体检索召回。
2. **图表抽取与正文关联**：正则抽取 `Figure / Fig. / Table / 图 / 表` 编号与图注，并回溯正文引用该图号的前 2 段文字作为上下文证据（`references`）。
3. **双阶段图表区域定位**：原生阶段结合 PDF 文本块坐标、不等宽双栏/跨栏检测与页面像素投影自动切出图表边界框 `crop`；网页高清预览按需启用 `PP-DocLayoutV3` [8] 精定位，无可靠图注或旋转页自动回退整页视图。
4. **图内文字与截图反查**：提取定位区域内的 PDF 文字层（中文 bigram），按词项逆文档频率（IDF）与长度归一化打分，混合检索中当重合词数 $\ge 2$ 时以 `0.35` 权重加入 RRF；同时对定位区域离线计算 Chinese-CLIP 图像向量并缓存在 `.npz` 中，支持上传局部截图直接反查原论文与页码。

### 3.5 零样本主题分类与可逆归档
分类器分别计算论文标题、摘要与代表正文对各候选主题的 E5 余弦相似度，再叠加词项重合与领域概念锚点加权奖励（字段权重 `1.0 / 0.75 / 0.35`）。当最高两类分差小于 `0.02` 或语义首选与综合首选不一致时标记 `待复核`；人工主分类与标签具有最高优先级。

物理归档采用两阶段事务机制：`--dry-run` 生成计划并绑定源路径、目标路径与内容哈希的 `Approval` 一次性审批令牌；正式执行支持 `move / copy / link`，每步写入 `moves` 事务日志，`undo <batch_id>` 逐文件核对哈希后无损复原。

---

## 4. Agent 架构与优化

Agent 层基于 `Pydantic AI` 实现（[planner.py](../code/paper/planner.py)、[grounding.py](../code/paper/grounding.py)、[workflows.py](../code/paper/workflows.py)），围绕**工具受控、引用可验、交互克制**进行了四项核心设计与优化：

1. **8 工具受控编排与精准裁剪看图**：暴露 `search_papers`、`search_images`、`read_paper`（`summary / outline / page / section / window`）、`view_image`、`list_files`、`classify_papers`、`index_files`、`organize_files`。其中 `view_image` 支持传入 `figure_id` 直接调用 `lib.view_figure(figure_id, image=True)`，向视觉模型发送高清晰度裁剪图表而非整页缩略图；工具参数错误统一转为 `ModelRetry` 引导模型自愈；各工具入口均设置 `control.checkpoint()` 支持 `Ctrl+C` 即时取消。
2. **严格引用核验与 PDF 排版容错**：强制校验每条引用的 `evidence_id` 存在性、物理页码一致性、正文 `[n]` 编号边界及 `/compare` 必选论文覆盖率。针对 PDF 抽取常见的英文断行连字符（`-\n`）、多空白及弯引号差异，实现 `normalize_quote` 归一化匹配；校验失败时由 `grounding.diagnose()` 生成逐条具体错误诊断，通过 `ModelRetry` 指导模型精准修正。
3. **实机联调工程优化**：
   - 在工具返回白名单 `short()` 中保留 `year / author / topic` 元数据，并在指令中约束检索步数与写操作权限，消除模型因缺少元数据而重复检索耗尽配额的问题；
   - 将工具内部的 `publish()` 改为静默更新 `session.current / visible`，仅输出精简的 `工具 · search_papers(query)` 轨迹行，消除对话流刷屏；
   - 异常兜底统一返回人类可读的本地证据摘要（标题 + 页码 + 摘录），替换原始 SHA-256 键名列表；
   - 修复 `.papyra-agent` 工作空间下 `organize_files` 路径校验，升级 `ask / review / compare / research` 四份结构化模板，并在 TUI 回答下方集成一键 `/sources` 原页黄色高亮核验与 `/save` 持久化入口。
4. **凭据与安全隔离**：DeepSeek API Key 在 macOS 下通过 `Security.framework` 写入系统钥匙串，不落盘至工作目录；MCP 服务仅暴露 11 个只读接口，不包含任何文件系统写操作。

---

## 5. 实验设计与结果分析

### 5.1 实验设置
- **运行环境**：macOS arm64、CPU（4 线程）、Python 3.12.14、PyTorch 2.9.1、Transformers 4.57.3、SQLite FTS5。
- **数据集**：课程统一公开数据集，含 **50 篇 AI 领域论文（1,672 页 PDF、941 条图表记录、753 个定位区域）** 与 **128 张 COCO128 图像**。
- **评测指标**：检索采用 `Hit@1`、`Hit@5` 与 `MRR@10`；图表区域定位采用平均 `IoU` 与 `IoU ≥ 0.5` 比例；主题分类采用 `Accuracy` 与 `Macro-F1`。

### 5.2 论文检索与两阶段重排
在 4 组论文评测集（回归集 P、中文补题 H、中文开发 N、新增验证 V）上对比第一阶段混合检索、默认轻量重排与可选 Qwen3 神经重排：

| 题组 | 题数 | 混合基线 Hit@1 | 轻量重排 Hit@1 | 轻量重排 MRR@10 | Qwen3 Hit@1 | Qwen3 MRR@10 | Top-5 命中 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 回归集 P | 36 | 27/36 | **28/36** | 0.8299 | **32/36** | 0.9021 | 33/36 |
| 中文补题 H | 12 | 8/12 | **9/12** | 0.8542 | **12/12** | 1.0000 | 12/12 |
| 中文开发 N | 12 | 5/12 | **6/12** | 0.5767 | 5/12 | 0.5351 | 7/12 |
| 新增验证 V | 12 | 7/12 | **8/12** | 0.7778 | **8/12** | 0.7917 | 11/12 |

此外，在 40 题全量论文集上，文献级与证据级排序解耦后 `Hit@1` 达 **31/40**、`Hit@5` 达 **37/40**、`MRR@10` 达 **0.8344**，前五证据页定位命中 **8/8**。

**性能权衡**：默认轻量重排在全部 4 个题组上均带来稳定提升，验证集 V 端到端中位延迟仅 **276 ms**（基线 271 ms）；启用 CPU 四线程 Qwen3-Reranker-0.6B 后，P、H 组精度进一步提高（H 组 12/12），但中位延迟增至 **1,272 ms** 且常驻内存约 **2.66 GiB**。因此系统默认采用轻量重排，将神经重排作为可选增强。

### 5.3 查询意图路由消融

| 期望类型 | 题数 | 仅规则路由 | 纯三类 E5 原型 | **规则 + 双类 E5 原型** |
| :--- | :---: | :---: | :---: | :---: |
| 论文 P | 40 | 33/40 | 5/40 | **40/40** |
| 照片 I | 16 | 0/16 | 14/16 | **16/16** |
| 中文开发 N | 12 | 10/12 | 1/12 | **12/12** |
| 无图号图表 F | 8 | 0/8 | 8/8 | 首通道 2/8，**双通道补召回 Hit@5 8/8** |

纯三类原型容易混淆论文与图表语义；采用显式规则结合双类原型后，论文、照片与中文查询均达到 100% 路由准确，双通道补召回使未写明图号的图表题前五命中率由 2/8 提升至 **8/8**（指定图表范围时 Hit@1 为 **8/8**）。

### 5.4 图表区域定位、截图反查与图内文字检索

| 评测任务 | 基线方案 | 最终方案 | 提升幅度与说明 |
| :--- | :--- | :--- | :--- |
| **图表框定位（10 基准区域）** | 整页平均 IoU `0.095`（0/10） | 原生投影 **`0.895`（10/10）**<br>PP-DocLayoutV3 **`0.921`（10/10）** | 准确分离双栏与跨栏图文，可选精定位中位耗时 675 ms/页 |
| **10 张手标截图反查** | 整页向量 Hit@1 `1/10` | 区域索引 Hit@1 **`10/10`** | 消除整页正文干扰，热查询中位耗时 **70 ms** |
| **45 篇论文扰动截图反查** | — | Hit@1 **`39/45`**，Hit@5 **`45/45`** | 经边缘裁切、加框与压缩扰动后仍保持 100% 前五命中 |
| **7 道图内词汇检索** | 图注+正文词法 `5/7`（Hit@5 `6/7`） | 区域文字检索 **`6/7`**（Hit@5 **`7/7`**） | 有效补齐未出现在图注中的架构模块名称召回 |
| **8 道文本描述查图表** | 纯视觉 CLIP Hit@5 `0/8` | 多路混合 Hit@1 **`7/8–8/8`**，Hit@5 **`8/8`** | 证明科研图表文本检索必须结合图注、正文与图内文字，而非依赖纯视觉向量 |

### 5.5 以文搜图、独立物体检索与零样本分类

| 评测任务 | 方法 | 规模 | Hit@1 / Acc | Hit@5 / Macro-F1 |
| :--- | :--- | :---: | :---: | :---: |
| **普通场景问句搜图** | Chinese-CLIP | 16 题 / 128 图 | **13/16** | **15/16**（MRR@10 `0.8750`） |
| **56 类独立物体搜图** | CLIP 英文提示 | 56 类 / 107 图 | 34/56 | 46/56 |
| **56 类独立物体搜图** | Chinese-CLIP 中文词 | 56 类 / 107 图 | **39/56** | 49/56 |
| **56 类独立物体搜图** | **Chinese-CLIP 提示集成** | 56 类 / 107 图 | **39/56** | **51/56** |
| **论文零样本分类** | 语义 + 领域概念锚点 | 40 篇 | **31/40** | Macro-F1 **`0.7653`**（自动通过 25/27 正确） |

### 5.6 系统端到端验证
在完整 50 篇论文与 128 张图片隔离工作空间上完成了全部功能实机验证，覆盖 6 条课程 CLI 命令、TUI 多模态检索、Web 工作台原页渲染与逻辑分类、DeepSeek Flash 真实多步问答（含 `/review`、`/compare`、`/research`、多轮追问、`/sources` 原页黄色高亮与 `/save` 落盘）以及 11 个只读 MCP 工具联调，完整实机截图见 [功能演示文档](DEMO.md)。

---

## 6. 总结与技术边界

papyra 在纯 CPU 本地环境下实现了跨语言论文检索、以文搜图、科研图表定位与截图反查、可逆分类归档以及证据驱动的科研 Agent。当前实现仍有三项明确的技术边界：
1. **无文字层扫描图表**：图内文字（`labels`）检索依赖 PDF 文字层，纯扫描图片中的图内标签需引入全页 OCR 或视觉语言模型描述生成；
2. **跨学科多标签分类**：零样本分类目前按单主类输出，交叉领域论文（如具身智能与多模态融合）更适合进一步扩展为多标签体系；
3. **Agent 定量问答评测**：目前已完成真实多轮工具调用与引用核验闭环验证，后续可构建面向学术问答事实准确度的独立评测基准。

---

## 参考文献

[1] Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang, Rangan Majumder, and Furu Wei. Multilingual E5 Text Embeddings: A Technical Report. *arXiv preprint arXiv:2402.05672*, 2024.

[2] An Yang, Junshu Pan, Junyang Lin, Rui Men, Yichang Zhang, Jingren Zhou, and Chang Zhou. Chinese CLIP: Contrastive Vision-Language Pretraining in Chinese. *arXiv preprint arXiv:2211.01335*, 2022.

[3] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning Transferable Visual Models From Natural Language Supervision. In *Proceedings of the 38th International Conference on Machine Learning (ICML)*, pages 8748–8763, 2021.

[4] Nils Reimers and Iryna Gurevych. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 3982–3992, 2019.

[5] Stephen Robertson and Hugo Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4):333–389, 2009.

[6] Gordon V. Cormack, Charles L. A. Clarke, and Stefan Buettcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. In *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)*, pages 758–759, 2009.

[7] Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, Fei Huang, and Jingren Zhou. Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. *arXiv preprint arXiv:2506.05176*, 2025.

[8] PaddlePaddle Authors. PaddleOCR: Awesome Multilingual OCR Toolkits and Document Layout Analysis (PP-OCR / PP-DocLayout). GitHub Repository, https://github.com/PaddlePaddle/PaddleOCR, 2020–2025.

[9] Anthropic. Model Context Protocol (MCP) Specification. https://modelcontextprotocol.io, 2024.
