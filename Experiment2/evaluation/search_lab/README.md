# papyra Search 实验

从 Experiment2 运行。使用项目的 Python 3.12 环境和完整依赖。先按根 README 准备公开的 50 篇 PDF、128 张 COCO 图片及 cache/v2-full 图表索引。实验只读打开课程库，不访问个人工作空间。所有运行缓存放在 cache/search_lab，汇总记录见 [评测报告](../../results/search_lab/report.md)。

## 实验顺序

```bash
python -m evaluation.search_lab.recall
python -m evaluation.search_lab.rank
python -m evaluation.search_lab.intent
python -m evaluation.search_lab.router
python -m evaluation.search_lab.regions
python -m evaluation.search_lab.visual
python -m evaluation.search_lab.fusion
python -m evaluation.search_lab.validation
python -m evaluation.search_lab.smoke
```

- recall 以 Library.search_papers 的原始混合检索固定每题十篇候选，排除有目标论文过滤的 within 子任务。rank 在同一候选集上重排前五，精确标题或文档标识优先。P 为原测试，H 为旧中文补题，N 为本轮开发题。validation 在选定配置后运行新题 V，对比完整自动检索与原始混合检索。
- intent 比较旧规则和三类语义原型，router 比较规则加双类原型。只评估路由，终端和网页用户仍可显式选范围。
- regions.tsv 使用每页宽高分别映射到 240 × 320 的坐标系，按页面可视内容人工粗标矩形，不含图注。regions 在已知正确页、对象类型和编号的条件下评估定位。visual 对同一对象集合比较整页与区域视觉排名，缺少区域时复用整页。fusion 仅在实验副本替换图表视觉向量并执行混合检索。更换语料、模型或裁剪规则后需要使用全新缓存重新编码。
- smoke 验证真实模型检索、联合结果、年份限制、图表区域与 PDF 整页响应。浏览器人工复验可参照 [演示文档](../../report/DEMO.md)。

## 可选模型

下载是显式操作，校验固定版本和 SHA-256。普通搜索不会下载这两组权重。

```bash
python -m evaluation.search_lab.prepare layout
python -m evaluation.search_lab.layout
python -m evaluation.search_lab.prepare reranker
python -m evaluation.search_lab.neural
```

[PP-DocLayoutV3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx) 约 130.5 MB，使用项目 OCR 扩展中的 ONNX Runtime。要在本地预览启用精定位，执行 `python -m evaluation.search_lab.prepare layout --enable`。默认只用 PDF 原生版面与像素投影。精定位对当前图号选取相邻的检测框，失败仍可查看原页。

[Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) 权重约 1.19 GB。使用官方 yes/no 评分方式，标题和两个正文候选的组合截断至 256 tokens，CPU、FP32、4 线程，按问题批量精排 5 项。权重及逐项候选明文不提交。

在 Experiment2 下完成 reranker 准备后，可指定已校验的绝对目录，只对当前进程启用。第一条命令输出 results/search_lab/qwen.json，第二条启动产品。常规 `papyra` 不需要此变量。只使用可信的本地模型目录。

```bash
PAPYRA_RERANKER_PATH="$PWD/cache/search_lab/qwen" python -m evaluation.search_lab.validation
PAPYRA_RERANKER_PATH="$PWD/cache/search_lab/qwen" papyra
```

## 区域检索复验

在 Experiment2 下运行。先用上述 visual 准备整页和裁剪向量。region_search 复用只读课程库的图注索引，新增区域向量存入 cache/search_lab，后续两个文本评测和扰动实验使用同一批区域。产品通过索引管理页建立自己库内的区域索引。权重与版面算法变化后，使用新的版本号隔离缓存。

```bash
python -m evaluation.search_lab.screenshots
python -m evaluation.search_lab.region_search
python -m evaluation.search_lab.robustness
python -m evaluation.search_lab.labels
python -m evaluation.search_lab.figure_text
python -c 'from evaluation.search_lab.validation import main; main("routing.json")'
```

screenshots 在历史整页及裁剪向量上测量手标截图排名。首次实验使用修正不等宽分栏前的缓存，重新生成的裁剪结果会不同。region_search 测量产品 SDK，要求论文、对象类型、编号及物理页全部正确。robustness 对剩余区域按文档摘要确定性选样，测试部分裁切、边框和 JPEG 重压缩。labels 使用人工抄录的图内词汇，比较原词法通道与区域词法通道。figure_text 三列分别为自动模式、图表范围、额外指定图或表，未进入前十记为 null。旧版自动检索的结果固定在 results/search_lab/figures_before.json。
