"""User-facing Textual copy. Commands and user content keep their spelling."""

COMMANDS = """auto|智能检索|Search library
all|跨模态联合检索|Search all modalities
local_ready|本地 · /connect 连接模型|Local · /connect for chat
local_only|本地|Local
expand|展开全文|Show full answer
collapse|收起全文|Collapse answer
references|引用与原文|Sources and quotes
search|搜索论文|Search papers
image|搜索图片|Search images
screenshot|截图反查论文图表|Find a figure by screenshot
figure|查找论文图表|Find figures and tables
library|全部文献|Browse library
preview|在浏览器预览|Preview in browser
new|新建会话|New session
language|切换语言|Switch language
theme|切换主题|Change theme
open|打开原件|Open original
similar|相似论文或图片|Similar papers or images
review|精读论文|Review paper
compare|对比论文|Compare papers
research|主题调研|Research a topic
export|导出结果|Export results
filter|筛选结果|Filter results
find|查找元数据|Find metadata
grep|全文匹配|Search full text
next|下一页|Next page
prev|上一页|Previous page
stats|文献库统计|Library statistics
skills|阅读与研究|Reading and research
cost|查看用量|Usage
sources|核对回答原文|Inspect cited sources
save|保存回答|Save answer
compact|压缩上下文|Compact context
help|命令帮助|Command help
exit|退出|Quit"""
LABELS = {
    k: (zh, en) for k, zh, en in (line.split("|") for line in COMMANDS.splitlines())
}
LABELS.update(
    {
        "recent": ("最近会话", "Recent sessions"),
        "papers": ("论文", "Papers"),
        "images": ("图片", "Images"),
        "refs": ("当前结果", "Results"),
        "palette": ("命令面板", "Commands"),
        "cancel": ("取消", "Cancel"),
        "approve": ("确认执行", "Approve"),
        "decline": ("拒绝", "Decline"),
        "approval": ("需要你的确认", "Approval required"),
        "empty": (
            "暂无结果，请调整关键词或先导入资料。",
            "No results. Try another query or index files first.",
        ),
        "abstract": ("摘要", "Abstract"),
        "page_no": ("第 {} 页", "Page {}"),
        "result": ("共 {} 条 · 显示 {}–{} · {} 毫秒", "{} results · {}–{} · {} ms"),
        "error": ("操作失败", "Action failed"),
        "invalid": (
            "请检查命令参数或结果编号。输入 /help 查看用法。",
            "Check the arguments or result number. Type /help for commands.",
        ),
        "offline": (
            "未启用模型服务，当前使用本地检索。",
            "No model service enabled. Using local search.",
        ),
        "done": ("已完成", "Done"),
        "dark": ("深色", "Dark"),
        "light": ("浅色", "Light"),
        "theme_auto": ("跟随终端", "Terminal"),
        "stop": ("已取消", "Cancelled"),
        "running": ("请等待当前操作完成", "Wait for the current operation to finish"),
        "retry": (
            "当前后台任务将在安全位置停止。",
            "The task will stop at the next safe point.",
        ),
    }
)
FIELDS = {
    "vision": "图片",
    "added": "新增",
    "updated": "更新",
    "missing": "缺失",
    "reused": "复用",
    "failed": "失败",
    "errors": "错误",
    "error": "错误",
    "needs_review": "待复核",
    "ocr": "文字识别",
    "batch": "批次",
    "dry_run": "预览",
    "results": "结果",
    "uid": "编号",
    "action": "操作",
    "src": "源路径",
    "dst": "目标路径",
    "conflict": "冲突",
    "unchanged": "未变化",
    "topic": "主题",
    "tags": "标签",
    "scores": "分数",
    "basis": "依据",
    "review": "需要复核",
    "restored": "已恢复",
    "status": "状态",
    "requests": "请求次数",
    "tokens": "令牌数",
    "cost": "费用",
    "local": "本地",
    "cloud": "云端",
    "hybrid": "混合",
    "manual": "人工",
    "move": "移动",
    "copy": "复制",
    "link": "原地登记",
    "strategy": "策略",
    "reason": "原因",
    "path": "路径",
    "page": "页码",
    "cached": "来自缓存",
    "lines": "行数",
    "low_confidence": "低置信度",
    "document_id": "论文编号",
    "evidence_id": "证据编号",
    "mode": "模式",
    "agent_model": "助手模型",
    "limits": "使用限制",
    "legacy": "兼容配置",
    "search": "本地检索",
    "agent": "智能助手",
    "api": "模型问答",
    "built": "新建",
    "figures": "图表",
    "fallback": "回退原因",
    "title": "标题",
    "text": "正文",
    "method": "方法",
    "pages": "页码",
    "images": "图片",
    "documents": "文献",
    "evidence": "证据",
    "endpoint": "服务地址",
    "model": "模型",
    "snippets": "片段",
    "requests_per_task": "单任务请求上限",
    "tool_calls_per_task": "工具调用上限",
    "images_per_task": "图片上限",
    "timeout_seconds": "超时秒数",
    "benchmark_cloud_budget": "评测预算",
    "context_tokens": "上下文长度",
    "base_url": "服务地址",
    "text_model": "文本模型",
    "vision_model": "视觉模型",
    "allow_cloud": "允许云端",
    "key_env": "密钥环境变量",
    "max_tokens": "令牌上限",
    "timeout": "超时",
    "native": "原文",
    "blank": "空白页",
    "short": "短文本",
    "scan": "扫描页",
    "ok": "成功",
    "skipped": "已跳过",
    "generated": "生成内容",
    "source": "来源",
    "id": "编号",
    "paths": "路径",
    "unknown": "未知",
    "unavailable": "不可用",
    "events": "事件",
    "elapsed_ms": "耗时（毫秒）",
    "citations": "引用",
    "answer": "回答",
    "verification": "核验",
    "quote": "原文摘录",
    "usage": "用量",
}

ERRORS = {
    "请先搜索": "Search first.",
    "请先搜索或输入 /library": "Search first or open /library.",
    "编号超出当前结果范围，请查看 /history": "Result number out of range. Check /history.",
    "无可恢复快照": "No saved results to restore.",
    "历史编号越界": "History number out of range.",
    "请输入查询内容": "Enter a search query.",
    "仅支持 papers 或 images": "Choose papers or images.",
    "请先 /index 登记目录": "Use /index to register a directory first.",
    "请指定论文编号": "Specify a paper number.",
    "请给出问题或 @编号": "Enter a question or an @ reference.",
    "暂无可保存的结果": "Nothing to save yet.",
    "无可撤销记录": "No matching batch to undo.",
    "未知命令，请输入 /help": "Unknown command. Type /help.",
    "缺少摘要向量，请重新执行 index_papers": "Missing abstract vectors. Run index_papers again.",
    "原件已移动、变化或不存在，请更新索引并重新搜索": "File changed or missing. Update the index and search again.",
    "请在启动时选择库": "Select a library when starting papyra.",
    "缺少 text 模型，请执行 python main.py models prepare --group core": "Text model missing. Run papyra models prepare --group core.",
    "缺少 vision 模型，请执行 python main.py models prepare --group core": "Vision model missing. Run papyra models prepare --group core.",
    "模型版本变化，请重新建库": "Model version changed. Rebuild the index.",
}

LABELS.update(
    {
        "settings": ("全局设置", "Global settings"),
        "sessions": ("本库会话", "Library sessions"),
        "web": ("打开网页工作台", "Open Web UI"),
        "import": ("导入当前目录", "Import workspace"),
        "import_result": (
            "文献库共 {} 篇论文，{} 张图片。本次失败 {} 项。",
            "Library totals · {} papers · {} images · {} failed this scan",
        ),
        "connect": ("连接模型服务商", "Connect provider"),
        "thinking": ("思考强度", "Thinking"),
        "model": ("选择模型与思考强度", "Choose model and thinking effort"),
        "workspace": ("切换文献库", "Switch workspace"),
        "organize": ("对比与整理目录", "Compare directories"),
        "index": ("索引管理", "Index manager"),
    }
)
LABELS.update(
    {
        "submit_key": ("提交", "Submit"),
        "unexpected_reply": (
            "模型未返回可用的回答，请重试。若反复出现，请用 /model 切换模型或降低思考强度。",
            "The model returned no usable answer. Retry, or use /model to switch models or lower thinking effort.",
        ),
        "usage_limit": (
            "本轮工具调用达到上限，已保留部分本地证据，请缩小问题范围或使用 /auto。",
            "Tool call limit reached. Showing collected local evidence; narrow the question or use /auto.",
        ),
        "auth_failed": (
            "服务拒绝访问，请用 /connect 检查密钥与权限。",
            "Access denied. Check your API key and permissions with /connect.",
        ),
        "agent": ("对话", "Chat"),
        "no_sessions": ("当前库还没有会话", "No sessions in this library"),
        "session_key": ("凭据仅在本次运行有效", "Key available for this run only"),
        "choose_path": ("输入工作目录路径", "Enter a workspace path"),
        "prepare": (
            "联网下载本地检索模型（约 1.2 GB）？",
            "Download retrieval models (about 1.2 GB)?",
        ),
        "scan": (
            "扫描并索引工作空间中的论文和图片？原件保持不变。",
            "Index workspace papers and images? Originals stay in place.",
        ),
    }
)


LABELS.update(
    {
        "args_hint": ("输入参数后按 Enter 执行", "Enter arguments, then press Enter"),
        "filter_choices": ("筛选选项…", "Filter options…"),
        "command_search": ("搜索命令或分类…", "Search commands or categories…"),
        "no_commands": ("没有匹配的命令", "No matching commands"),
        "connect_hint": (
            "对话服务不可用，请使用 /connect 添加 DeepSeek API Key",
            "Chat unavailable. Add a DeepSeek API Key with /connect",
        ),
        "prompt": ("搜索论文、图片或图表…", "Search papers, images or figures…"),
        "follow": ("继续检索…", "Continue searching…"),
        "chat_prompt": ("输入问题…", "Ask a question…"),
    }
)
