# technical-doc-rag

technical-doc-rag 是一个本地运行的技术文档检索与问答系统。上传并发布 PDF 或 DOCX 后，系统按段落和标题切分正文，把片段、来源和向量存入 PostgreSQL/pgvector。问答走 BM25 与向量召回、RRF 融合和 BGE 重排。本地 Qwen 选择原文证据，服务端核对引用及访问权限后返回答案，资料不足时拒答。

## 启动和演示

本地需要 Docker Desktop、Python 3.11 的 uv 环境，以及 Node.js/npm。代码目录为 `technical-doc-rag`，在该目录打开 PowerShell：

```powershell
.\deploy\start-local.ps1
```

脚本准备 PostgreSQL、Redis、Qwen、前端和摄取 worker。首次启动涉及模型下载。打开 [工作台](http://127.0.0.1:8000/) 或 [FastAPI 文档](http://127.0.0.1:8000/docs)。

1. 用账号 `admin` 登录。密码是 `123456`，仅用于本地演示。默认只开放这一个本地账号，登录页输入账号和密码即可。
2. 打开「文档库」，上传一个 PDF 或 DOCX。等待索引完成后选择「发布」。支持每批最多 5 个文件，单件上限 2 MiB。PDF 引用带页码，DOCX 引用带标题和片段位置。
3. 回到「知识检索」，输入只在文档出现的事实，点击「问答」，展开引用核对原文。也可以直接用演示问题「E17 联网故障怎么处理？」。
4. 在「检索模式」切换 BM25、向量或混合，比较检索结果。核心 API 为 `POST /api/v1/documents`、`GET /api/v1/search/retrieve` 和 `POST /api/v1/chat/completions`。

本机已发布的验收样本可直接 demo。问「QF-913 温度告警应该怎么处理？」可以打开 DOCX 引用，问「KF-PDF-817 requires which check?」可以核对 PDF 第 2 页。

按 Ctrl+C 停止 API 和摄取 worker。停止本地依赖容器并保留数据库卷：

```powershell
docker compose -f deploy/compose.dev.yml stop
docker compose -f deploy/compose.model.yml stop
```

## 复跑评测

固定 Kubernetes 中文官方语料与 15 道题见 [公开语料题集](examples/kubernetes-retrieval-cases.json)。由 [导入程序](backend/app/ingestion/kubernetes_corpus.py) 获取固定版本文档和向量：

```powershell
uv run --locked python -X utf8 -m backend.app.ingestion.kubernetes_corpus
uv run --locked python -X utf8 -m backend.app.evals.kubernetes_retrieval --compare-rag
uv run --locked python -X utf8 -m backend.app.evals.contract_suite --rag-only
```

检索评测导出 Recall@5、MRR@10 等指标及逐题排名到 `.corpus/rag-retrieval-comparison.json`。API 回归检查原文引用、拒答与可见性。阶段记录见 [RAG 评测报告](docs/rag-evaluation.md)。

## 当前范围

默认工作台提供文档、检索、原文引用和离线评测。工单草稿与审批、LangChain/LangGraph 多跳 Agent、多轮对话及恢复、反馈和训练数据管理、在线评测管理、审计工作台、模型用量看板已从默认入口移除。上传界面只显示 PDF 和 DOCX，省去版本系列、有效期与来源优先级表单。旧扩展源文件及数据库迁移保留。历史后端回归可在启动前显式设置 `KNOWFORGE_AGENT_EXTENSIONS=on`。历史实验见 [评测记录](docs/eval-runs.md)。
