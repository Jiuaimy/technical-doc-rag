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

2026-12-02 的工程修复、真实模型对照和逐题结果见 [工程质量报告](docs/engineering-quality-report.md)。新增五路对照：BM25、Vector、交替去重合并、RRF、RRF + Reranker；输出 K=1/3/5/10 的 Hit、Recall、Precision、MRR、nDCG，以及 P50/P95 检索耗时。运行前先完成上面的固定语料导入，并准备本地 Embedding 与 Reranker 权重：

```powershell
uv run --locked python -c "from backend.app.evals.ci_models import prepare_models; prepare_models(contract=False)"
$env:KNOWFORGE_EMBED_MODEL_DIR = "$PWD/.models/ci/embedding"
uv run --locked python -m backend.app.evals.retrieval_quality --output .corpus/retrieval-baseline.json --repeats 3 --keyword-weight 1
uv run --locked python -m backend.app.evals.retrieval_quality --output .corpus/retrieval-weight2.json --repeats 3 --keyword-weight 2
```

两次实验只改变 BM25 的 RRF 权重。运行时默认权重为 2；向量权重为 1，RRF 常数仍为 60。当前完整检索链路的 Recall@5 为 83.3%，MRR@5 为 0.614；纯向量仍为 16.7%，尚未解决。原始 JSON 保留在 [评测证据目录](docs/evaluation/quality-2026-12-02/)。服务或权重不可用时，实验标记 `incomplete` 并失败退出。

## 文档版本和历史查询

系列文档上传接口沿用 `series_key`、`version`、`effective_at` 元数据。默认检索使用已经生效、尚未过期且处于发布状态的当前版本；未来版本不能作为当前证据。同一系列的冲突元数据不会参与拼接回答。示例 KFD-742 的 V1 为绿色闪烁，V2 为绿色常亮，V3 为 2099 年生效的蓝色常亮，因此当前应答为 V2。

历史查询可以写「KFD-742 V1 电源灯是什么状态？」，也可向问答接口显式传入：

```json
{"question":"电源灯是什么状态？","document_series":"kfd-742","document_version":"V1"}
```

检索接口也支持这两个可选参数。历史查询可访问已经归档或过期的指定版本，但仍受原有权限约束，不开放未来和已废止文档。版本信息缺失或无法唯一确定时，问答返回明确拒答；一次比较多个版本会要求拆开查询。前端保留现有简洁表单，可直接用上述自然语言问题。版本上下文进入缓存键和断点快照，避免历史与当前查询互相污染。

## 自动检查

以下命令与 GitHub Actions 使用相同入口，创建并清理各自的临时 Docker 数据库和模型服务，不修改开发数据库：

```powershell
uv run --locked python -m deploy.ci components --output-dir .corpus/quality-audit/final-components
uv run --locked python -m deploy.ci contract --output-dir .corpus/quality-audit/final-contract
```

第一条运行完整后端测试、前端依赖安装和生产构建；第二条从空数据库执行迁移、演示文档导入、真实模型索引和六题 SSE 问答门禁。模型下载文件有固定摘要校验。最新本地检查结果及远端 Actions 的区别见工程质量报告。

## 当前范围

默认工作台提供文档、检索、原文引用和离线评测。工单草稿与审批、LangChain/LangGraph 多跳 Agent、多轮对话及恢复、反馈和训练数据管理、在线评测管理、审计工作台、模型用量看板已从默认入口移除。上传界面只显示 PDF 和 DOCX，省去版本系列、有效期与来源优先级表单。旧扩展源文件及数据库迁移保留。历史后端回归可在启动前显式设置 `KNOWFORGE_AGENT_EXTENSIONS=on`。历史实验见 [评测记录](docs/eval-runs.md)。
