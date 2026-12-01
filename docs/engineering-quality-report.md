# technical-doc-rag 工程质量与检索评测

本轮工作日期：2026-12-02。基于 `main` 的 `8e5539d1c22b53d7b1d772ea54898849443567e1` 修改，开始时工作区干净。没有修改数据库结构、测试答案或项目名称，没有执行 commit、push 或部署。现有 FastAPI、PostgreSQL/pgvector、BM25、BGE、LangGraph、React 架构继续使用。

本报告及 `verification.json` 记录的是本地验收结束时、提交前的快照；下文“未推送”和托管检查状态均指该时点。后续经用户授权同步 GitHub，实际提交与托管检查结果以仓库 Git 历史和 Actions 为准，原始评测快照保留不改。

## 项目现状与交付状态

| 项目 | 状态 | 依据 |
| --- | --- | --- |
| 干净数据库复现原 `kfd-current` 失败 | 已验证 | 原六题门禁 5/6，失败项与远端一致 |
| 演示导入、当前与历史版本隔离、最终引用核验 | 已完成 | 代码和版本回归测试 |
| 五种检索方式与权重 1/2/4 对照 | 已验证 | 三份完整真实模型报告，各 15 题、每路三次 |
| BM25 RRF 默认权重 2 | 已完成 | 完整链路排名指标优于基线；不是召回率提升 |
| 干净环境真实问答门禁 | 已验证 | 修复后 6/6，含 `kfd-current` 的八项检查 |
| 全套后端测试、前端构建 | 已验证 | 最终 147/147，无跳过；TypeScript 与 Vite 构建通过 |
| 本轮修复的 GitHub 托管检查 | 尚未执行 | 本轮未经授权不提交、不推送、不触发远端变更 |
| 更大独立测试集、向量模型替换、生产容量验证 | 尚未实现 | 不把本轮小样本结果作为泛化或容量保证 |

## P0：版本失败的根因及修复

检查时最新托管工作流为 [46742337069](https://github.com/Jiuaimy/technical-doc-rag/actions/runs/46742337069)，提交为上述基线 SHA，组件成功、Contract 失败。下载的 [原始门禁报告](evaluation/quality-2026-12-02/github-contract-before.json) 显示：`kfd-current` 的 `expected_outcome`、`gold_anchors`、`current_version` 失败；`citation_integrity` 通过。随后用 `deploy.ci contract` 在独立空数据库复现同样的 5/6，见 [本地修复前报告](evaluation/quality-2026-12-02/local-contract-before.json)。引用检查通过不代表文档版本适用或答案存在。

根因是两条初始化路径不一致：旧评测 fixture 包含版本文档，CI 实际使用的 `seed_demo` 没有导入它们。本地积累的数据掩盖了这个差异。因此修复导入路径，并共用 `ingestion/version_samples.py` 的真实文件及元数据，没有修改黄金答案。

| 实际文件 | 版本 | 生效日 | 设备灯状态 | 默认可作当前证据 |
| --- | --- | --- | --- | --- |
| `examples/versions/kfd-742-v1.md` | V1 | 2024-01-01 | 绿色闪烁 | 否，已被 V2 替代 |
| `examples/versions/kfd-742-v2.md` | V2 | 2025-01-01 | 绿色常亮 | 是 |
| `examples/versions/kfd-742-v3.md` | V3 | 2099-01-01 | 蓝色常亮 | 否，尚未生效 |

同时发现历史查询原先沿用“当前版”SQL，无法按明确意图访问旧版。新增请求级版本范围：自然语言 `KFD-742 V1` 或可选 API 字段 `document_series`、`document_version`。范围通过 ContextVar 和执行时绑定参数传到所有使用共享可见性 CTE 的查询；当前版和历史版共用原有租户、用户、密级、ACL、撤权和引用原文校验。缓存键和断点快照也包含范围，并通过并发测试检查隔离。

默认当前版仍沿用项目原有发布生命周期：在已生效、未过期的 active 文档中，每个导入范围与系列取最新生效日；归档操作保留原有回退到仍处于发布状态版本的行为。明确历史查询允许 archived 和已过期版本，禁止 future、draft 和 abolished。跨导入范围存在相同系列的冲突当前元数据，或者同一版本标签对应多个生效日时拒绝混用。系列文档已经受原数据库约束要求版本与生效日，本轮未新增迁移。旧独立文档的提交哈希版本仍可检索；无系列的 V1/V2 语义版本证据在最终阶段明确拒答。

原系统采用模型选择原句、服务端拼接原句及引用标记的方式。本轮保留这个事实提取架构，最终响应前再次校验可见性、版本和引用是否仍在原文中；修改或撤回后的证据不能输出。版本信息不足返回 `version_information_missing`，不猜测当前版本。无关的普通资料不足仍走原有拒答。一次自然语言查询多个版本返回 422 并要求拆开查询。

## P1：检索根因分析

1. **模型、维度和距离没有发现不匹配。** `BAAI/bge-small-zh-v1.5`，512 维；4,792 个向量范数范围约 `[0.999999897, 1.000000105]`。pgvector 使用余弦距离 `<=>`，相似度为 `1-distance`。用本轮模型重新嵌入一个入库片段，与存储向量的余弦相似度约为 1.0。这只验证一个重嵌入样本，不宣称逐条重算了所有向量。
2. **弱向量结果主要是目标片段排名靠后。** 十二道有答案题的黄金片段相似度均高于原阈值 0.42；例如 ConfigMap 第 99、DaemonSet 第 178、HPA 第 317，超过通道候选数 40。降低阈值不会把这些片段推到前列。本轮未改变阈值、模型、分块、候选数或查询改写。
3. **等权 RRF 会放大弱向量通道中的重叠候选。** 常数 60 下，两路都出现的普通片段可能压过仅在 BM25 排名前列的目标原文。通道各 40 个，融合池 24 个，最终 K=5。在本批技术术语和固定原文锚点题上，纯 BM25 更强。权重实验说明这种影响存在，但不能仅据十二题断言通用语义检索都差。
4. **两路共享同一可见性过滤。** BM25 的词频统计、候选和向量候选均使用共享 CTE，融合前及重排后再次检查权限。BM25 保留已有中文二元词、ASCII 标识符和长度归一化策略。
5. **Reranker 输入明确且截断有限。** `Xenova/bge-reranker-base` 的固定摘要 INT8 ONNX 权重，输入是 `(question, 标题路径 + 换行 + 正文)`，每批 8 对，`longest_first` 截断到 384 tokens。长片段尾部仍可能被截断，本轮没有把分块或截断作为第二个变量同时修改。

## 固定实验条件及指标

使用 Kubernetes 中文官方文档提交 `06fb965bdd1b625352ed3d6af501b5fec1b425d4`，200 篇、4,792 个片段；同一 `corpus-reader` 权限，REPEATABLE READ 快照。三轮均满足：

- 题集 SHA-256：`c8a40100b135f637e5f9da3785ee5e4c55de54a5e7e70f5dbc72db8a0f0ea866`。
- 语料 SHA-256：`46ad9586f5d053e35f17294ffa3f0cd356cac32b17a7051c53b96ca36dae0d36`。
- 同一 Embedding、Reranker、阈值 0.42、通道候选 40、RRF 常数 60、重排池 24、K=1/3/5/10。
- 五路均实际执行；Union 定义为 BM25 与 Vector 交替合并并去重，不做 RRF。不把不可比较的 BM25 与余弦原始分数直接相加。
- 15 题，每路每题三次，预热模型，关闭召回及分数缓存；质量均值只计算 12 道有原文锚点标注的题。3 道库外题也保留候选与延迟，拒答质量由 API 门禁检查。
- 延迟每路 45 个样本，P50 为中位数、P95 为最近秩法；向量分支包含查询嵌入，BM25 不包含嵌入，重排分支包含本地 ONNX 推理；不包含 LLM 生成。固定执行顺序，Windows 本地 CPU，存在后台开发服务，所以仅是本机耗时记录，不作为吞吐或速度改进保证。

每题只有一个标注目标片段，因此 Hit@K 与 Recall@K 在本数据集相同，Precision@5 的最高值只有 0.2。指标以原文锚点为准，未穷尽所有语义等价片段；库外题不计算 Precision 等相关性均值。不能用这些数值代替完整业务准确率或拒答率。原始 JSON 包含逐题 ID 排名、四档 K 的指标、三次原始延迟和黄金向量排名。

### 重新运行的基线（BM25 权重 1）

| 路径 | Hit@5 | Recall@5 | Precision@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 83.3% | 83.3% | 16.7% | 0.5722 | 0.6374 | 181.021 | 313.117 |
| Vector | 16.7% | 16.7% | 3.3% | 0.1042 | 0.1192 | 31.316 | 44.177 |
| BM25 + Vector 交替合并 | 75.0% | 75.0% | 15.0% | 0.5236 | 0.5790 | 212.714 | 304.897 |
| BM25 + Vector + RRF | 50.0% | 50.0% | 10.0% | 0.2556 | 0.3145 | 206.709 | 324.871 |
| RRF + BGE Reranker | 83.3% | 83.3% | 16.7% | 0.5833 | 0.6468 | 1781.462 | 2211.938 |

见 [完整基线](evaluation/quality-2026-12-02/retrieval-baseline.json)。它验证了用户提供的四个 Recall@5 数值仍存在，但这是本轮重新执行所得。

### 单变量优化：只调整 BM25 的 RRF 权重

| 路径与权重 | Hit@5 / Recall@5 | Precision@5 | MRR@5 | nDCG@5 | P50 ms | P95 ms | 决定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| RRF，权重 1 | 50.0% | 10.0% | 0.2556 | 0.3145 | 206.709 | 324.871 | 基线 |
| RRF，权重 2 | 50.0% | 10.0% | 0.2597 | 0.3181 | 215.451 | 369.826 | 保留 |
| RRF，权重 4 | 58.3% | 11.7% | 0.3958 | 0.4436 | 189.440 | 300.879 | 完整链路退化，不采用 |
| RRF + Reranker，权重 1 | 83.3% | 16.7% | 0.5833 | 0.6468 | 1781.462 | 2211.938 | 基线 |
| RRF + Reranker，权重 2 | 83.3% | 16.7% | 0.6139 | 0.6681 | 1972.808 | 2362.810 | 当前选择 |
| RRF + Reranker，权重 4 | 83.3% | 16.7% | 0.5722 | 0.6374 | 1721.052 | 2136.520 | 不采用 |

同一权重 2 实验的 BM25、Vector、Union 质量指标与基线完全一致，完整五路结果见 [权重 2 报告](evaluation/quality-2026-12-02/retrieval-weight2.json)。[权重 4 报告](evaluation/quality-2026-12-02/retrieval-weight4.json) 保留了没有采用的方案。权重 2 提高本题集的完整链路 MRR 和 nDCG，Recall 没有提升；P50/P95 也没有显示速度收益。默认 BM25 混合链路应用权重 2，旧 trigram 通道和通用融合函数默认等权，保持其既有语义。

完整链路的具体变化：ClusterIP 从第 3 到第 1，StatefulSet 从第 3 到第 2；DaemonSet 从第 2 到第 3，HPA 从第 2 到第 5。存活探针仍为第 7，PDB 仍未在前十命中。没有隐去这些退化与失败，也没有修改标注。这个小题集参与了参数选择，后续必须另设未参与调参的留出集，才能评估泛化。

### 逐题结果

下表为标注目标片段的名次，`>10` 表示未在前十返回。前五列使用基线权重 1，末列使用当前权重 2；JSON 另外保留全部候选 ID、每题各 K 的指标与三次测量耗时。库外题没有黄金原文，其检索候选可查 JSON；本表不将空标注算成检索成功。

| 问题 | BM25 | Vector | Union | RRF | RRF + 重排 | 权重 2 + 重排 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConfigMap 和应用程序代码是什么关系？ | 1 | >10 | 1 | 5 | 1 | 1 |
| 存活探针失败时，Kubernetes 会对容器做什么？ | 2 | >10 | 3 | 5 | 7 | 7 |
| Pod 能不能开始接收流量，应该配置哪种探针？ | 8 | >10 | >10 | 9 | 3 | 3 |
| StatefulSet 提供什么类型的网络标识？ | 5 | >10 | 6 | >10 | 3 | 2 |
| ClusterIP Service 能在集群外直接访问吗？ | 1 | >10 | 1 | 3 | 3 | 1 |
| PV 的 Retain 回收策略会怎么处理旧的存储卷？ | 3 | 4 | 4 | 3 | 1 | 1 |
| 怎样确保每个符合条件的节点上运行一个日志收集 Pod？ | 1 | >10 | 1 | >10 | 2 | 3 |
| CronJob 具体是怎么启动 Job 的？ | 1 | >10 | 1 | 1 | 1 | 1 |
| 给 Pod 设置 Toleration 后，对有对应污点的节点有什么影响？ | 1 | >10 | 1 | >10 | 1 | 1 |
| HorizontalPodAutoscaler 可以参考平均 CPU 指标调整副本数吗？ | 3 | >10 | 5 | >10 | 2 | 5 |
| 如果集群网络插件不支持 NetworkPolicy，还能让网络策略生效吗？ | 2 | 1 | 2 | 1 | 1 | 1 |
| PDB 对计划内的驱逐会约束什么？ | >10 | >10 | >10 | >10 | >10 | >10 |
| 公司年度绩效申诉一般几天处理？ | 库外题 | 库外题 | 库外题 | 库外题 | 库外题 | 库外题 |
| 如何申请住房公积金贷款？ | 库外题 | 库外题 | 库外题 | 库外题 | 库外题 | 库外题 |
| 机场天气预报说会下雨吗？ | 库外题 | 库外题 | 库外题 | 库外题 | 库外题 | 库外题 |

## P2：自动测试覆盖

新增 `integration/test_document_versions.py` 的九个用例，使用真实 PostgreSQL 查询，Mock 模型选择、相关性和向量推理：

1. 默认当前查询只返回 V2，排除旧版与未来版。
2. 自然语言指定 V1 可读取归档版，随后当前查询仍为 V2。
3. 多版本同时存在时 keyword、BM25、Vector、hybrid 的可见性一致。
4. 跨导入范围的冲突当前元数据明确拒答。
5. 未来版及缺少版本元数据拒答，不返回拼接答案。
6. 证据选择后原文被修改，最终响应拒绝输出失效引用。
7. 过期历史版仍可按指定版本读，但 deny ACL 和 abolished 状态不能绕过。
8. 同一历史版本标签对应不同生效日时明确拒答。
9. SSE 断点恢复保留显式版本范围。

另增两个版本范围/并发缓存测试、两个 LangGraph 路由及生成器释放测试、四个检索指标/去重合并/模型不可用报告测试、两个融合去重/权重测试。既有测试保留，未降低断言。

| 要求 | 既有或新增覆盖位置 |
| --- | --- |
| 上传、去重更新、发布、任务重试、过期租约 | `integration/test_document_ingestion.py` |
| PDF 页码、表格、扫描 OCR、DOCX、分块边界 | `test_document_parsers.py`、`test_markdown_ingestion.py` |
| 混合检索、缓存失效、权限隔离、撤权 | `integration/test_keyword_search.py`、新增版本测试 |
| Reranker 超时、并发、权限前后置检查、缓存 | `test_reranker.py` |
| 引用完整性、资料不足、SSE 终态与断点 | `test_answer_citations.py`、`test_contract_suite.py`、集成测试 |
| LangGraph 路由与流释放 | 新增 `test_workflow.py` |

## P3：工程质量检查与边界

复核数据库连接生命周期、执行锁、超时、推理并发槽、摄取任务租约、缓存修订、敏感异常输出、上传限制、环境变量与 Docker/Actions 入口。连接使用上下文管理和 lifespan dispose；执行锁使用独立连接池，重复续跑受数据库锁控制；摄取依靠租约 token 防止旧 worker 覆盖；召回缓存受用户、权限修订、UTC 日期和 ACL 到期影响；重排有超时及降级。保留这些已有机制，没有增加微服务。

本轮修复新增范围在 ContextVar 退出时恢复，并绑定到实际 SQL 执行时，避免并发串版。多跳扩展也处理版本元数据错误为拒答，避免异常中断流。`--rag-only` 原先没有读取执行轨迹，却把缺失 token 当成 0 汇总；现在从真实 trace 汇总 token，并增加顺序、终态和正常执行检查，报告保存实际答案、引用、版本与拒答，便于诊断后续失败。Harness 版本升为 `0.28.0`。

演示账号为项目既有公开本地账号，不新增真实口令或 API Key。模型均在本地推理。本轮不包含互联网部署、恶意压测、完整依赖漏洞审计或生产容量承诺；单人默认模式与历史权限测试保持区别。

## 修改文件清单与核心改动

- `backend/app/ingestion/{seed_demo,version_samples}.py`：补齐示例和统一版本元数据。
- `backend/app/retrieval/version_scope.py`：请求范围、自然语言版本意图、SQL 绑定。
- `backend/app/authz/chunks.py`：当前/历史可见性、冲突排除、元数据核验。
- `backend/app/retrieval/{keyword,bm25,vector,hybrid}.py`：使用范围绑定；hybrid 提供实验阈值参数，默认阈值不变。
- `backend/app/retrieval/{fusion,service,recall_cache}.py`：去重排名、有效权重、默认 BM25 权重 2、版本缓存隔离。
- `backend/app/api/{chat,search,documents,messages}.py`：可选范围、明确拒答、引用查询绑定，保留既有接口字段。
- `backend/app/harness/{answer,singlehop,multihop,checkpoints,state}.py`：引用绑定、轨迹、恢复和拒答。
- `backend/app/evals/{fixture,fusion_benchmark,hnsw,public_gold}.py`：复用示例和范围绑定。
- `backend/app/evals/{contract_suite,retrieval_quality}.py`：门禁诊断、真实五路逐题对照。
- `backend/tests/{test_fusion,test_version_scope,test_workflow,test_retrieval_quality}.py`、`backend/tests/integration/test_document_versions.py`：上述回归。
- `README.md`、`docs/rag-evaluation.md`、本报告及 `docs/evaluation/quality-2026-12-02/`：说明、原始测量和失败证据。

## 最终检查记录

`uv run --locked python -m deploy.ci contract --output-dir .corpus/quality-audit/final-contract` 已成功退出：六题全部通过，含两个库外拒答。`kfd-current` 的实际回答为「KFD-742 完成上电自检时，电源灯呈绿色常亮。 [c1]」，引用 document 9 / chunk 18，版本 V2、生效日 2025-01-01；八项断言全部通过。运行的是固定摘要本地 Qwen、BGE Embedding 和 BGE Reranker，未 Mock。详见 [修复后门禁报告](evaluation/quality-2026-12-02/local-contract-after.json)。

`uv run --locked python -m deploy.ci components --output-dir .corpus/quality-audit/final-components` 最终成功退出：**147 passed in 48.64s**，无失败、无跳过；共新增 19 项测试。`npm ci` 成功，npm 审计报告 0 个漏洞；`tsc --noEmit && vite build` 成功。原始 [JUnit 结果](evaluation/quality-2026-12-02/component-tests.xml) 与 [检查清单](evaluation/quality-2026-12-02/verification.json) 保留在仓库文档目录。

三份检索报告的汇总指标已从逐题排名和每路 45 个时间样本重新计算并核对一致。修复前后的 Contract 使用完全相同的题集摘要与用例 ID，fixture 摘要因实际补入缺失文档而改变，不能伪装成数据未变化。`git diff --check`、改动 Python 文件语法解析及共享可见性查询绑定检查通过。

托管 Actions 的最新已观察结果仍是修复前失败。本轮在 Windows 本地执行与其相同的两个入口、使用相同固定模型和 Docker 依赖，并自动清理临时 CI 服务；这不等同于已经拿到 GitHub 托管 Ubuntu 的绿色结果。没有执行 commit、push、远端重跑或部署。后端源码的修改需要重启常驻 API 才会被其加载；本轮验收 API 是 CI 独立启动并清理的进程。

## 尚未解决与后续验证

- Vector Recall@5 仍为 16.7%；当前完整链路 83.3% 与纯 BM25 持平，未达到所有题正确。
- 纯 RRF 的 Recall@5 仍为 50.0%；重排仍承担主要纠偏作用。权重优化不等于已经修好语义召回。
- 存活探针、PDB 等失败题仍需复核候选和标注覆盖。模型替换、更大候选池、长文截断、查询改写尚未作为新变量开展实验。
- 十二道有标注题不足以支持统计显著性或企业普适结论，暂没有独立留出集及完整多相关片段标注。
- 自然语言版本识别目前支持 `KFD-742 V1` 这一类明确系列标识；其他系列名应使用显式 API 参数。当前对比多个版本需要拆为多次查询，未新增跨版本比较页面。
- 工程目标中的“企业级”还需要部署环境、容量、备份恢复与运维验证；本轮只交付有证据的本地修复和评测。
