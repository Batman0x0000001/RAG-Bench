# EnterpriseRAG-Bench LangChain/LangGraph RAG

本项目是一个适合写进简历的 RAG（检索增强生成）基准测试脚手架，面向
[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)。
它使用 Qdrant 进行向量搜索，使用 SiliconFlow 提供兼容 OpenAI 的嵌入（向量化），
使用 DeepSeek 兼容 Anthropic 的 API 进行推理与答案生成，
使用 LangChain 提供标准的检索/模型/提示词组件，并使用 LangGraph 进行
自适应工作流编排。

## 稳定版本

生产路径固定为 **Stage 26**，即当前的 n39 基线。其
LangGraph 拓扑定义在 `src/graphs/workflow.py` 中，而
`src/graphs/rag_graph.py` 保留现有公共 API。状态、节点
行为、规划与检索策略相互分离，因此工作流装配可以
更改，而不会把实验性逻辑混入稳定节点。

失败的实验及其可执行快照被隔离在
`experiments/` 下；历史评估输出保留在 `runs/` 下。参见
`docs/STABLE_STAGE26.md` 了解稳定拓扑与提升（promotion）规则。

## P0 候选方案

Stage 26 仍是默认方案。可选开启的 `p0_candidate` 配置文件新增了一个严格
的三态证据检查器、阶段级检索轨迹、单变量
消融预设、无 Gold（参考答案）问题文件、复现性清单，以及
延迟/Token/成本报告。缺失的模型价格以 `null` 报告。

在不运行模型的情况下准备开发协议：

```bash
python -m scripts.prepare_evaluation_protocol --dataset github_dev
```

显式运行一个候选配置：

```bash
python -m scripts.run_benchmark --config configs/p0_candidate.yaml \
  --workflow-profile p0_candidate --dataset github_dev --variant p0_full \
  --run-name p0_full_github_dev_r01
```

已注册的实验运行器强制至少三次重复，并将
每次重复写入独立的运行目录：

```bash
python -m scripts.run_experiment --config configs/p0_candidate.yaml \
  --dataset github_dev --repetitions 3 \
  --variants p0_full dense_only bm25_only hybrid_rank_sum hybrid_rrf \
  fixed_planning no_rerank guarded_rerank no_parent_expansion no_followup no_answer_repair
```

在候选配置冻结之前，不要准备或评估 `confluence_frozen`。
基准测试执行只读取盲测问题文件；在所有重复结束后，Gold 由
`scripts.evaluate --dataset ...` 重新引入。

## 环境搭建

```bash
conda env create -f environment.yml
conda activate enterprise-rag-bench
copy .env.example .env
```

在 `.env` 中填写以下值：

```text
DEEPSEEK_API_KEY=
SILICONFLOW_API_KEY=
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=enterprise_rag_bench
```

配置现在来自代码默认值加 `.env`。

## 数据布局

将官方 EnterpriseRAG-Bench 原始 JSON 文件放到
`data/raw/generated_data/sources` 下。将 GitHub
源 JSON 文件放到 `data/raw/generated_data/sources/github` 下。

将 `questions.jsonl` 放到 `data/raw/questions.jsonl` 下。

## 快速开始

```bash
python -m scripts.ingest
python -m scripts.build_index
python -m scripts.run_benchmark
```

摄取过程会将块级清单写入
`data/processed/github_documents.jsonl`：一个源 JSON 文件可以产生
多个可检索的块，所有这些块共享同一个 `dsid`。
摄取管道遵循 LangChain 的模块化检索接口：
`BaseLoader -> Document -> RecursiveCharacterTextSplitter -> QdrantVectorStore`。
在查询时，Qdrant Dense 搜索和本地 BM25 索引都实现标准的
`BaseRetriever` 接口。
清单行使用标准的文档结构，包含 `page_content` 和 `metadata`。

基准测试执行始终使用一个统一的自适应图。LangChain 组件
执行查询规划、并行的 `BaseRetriever.batch()` 调用、提示词/模型
执行以及输出解析。每个规划的查询都会在 Dense 和 BM25
通道上运行；块级 RRF 合并这些通道，然后文档级 RRF
合并所有查询变体。多文档计划被拆分为需求任务；
每个任务在全局 RRF 之前保留一个候选配额，冲突的计划使用
独立的 前一轮/当前轮 槽位。LangGraph 控制状态转换：
`plan -> requirement retrieval -> entity-link expansion -> quota RRF -> coverage rerank -> parent expand -> evidence check`。
规划器还会声明 `source_scope`。`single_source` 计划始终保留
原始问题、单文档预算以及不进行实体
扩展的保守路径。实体链接和覆盖率配额只在真正的多来源
多文档、冲突或完整性计划中运行。较早轮次的候选会被
归档，因此后续轮次不能移除已经找到的证据。
当证据不完整时，图会在答案生成之前执行一轮有界的后续检索。
后续查询使用相同的混合检索器。
生成之后，一致性守卫只会在证据评估充分、但草稿仍声称所请求的条目
未知或不可用时执行一次有界的修复。正常答案不会产生这额外的模型调用。
通用的 `text` 区块仍可检索，但带有小幅的 Dense/BM25 融合折扣，这样
声明的操作字段不会淹没直接的描述/讨论证据。
完整性计划使用更大的候选池并为每个任务公平预留位置，而
实体链接分支不会消耗这些预留位置。
文档预算会从较小的单来源
查询自适应到宽泛的完整性查询。这不需要不同的清单
或向量集合。

对于 GitHub PR JSON 文件，块按 PR 语义分组，而不是按原始
字段名：`overview`、`description`、`discussion`、`release`、`changes`、
`ci` 和 `post_merge`。简短的结构化字段会并入 overview 或
匹配的区块，而描述和讨论等长字段会
按区块特定的规则拆分。

默认情况下，摄取读取 `github` 源文件夹，基准测试执行
只使用 `source_types` 包含 `github` 的问题。你也可以
显式覆盖文档路径：

```bash
python -m scripts.ingest --path github --limit 100
python -m scripts.ingest --path github/some_file.json
python -m scripts.run_benchmark --question-source-type github --limit 5
```

基准测试输出写入 `runs/<RUN_NAME>/answers.jsonl`。
自适应规划、已执行的查询、检索轮次、选中的文档和
证据检查都会记录在 `runs/<RUN_NAME>/graph_traces.jsonl` 中。每个查询
候选还会记录它来自 `dense`、`bm25` 还是两个通道。
该流程会为可复用的 PR、issue 和 ticket
标识符构建一个轻量级本地链接索引。通过这些链接到达的文档会被标记为 `entity_link` 候选。
`executed_tasks` 和 `entity_expansions` 使需求覆盖和图扩展
在轨迹中可见。
答案修复会用 `answer_repaired` 和 `original_answer` 记录，这样生成
失败就可以与检索失败区分开来。
重排序器接收文档 RRF 排名、查询命中数、检索通道以及
证据优先的摘录。对于明确请求等待时间值、HTTP 状态码、大小限制或三个具名
模式/设置的单文档问题，一个窄范围确定性守卫会阻止"外观相似但不含该请求信号"的文档
替换包含直接证据的候选。诸如
`time limit` 之类的附带短语不会触发等待时间规则。具名枚举证据还必须在
枚举附近与问题主题匹配，因此无关的组件模式会被忽略。
`rerank_history` 会为每一轮检索记录模型的原始选择、
最终选择、其理由以及任何守卫决策。
答案节点接收最新的安全检索评估，检查每个比较
侧和支持的标签，并且只允许直接遵循
文档化语义的最少推断。被覆盖的重排序器理由绝不会传给答案生成。

BM25 索引会在基准测试进程启动时从清单在内存中重建。
这会增加启动时间，但不会创建持久化文件，也不会修改
现有的 Qdrant 集合。要先用低成本方式运行一次混合对比：

```powershell
$env:RUN_NAME = "14_requirement_coverage_n10"
python -m scripts.run_benchmark --question-source-type github --limit 10
python -m scripts.evaluate --source-type github --parallelism 1 --only-answered
```

## 评估

本地评估包装器保持官方基准测试仓库不变。
它将问题集过滤为 GitHub，运行官方指标评估器，然后
写出检索诊断和错误答案工作清单。

先用 `LLM_PROVIDER`、`LLM_API_KEY`、
`LLM_MODEL_NAME` 和 `CHEAP_LLM_MODEL_NAME` 配置官方裁判，然后在此项目根目录运行：

```bash
python -m scripts.run_benchmark --question-source-type github
python -m scripts.evaluate --source-type github --parallelism 3
```

在 PowerShell 中，可以在评估前将评估变量从项目 `.env`
加载到当前终端：

```powershell
. .\scripts\activate_eval_env.ps1
python -m scripts.evaluate --source-type github --parallelism 1
```

前导的点和空格是必需的，这样环境变量才会保留在
当前 PowerShell 会话中。

运行目录将包含 `github_questions.jsonl`、
`official_results.json`、`supplementary_metrics.json` 和
`failed_questions.jsonl`。默认的官方运行使用原始 gold 集合。
只有在确实需要三裁判文档修正流程时才使用 `--official-correction`，
并使用 `--resume` 继续被中断的运行。
对于不完整的 `answers.jsonl`，添加 `--only-answered` 以仅评估
该文件中出现的问题 ID。

## 索引迁移

标准 Document 清单格式与本项目早期版本创建的清单不兼容。
请一起重新生成清单并重建集合：

```bash
python -m scripts.ingest
python -m scripts.build_index
```

必须重建，因为 SiliconFlow/Qwen 嵌入路径现在会将
原始文本发送给提供商的分词器，并且索引点使用从
每个块的 `chunk_id` 派生的稳定 ID。

## 注意事项

- SiliconFlow 嵌入模型默认为 `Qwen/Qwen3-Embedding-0.6B`，且
  `EMBEDDING_VECTOR_SIZE=1024`。如果更改嵌入模型，请更新
  向量大小并重新创建 Qdrant 集合。
