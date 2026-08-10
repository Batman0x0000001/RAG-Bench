# Enterprise RAG

Enterprise RAG 是一个面向企业文档的检索增强生成系统。项目使用混合检索、候选重排序、
证据评估和受约束的答案生成流程，在生成答案前尽可能找到与问题直接相关的文档证据。

系统基于 LangChain 组织模型与检索组件，使用 LangGraph 编排工作流，并使用 Qdrant 保存
文档向量。Dense 检索负责语义匹配，BM25 负责精确术语和技术标识符匹配，本地
Cross Encoder 用于深度检索阶段的候选重排序。

## 核心能力

- 将结构化和非结构化企业文档转换为统一的 LangChain `Document`；
- 为文档生成稳定的文档标识和 chunk 标识；
- 结合 Dense、BM25、RRF 和实体链接进行多通道检索；
- 根据问题需求生成检索计划，并支持有界的补充检索；
- 使用 Cross Encoder 和 LLM 对候选文档进行重排序与复核；
- 扩展相关父文档上下文，同时限制答案上下文规模；
- 在生成答案前评估证据是否充分；
- 记录检索、模型调用、节点耗时和候选选择过程；
- 生成可复现的运行清单和诊断报告。

## 工作流程

项目工作流入口：

```text
问题
  -> 检索规划
  -> 混合检索
  -> 实体链接扩展
  -> 候选融合与重排序
  -> 父文档扩展
  -> 证据评估
  -> 答案生成
  -> 可选答案修复
```

当证据不足时，工作流可以执行一次有界的补充检索。Cross Encoder 只在深度检索阶段
参与打分；模型缺失、加载失败、推理异常或超时会直接终止运行，不会静默切换设备或降级。

工作流通过以下接口构建：

```python
from src.config import load_config
from src.graphs.workflow import RagDependencies, build_rag_graph

config = load_config()
graph = build_rag_graph(config=config, dependencies=dependencies)
```

`RagDependencies` 统一封装 LLM、主检索器、深度检索器、父文档、实体索引和
Cross Encoder。

## 项目结构

```text
configs/
  main.yaml                 完整运行配置
scripts/
  ingest.py                 文档摄取
  build_index.py            构建向量索引
  preflight.py              运行前检查
  run_benchmark.py          启动完整工作流
  evaluate.py               评估与诊断
src/
  config/                   类型化配置加载与校验
  chains/                   LangChain 模型和 Prompt 组件
  graphs/                   LangGraph 状态、节点和工作流
  ingestion/                文档解析、切分与 manifest
  indexing/                 Qdrant collection 与索引写入
  retrieval/                Dense、BM25、RRF、实体链接和重排序
  runtime/                  运行目录、依赖构建和逐条执行
  evaluation/               复现信息、指标、诊断和评估服务
  observability/            节点与模型调用遥测
tests/                      按领域组织的自动化检查
```

图节点按职责拆分：

- `planning.py`：问题分析与检索任务规划；
- `retrieval_nodes.py`：检索、实体链接和父文档扩展；
- `rerank_nodes.py`：候选融合、Cross Encoder、复核与保护逻辑；
- `evidence_nodes.py`：证据评估和补充检索请求；
- `answer_nodes.py`：答案生成与一致性修复；
- `node_utils.py`：图节点共用的纯函数；
- `prompt_registry.py`：统一登记影响运行行为的 Prompt。

## 环境准备

项目使用 Conda 管理环境：

```powershell
conda env create -f environment.yml
conda activate enterprise-rag-bench
Copy-Item .env.example .env
```

在 `.env` 中配置所需服务：

```text
DEEPSEEK_API_KEY=
SILICONFLOW_API_KEY=
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=enterprise_rag_bench
CROSS_ENCODER_MODEL_PATH=C:\path\to\cross-encoder
CROSS_ENCODER_MODEL_SHA256=
```

不要提交 `.env`、本地模型、原始数据、向量数据库文件或完整运行目录。

## 配置

`configs/main.yaml` 是完整配置真源。配置加载器会：

1. 读取主配置；
2. 深度合并可选的局部覆盖文件；
3. 展开环境变量；
4. 校验字段类型、范围和字段间关系。

配置通过冻结的 Pydantic `AppConfig` 暴露。未知字段、拼写错误和缺失的必需字段都会立即
报错，业务代码不维护额外的 Python 默认配置副本。

```python
from src.config import AppConfig, load_config

config: AppConfig = load_config()
```

使用局部配置覆盖：

```powershell
python -m scripts.run_benchmark --config configs/local_override.yaml
```

使用单变量消融配置：

```powershell
python -m scripts.run_benchmark --variant dense_only
```

消融配置通过复制 `AppConfig` 修改单个因素，不会修改基础配置对象。

## 数据摄取与索引

数据路径、文档 manifest、Embedding 和 Qdrant collection 信息由主配置统一管理。

执行文档摄取：

```powershell
python -m scripts.ingest
```

构建或重建向量索引：

```powershell
python -m scripts.build_index
```

摄取流程会把源文档转换为标准 `Document`，按文档语义切分内容，并将处理后的 chunk
写入 manifest。索引流程读取 manifest、生成 Embedding，并使用稳定 ID 写入 Qdrant。

BM25 索引在运行进程启动时从 manifest 构建，不需要单独维护持久化文件。

## 运行

运行前检查环境、模型、数据和索引：

```powershell
python -m scripts.preflight --allow-dirty
```

执行工作流：

```powershell
python -m scripts.run_benchmark --run-name local_run
```

执行评估与诊断：

```powershell
python -m scripts.evaluate --run-dir runs/local_run
```

`scripts.run_benchmark` 只负责命令行参数和退出码。问题读取、运行目录、依赖构建、重试策略
和逐条执行位于 `src/runtime/benchmark.py`。外部评估进程由
`src/evaluation/official.py` 统一封装。

## 运行产物

每个运行目录包含以下主要文件：

- `answers.jsonl`：生成的答案与选中文档；
- `retrieved_docs.jsonl`：最终检索上下文；
- `graph_traces.jsonl`：规划、检索、重排序和证据评估轨迹；
- `question_metrics.jsonl`：逐条运行指标；
- `run_summary.json`：运行汇总；
- `run_manifest.json`：源码、配置、Prompt、依赖、模型与数据签名；
- `official_results.json`：评估结果；
- `supplementary_metrics.json`：补充诊断指标；
- `failed_questions.jsonl`：需要进一步分析的条目；
- `recall_funnel.json`：检索阶段诊断。

运行目录默认只保存在本地，不进入 Git 仓库。

## 可复现性

运行清单记录以下信息：

- Git commit、dirty 状态和源码树 hash；
- 完整解析配置及其 hash；
- 所有运行 Prompt 的 hash；
- Python、Conda、Torch 和 CUDA 环境信息；
- Cross Encoder 标识、路径和模型目录 tree hash；
- 问题文件、文档 manifest、Embedding 和 Qdrant 信息；
- 请求模型标识和 API 实际返回的模型标识；
- 外部评估器 commit。

开发运行可以在 dirty 工作区执行，但清单会完整记录状态。需要严格复现时，应先提交相关
源码、配置和自动化检查，再运行不带 `--allow-dirty` 的预检。

## 质量检查

```powershell
python -m pytest -q
python -m compileall src scripts tests
python -m ruff check .
git diff --check
python -m scripts.preflight --allow-dirty
```

Ruff 只用于静态检查，不运行自动格式化。测试按 planning、retrieval、rerank、evidence、
answer、workflow、runtime 和 evaluation 等领域组织，公共 fake 位于
`tests/rag_test_support.py`。

## 故障排查

配置加载失败：

- 检查 `configs/main.yaml` 和局部覆盖文件中的字段名称；
- 检查环境变量是否已展开；
- 根据 Pydantic 错误定位缺失字段或无效字段关系。

Cross Encoder 失败：

- 检查模型目录是否存在；
- 检查模型 tree hash 是否与配置一致；
- 检查 CUDA、Torch 和本机驱动环境；
- 查看异常状态和推理耗时记录。

检索异常：

- 检查 manifest 是否与当前数据一致；
- 检查 Qdrant collection、向量维度和数据数量；
- 查看 `retrieval_stage_history`、`rerank_history` 和 recall funnel；
- 确认 Dense、BM25 和实体链接通道是否返回预期候选。

模型或评估请求失败：

- 检查 API 地址、密钥和模型配置；
- 检查运行清单中的请求模型与实际模型；
- 查看 `model_calls` 和节点遥测中的错误信息。
