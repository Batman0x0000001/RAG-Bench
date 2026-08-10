# EnterpriseRAG-Bench R49c2

本仓库只保留一条正式运行路径：重建并冻结的 R49c2 LangGraph 工作流。目标是对
GitHub N39 开发集执行可复现的单轮评测；不把单轮结果表述为多轮稳定性或跨来源泛化能力。

## 环境

项目使用 Conda，Windows/CUDA 依赖同时锁定在 `environment.yml` 与
`requirements-win-cu121.lock.txt`：

```powershell
conda env create -f environment.yml
conda activate enterprise-rag-bench
Copy-Item .env.example .env
```

`.env` 至少需要配置 LLM、Embedding、Qdrant 和本地 Cross Encoder：

```text
DEEPSEEK_API_KEY=
SILICONFLOW_API_KEY=
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=enterprise_rag_bench
CROSS_ENCODER_MODEL_PATH=C:\models\bge-reranker-v2-m3
CROSS_ENCODER_MODEL_SHA256=
```

环境一致性与本地数据检查：

```powershell
python -m scripts.preflight --allow-dirty
```

正式认证时删除 `--allow-dirty`。认证会拒绝 `src/`、`scripts/`、`configs/` 或
`tests/` 中未提交的变更。

## 配置边界

`configs/main.yaml` 是唯一完整配置真源。`src.config.load_config()` 返回冻结的
Pydantic `AppConfig`，禁止未知字段，并验证数值范围、top-k 关系和 deep-only CE
约束。`--config` 文件只是 `main.yaml` 上的局部覆盖，环境变量最后展开。

```python
from src.config import AppConfig, load_config

config: AppConfig = load_config()
```

单变量消融通过 `--variant` 在 `AppConfig` 的副本上只修改一个因素；不会改变原配置。
可用值以 `python -m scripts.run_benchmark --help` 为准。

## 唯一工作流

公共构图接口位于 `src/graphs/workflow.py`：

```python
from src.graphs.workflow import RagDependencies, build_rag_graph

graph = build_rag_graph(config=config, dependencies=dependencies)
```

`RagDependencies` 统一封装 LLM、浅层/深层检索器、父文档、实体索引和 Cross Encoder。
图名称固定为 `r49c2_enterprise_rag`，节点顺序为：

```text
plan_question
  -> retrieve_queries
  -> expand_entity_links
  -> fuse_and_rerank
  -> expand_parents
  -> assess_evidence
  -> generate_answer
  -> [repair_answer]
```

证据不足时只允许一轮有界深检索，再回到 `retrieve_queries`。首轮跳过 CE，深轮 CE
必须成功；模型缺失、加载失败、推理异常或 120 秒超时都会立即终止 benchmark。

节点按领域拆分：

- `planning.py`：问题规划和检索任务；
- `retrieval_nodes.py`：检索、实体链接和父文档扩展；
- `rerank_nodes.py`：RRF、CE、分组 Verify 与 fusion guard；
- `evidence_nodes.py`：三态证据评估和 follow-up；
- `answer_nodes.py`：答案生成与一次一致性修复；
- `node_utils.py` 与 `retrieval/candidate_text.py`：无状态纯函数；
- `prompt_registry.py`：所有影响协议签名的 prompt。

## 数据、索引与运行

数据路径、39 题 blind/gold 文件、manifest 和 Qdrant collection 均由
`configs/main.yaml` 指定。首次运行或数据变化后执行：

```powershell
python -m scripts.ingest
python -m scripts.build_index
```

开发态完整 N39：

```powershell
python -m scripts.run_benchmark --run-name r49c2_dev_n39
python -m scripts.evaluate --run-dir runs/r49c2_dev_n39 --parallelism 1
```

`scripts.run_benchmark` 只负责 CLI 参数和退出码；问题读取、重试、依赖构建、运行路径及
逐题执行位于 `src/runtime/benchmark.py`。官方评测 subprocess 封装在
`src/evaluation/official.py`。运行目录由类型化 `RunPaths` 管理。

每次运行生成 schema v2 manifest，记录源码、配置、prompt、环境、CE 模型、数据、索引、
请求模型和实际返回模型的标识与 hash。核心输出文件包括：

- `answers.jsonl`
- `graph_traces.jsonl`
- `run_manifest.json`
- `official_results.json`
- `supplementary_metrics.json`
- `failed_questions.jsonl`

## 单轮认证口径

单轮 PASS 必须同时满足：

- 恰好 39 个唯一问题，全部生成并由官方评测完成判定；
- correctness 至少 36/39；
- 运行前后源码、配置、prompt、模型与数据 hash 一致；
- CE 状态只出现 `skipped_initial_round` 和 `success`；
- 不出现 timeout、CPU fallback、circuit open、模型降级或未完成 API 请求。

Recall、combined score、耗时、token、成本和失败题仅用于诊断，不阻断 correctness。
dirty 工作区只能生成开发态结果，不能标记正式认证 PASS。

允许的结果表述是：“当前主流程在 GitHub N39 开发集单轮达到 ≥90%。”只有当对应
单轮报告确实达到 36/39 时才可使用。禁止表述为“稳定超过 90%”“泛化超过 90%”或
“跨来源超过 90%”。

## 质量门

```powershell
python -m pytest -q
python -m compileall src scripts tests
python -m ruff check .
git diff --check
python -m scripts.preflight --allow-dirty
```

Ruff 固定为 0.16.2，仅启用 `E4/E7/E9/F/I`；仓库不运行 Ruff formatter，也不配置
GitHub Actions。测试按 planning、retrieval、rerank、evidence、answer、workflow、
runtime 和 evaluation 领域组织，共用 fake 位于 `tests/rag_test_support.py`。

## 故障定位

- 配置错误：`AppConfig` 会指出缺失、拼错或违反关系的字段；
- CE 错误：检查 `CROSS_ENCODER_MODEL_PATH`、tree hash、CUDA 和锁定依赖；
- 数据或索引错误：运行 preflight，比对 blind questions、manifest、collection 维度与数量；
- 评测错误：确认官方 EnterpriseRAG-Bench commit 与 `.env` 中 Judge 配置；
- 结果波动：先比较题级 `failed_questions.jsonl` 和 recall funnel，不因单轮波动修改算法。
