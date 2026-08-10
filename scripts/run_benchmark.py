from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import httpx
from openai import APIConnectionError

from src.chains.langchain_rag import ANSWER_PROMPT, build_chat_model
from src.evaluation.answer_writer import (
    append_answer,
    append_graph_trace,
    append_retrieved_docs,
)
from src.evaluation.benchmark_report import matches_source_type
from src.evaluation.experiment_protocol import (
    build_question_metrics,
    build_run_manifest,
    write_question_metrics_outputs,
    write_run_manifest,
)
from src.evaluation.experiment_config import ABLATION_VARIANTS, apply_experiment_variant
from src.graphs.nodes import (
    ANSWER_REPAIR_PROMPT,
    EVIDENCE_PROMPT,
    EVIDENCE_REPAIR_PROMPT,
    RERANK_PROMPT,
    RERANK_VERIFY_FINAL_PROMPT,
    RERANK_VERIFY_GROUP_PROMPT,
    RERANK_VERIFY_PROMPT_VERSION,
)
from src.graphs.planning import PLAN_PROMPT
from src.graphs.workflow import build_rag_graph
from src.ingestion.parse_documents import read_manifest
from src.retrieval.embeddings import build_embeddings
from src.retrieval.entity_links import build_entity_link_index
from src.retrieval.vector_retriever import (
    build_hybrid_candidate_retriever,
    build_parent_document_store,
)
from src.utils.config import load_config
from src.utils.logging import setup_logging


CONNECTION_ERRORS = (APIConnectionError, httpx.ConnectError, httpx.ReadError)


def benchmark_prompt_texts() -> dict[str, str]:
    """返回所有影响主流程行为的prompt正文，供run manifest统一哈希。"""
    return {
        "planning": PLAN_PROMPT,
        "rerank": RERANK_PROMPT,
        "rerank_verify_group": RERANK_VERIFY_GROUP_PROMPT,
        "rerank_verify_final": RERANK_VERIFY_FINAL_PROMPT,
        "rerank_verify_version": RERANK_VERIFY_PROMPT_VERSION,
        "evidence": EVIDENCE_PROMPT,
        "evidence_repair": EVIDENCE_REPAIR_PROMPT,
        "answer": str(ANSWER_PROMPT),
        "answer_repair": ANSWER_REPAIR_PROMPT,
    }


def invoke_question_with_retry(
    graph,
    question: dict,
    *,
    recursion_limit: int,
    attempts: int = 5,
    base_delay_seconds: float = 15.0,
) -> dict:
    """运行单题；外部 API 瞬时断连（SiliconFlow/DeepSeek）时指数退避重试。"""
    question_id = question["question_id"]
    for attempt in range(1, attempts + 1):
        try:
            return graph.invoke(
                {"question": question["question"]},
                config={"recursion_limit": recursion_limit},
            )
        except CONNECTION_ERRORS as exc:
            if attempt == attempts:
                raise
            delay = base_delay_seconds * (2 ** (attempt - 1))
            logging.warning(
                "Transient connection error on %s (attempt %d/%d), "
                "retrying in %.0fs: %s",
                question_id,
                attempt,
                attempts,
                delay,
                exc,
            )
            time.sleep(delay)
    raise RuntimeError("unreachable")


def iter_questions(
    path: str | Path,
    limit: int | None = None,
    source_type: str | None = None,
    question_type: str | None = None,
    include_mixed_sources: bool = False,
):
    yielded = 0
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            question = json.loads(line)
            if not matches_source_type(
                question,
                source_type,
                include_mixed_sources=include_mixed_sources,
            ):
                continue
            if question_type and question.get("question_type") != question_type:
                continue
            yield question
            yielded += 1
            if limit is not None and yielded >= limit:
                break


def prepare_run_dir(config: dict) -> Path:
    run_dir = Path(config["output"]["runs_dir"]) / config["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    for filename in [
        "answers.jsonl",
        "retrieved_docs.jsonl",
        "graph_traces.jsonl",
        "question_metrics.jsonl",
        "run_summary.json",
        "run_manifest.json",
    ]:
        target = run_dir / filename
        if target.exists():
            target.unlink()
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the adaptive RAG benchmark graph.")
    parser.add_argument("--config", default=None, help="Optional YAML/JSON config override file.")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--variant", choices=tuple(ABLATION_VARIANTS), default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--question-source-type",
        default=None,
        help="Only run questions whose source_types exactly match this value.",
    )
    parser.add_argument(
        "--question-type",
        default=None,
        help="Select a benchmark question type for a focused experiment only.",
    )
    parser.add_argument("--all-questions", action="store_true")
    parser.add_argument(
        "--include-mixed-source-questions",
        action="store_true",
        help="Include questions that combine the selected source with other sources.",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    if args.run_name:
        config["run_name"] = args.run_name
    if args.variant:
        variant = args.variant
        config = apply_experiment_variant(config, variant)
    run_dir = prepare_run_dir(config)
    default_source_type = config["data"]["source_type"]
    question_source_type = (
        None if args.all_questions else args.question_source_type or default_source_type
    )

    embeddings = build_embeddings(config["embedding"])
    llm = build_chat_model(config["llm"])
    manifest_documents = read_manifest(config["data"]["manifest_file"])
    parent_documents = build_parent_document_store(manifest_documents)
    entity_index = build_entity_link_index(
        parent_documents,
        max_document_frequency=int(
            config["retrieval"].get("entity_max_document_frequency", 20)
        ),
    )
    retrieval_config = config["retrieval"]
    logging.info("Building local BM25 index from %d chunks", len(manifest_documents))
    retriever = build_hybrid_candidate_retriever(
        config["qdrant"],
        embeddings,
        manifest_documents,
        dense_k=int(retrieval_config.get("dense_candidate_k", 30)),
        bm25_k=int(retrieval_config.get("bm25_candidate_k", 30)),
        candidate_k=int(retrieval_config.get("hybrid_candidate_k", 40)),
        rrf_k=int(retrieval_config.get("channel_rrf_k", 60)),
        text_section_weight=float(
            retrieval_config.get("text_section_weight", 0.8)
        ),
        mode=str(retrieval_config.get("mode", "rrf")),
    )
    # 第二轮补检索使用固定深度候选池，主流程始终注入该检索器。
    deep_retriever = build_hybrid_candidate_retriever(
        config["qdrant"],
        embeddings,
        manifest_documents,
        dense_k=int(retrieval_config["deep_dense_candidate_k"]),
        bm25_k=int(retrieval_config["deep_bm25_candidate_k"]),
        candidate_k=int(retrieval_config["deep_hybrid_candidate_k"]),
        rrf_k=int(retrieval_config["channel_rrf_k"]),
        text_section_weight=float(retrieval_config["text_section_weight"]),
        mode=str(retrieval_config["mode"]),
    )
    logging.info("Local BM25 index is ready")
    logging.info("Entity link index contains %d reusable identifiers", len(entity_index))
    graph = build_rag_graph(
        retriever,
        llm,
        parent_documents,
        config,
        entity_index=entity_index,
        deep_retriever=deep_retriever,
    )

    prompt_texts = benchmark_prompt_texts()
    run_manifest = build_run_manifest(
        config, project_root=Path.cwd(), prompt_texts=prompt_texts
    )
    write_run_manifest(run_dir / "run_manifest.json", run_manifest)

    answers_file = run_dir / "answers.jsonl"
    retrieved_file = run_dir / "retrieved_docs.jsonl"
    trace_file = run_dir / "graph_traces.jsonl"
    logging.info("Question source filter: %s", question_source_type or "all")
    question_metrics: list[dict] = []

    for question in iter_questions(
        config["data"]["questions_file"],
        limit=args.limit,
        source_type=question_source_type,
        question_type=args.question_type,
        include_mixed_sources=args.include_mixed_source_questions,
    ):
        question_id = question["question_id"]
        logging.info("Answering %s", question_id)
        state = invoke_question_with_retry(
            graph,
            question,
            recursion_limit=int(config["graph"].get("recursion_limit", 20)),
        )
        append_answer(
            answers_file,
            question_id,
            state.get("answer", ""),
            state.get("document_ids", []),
        )
        append_retrieved_docs(
            retrieved_file,
            question_id,
            state.get("retrieved_docs", []),
        )
        append_graph_trace(trace_file, question_id, state)
        question_metrics.append(
            build_question_metrics(question_id, state, config.get("pricing", {}))
        )

    write_question_metrics_outputs(question_metrics, run_dir)
    run_manifest["observed_model_ids"] = sorted(
        {
            str(call.get("model"))
            for row in question_metrics
            for call in row.get("model_calls", [])
            if call.get("model")
        }
    )
    run_manifest["completed_question_count"] = len(question_metrics)
    write_run_manifest(run_dir / "run_manifest.json", run_manifest)
    logging.info("Wrote answers to %s", answers_file)


if __name__ == "__main__":
    main()
