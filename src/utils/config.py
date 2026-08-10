from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


ENV_PATTERN = re.compile(r"^\$\{([A-Z0-9_]+)(?::([^}]*))?\}$")


DEFAULT_CONFIG: dict[str, Any] = {
    "run_name": "${RUN_NAME:RAG_Bench}",
    "data": {
        "archives_dir": "data/raw/archives",
        "documents_dir": "data/raw/generated_data/sources",
        "default_source_type": "github",
        "questions_file": "data/raw/questions.jsonl",
        "manifest_file": "data/processed/github_documents.jsonl",
    },
    "qdrant": {
        "url": "${QDRANT_URL:http://localhost:6333}",
        "api_key": "${QDRANT_API_KEY:}",
        "collection": "${QDRANT_COLLECTION:enterprise_rag_bench}",
        "vector_size": "${EMBEDDING_VECTOR_SIZE:1024}",
        "distance": "Cosine",
    },
    "embedding": {
        "provider": "openai_compatible",
        "model": "${SILICONFLOW_EMBEDDING_MODEL:Qwen/Qwen3-Embedding-0.6B}",
        "api_key": "${SILICONFLOW_API_KEY:}",
        "base_url": "${SILICONFLOW_BASE_URL:https://api.siliconflow.com/v1}",
    },
    "llm": {
        "provider": "anthropic_compatible",
        "model": "${DEEPSEEK_MODEL:deepseek-v4-flash}",
        "api_key": "${DEEPSEEK_API_KEY:}",
        "base_url": "${DEEPSEEK_ANTHROPIC_BASE_URL:https://api.deepseek.com/anthropic}",
        "temperature": 0.0,
        "max_tokens": 1024,
    },
    "retrieval": {
        "dense_candidate_k": 40,
        "bm25_candidate_k": 40,
        "hybrid_candidate_k": 40,
        "text_section_weight": 0.8,
        "channel_rrf_k": 60,
        "max_queries": 10,
        "mode": "rrf",
        "fixed_document_budget": 4,
        "query_parallelism": 3,
        "rrf_k": 60,
        "candidate_documents": 24,
        "candidate_archive_documents": 32,
        "reserved_documents_per_task": 2,
        "completeness_candidate_documents": 48,
        "completeness_candidate_archive_documents": 64,
        "completeness_reserved_documents_per_task": 10,
        "max_documents": 10,
        "chunks_per_document": 2,
        "rerank_chunk_chars": 800,
        "fusion_guard_top_k": 6,
        "fusion_guard_max_promotions": 2,
        "fusion_guard_chunk_chars": 800,
        "max_parent_chunks": 8,
        "evidence_chunk_chars": 2500,
        "max_follow_up_queries": 2,
        "max_retrieval_rounds": 2,
        "entity_max_document_frequency": 20,
        "entity_seed_documents": 8,
        "max_linked_documents": 8,
        "entity_chunks_per_document": 1,
    },
    "graph": {
        "recursion_limit": 20,
    },
    "workflow": {
        "profile": "stage26",
    },
    "experiment": {
        "dataset": "github_dev",
        "variant": "p0_full",
        "repetitions": 3,
    },
    "features": {
        "adaptive_planning": True,
        "llm_rerank": True,
        "fusion_rank_guard": False,
        "parent_expansion": True,
        "evidence_followup": True,
        "answer_repair": True,
    },
    "pricing": {
        "input_per_million": None,
        "output_per_million": None,
    },
    "output": {
        "runs_dir": "runs",
    },
}


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if not isinstance(value, str):
        return value

    match = ENV_PATTERN.match(value)
    if not match:
        return value
    name, default = match.groups()
    resolved = os.getenv(name, default or "")
    if re.fullmatch(r"-?\d+", resolved):
        return int(resolved)
    return resolved


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file) if path.suffix.lower() == ".json" else yaml.safe_load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be an object: {path}")
    return value


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """加载完整 R49c2 baseline；自定义文件只覆盖 main.yaml 中的显式值。"""
    load_dotenv(PROJECT_ROOT / ".env")
    config = _read_config(MAIN_CONFIG_PATH)
    if config_path:
        override_path = Path(config_path).resolve()
        if override_path != MAIN_CONFIG_PATH.resolve():
            config = _deep_merge(config, _read_config(override_path))
    resolved = _expand_env(config)
    validate_config(resolved)
    return resolved


def _require(config: dict[str, Any], path: str) -> Any:
    value: Any = config
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"Missing required configuration: {path}")
        value = value[key]
    return value


def validate_config(config: dict[str, Any]) -> None:
    """校验唯一主流程的完整、显式配置。"""
    positive_integer_paths = (
        "data.expected_questions",
        "qdrant.vector_size",
        "llm.max_tokens",
        "retrieval.fixed_document_budget",
        "retrieval.dense_candidate_k",
        "retrieval.bm25_candidate_k",
        "retrieval.hybrid_candidate_k",
        "retrieval.deep_dense_candidate_k",
        "retrieval.deep_bm25_candidate_k",
        "retrieval.deep_hybrid_candidate_k",
        "retrieval.channel_rrf_k",
        "retrieval.max_queries",
        "retrieval.query_parallelism",
        "retrieval.rrf_k",
        "retrieval.candidate_documents",
        "retrieval.candidate_archive_documents",
        "retrieval.deep_candidate_documents",
        "retrieval.deep_rerank_chunk_chars",
        "retrieval.deep_rerank_pool_cap",
        "retrieval.deep_rerank_rrf_keep",
        "retrieval.reserved_documents_per_task",
        "retrieval.completeness_candidate_documents",
        "retrieval.completeness_candidate_archive_documents",
        "retrieval.completeness_reserved_documents_per_task",
        "retrieval.max_documents",
        "retrieval.chunks_per_document",
        "retrieval.rerank_chunk_chars",
        "retrieval.fusion_guard_top_k",
        "retrieval.fusion_guard_max_promotions",
        "retrieval.fusion_guard_chunk_chars",
        "retrieval.max_parent_chunks",
        "retrieval.answer_context_max_chunks",
        "retrieval.max_follow_up_queries",
        "retrieval.max_retrieval_rounds",
        "retrieval.entity_max_document_frequency",
        "retrieval.entity_seed_documents",
        "retrieval.max_linked_documents",
        "retrieval.entity_chunks_per_document",
        "graph.recursion_limit",
        "cross_encoder.batch_size",
        "cross_encoder.predict_timeout_seconds",
        "cross_encoder.promote_top_k",
        "cross_encoder.verify_trigger_top_k",
        "cross_encoder.verify_search_top_k",
        "cross_encoder.verify_group_size",
        "cross_encoder.enrich_top_k",
        "cross_encoder.enrich_max_chunks",
        "cross_encoder.trace_top_k",
    )
    for path in positive_integer_paths:
        value = _require(config, path)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{path} must be a positive integer")

    required_strings = (
        "data.name",
        "data.source_type",
        "data.archives_dir",
        "data.documents_dir",
        "data.gold_questions_file",
        "data.questions_file",
        "data.manifest_file",
        "qdrant.url",
        "qdrant.collection",
        "qdrant.distance",
        "embedding.provider",
        "embedding.model",
        "embedding.base_url",
        "llm.provider",
        "llm.model",
        "llm.base_url",
        "experiment.variant",
        "cross_encoder.model_path",
        "cross_encoder.model_id",
        "cross_encoder.model_tree_sha256",
        "cross_encoder.device",
        "output.runs_dir",
    )
    for path in required_strings:
        if not isinstance(_require(config, path), str):
            raise ValueError(f"{path} must be a string")

    retrieval = config["retrieval"]
    cross_encoder = config["cross_encoder"]
    if retrieval["mode"] not in {"dense", "bm25", "rank_sum", "rrf"}:
        raise ValueError("retrieval.mode is invalid")
    if not isinstance(retrieval["text_section_weight"], (int, float)):
        raise ValueError("retrieval.text_section_weight must be numeric")
    if retrieval["deep_rerank_rrf_keep"] > retrieval["deep_rerank_pool_cap"]:
        raise ValueError("retrieval.deep_rerank_rrf_keep must not exceed deep_rerank_pool_cap")
    if retrieval["deep_rerank_pool_cap"] > retrieval["deep_candidate_documents"]:
        raise ValueError("retrieval.deep_rerank_pool_cap must not exceed deep_candidate_documents")
    if retrieval["answer_context_max_chunks"] > retrieval["max_parent_chunks"]:
        raise ValueError("retrieval.answer_context_max_chunks must not exceed max_parent_chunks")

    for name, value in config["features"].items():
        if not isinstance(value, bool):
            raise ValueError(f"features.{name} must be boolean")
    if cross_encoder["enabled"] is not True:
        raise ValueError("cross_encoder.enabled must be true for the R49c2 main workflow")
    if cross_encoder["device"] not in {"cuda", "cpu"}:
        raise ValueError("cross_encoder.device must be 'cuda' or 'cpu'")
    if cross_encoder["score_deep_rounds_only"] is not True:
        raise ValueError("cross_encoder.score_deep_rounds_only must be true")
    if cross_encoder["promote_deep_rounds_only"] is not True:
        raise ValueError("cross_encoder.promote_deep_rounds_only must be true")
    if cross_encoder["verify_trigger_top_k"] > cross_encoder["verify_search_top_k"]:
        raise ValueError("cross_encoder.verify_trigger_top_k must not exceed verify_search_top_k")
    if cross_encoder["verify_search_top_k"] > cross_encoder["promote_top_k"]:
        raise ValueError("cross_encoder.verify_search_top_k must not exceed promote_top_k")
