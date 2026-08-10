from __future__ import annotations

from typing import Any, Literal, TypedDict

from langchain_core.documents import Document


class RetrievalTask(TypedDict):
    task_id: str
    requirement: str
    slot: str
    query: str


class Plan(TypedDict, total=False):
    strategy: str
    source_scope: str
    queries: list[str]
    retrieval_tasks: list[RetrievalTask]
    document_budget: int
    minimum_documents: int
    requires_multiple_distinct_documents: bool
    requirements: list[str]


class RerankTrace(TypedDict, total=False):
    round: int
    retrieval_mode: str
    candidate_document_ids: list[str]
    selected_document_ids: list[str]
    cross_encoder_status: str
    cross_encoder_error: str | None
    cross_encoder_latency_ms: float | None
    cross_encoder_scored_count: int
    verification: dict[str, Any]


class EvidenceAttempt(TypedDict, total=False):
    attempt: int
    status: str
    error: str
    fallback_reason: str


class ModelCall(TypedDict, total=False):
    node: str
    started_at_utc: str
    ended_at_utc: str
    duration_ms: float
    model: str
    prompt_sha256: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    retry: int
    status: str


class NodeMetric(TypedDict, total=False):
    node: str
    started_at_utc: str
    ended_at_utc: str
    duration_ms: float
    candidate_documents: int
    selected_documents: int
    status: Literal["success", "error"]
    error: str


class RagState(TypedDict, total=False):
    """R49c2 主工作流在 LangGraph 节点之间传递的状态。"""

    question: str
    plan: Plan
    pending_queries: list[str]
    pending_tasks: list[RetrievalTask]
    executed_queries: list[str]
    executed_tasks: list[RetrievalTask]
    query_results: list[list[Document]]
    base_query_results: list[list[Document]]
    result_tasks: list[RetrievalTask]
    entity_expansions: list[dict[str, Any]]
    candidate_groups: dict[str, list[Document]]
    candidate_archive: dict[str, list[Document]]
    selected_document_ids: list[str]
    rerank_history: list[RerankTrace]
    fusion_guard_history: list[dict[str, Any]]
    retrieval_stage_history: list[dict[str, Any]]
    parent_expansion_history: list[dict[str, Any]]
    retrieved_docs: list[Document]
    answer_docs: list[Document]
    guard_documents: list[Document]
    guard_parent_documents: list[Document]
    missing_evidence: list[str]
    evidence_sufficient: bool
    evidence_status: str
    judge_attempts: list[EvidenceAttempt]
    can_retry: bool
    retrieval_round: int
    answer: str
    original_answer: str | None
    answer_repaired: bool
    document_ids: list[str]
    model_calls: list[ModelCall]
    node_metrics: list[NodeMetric]
