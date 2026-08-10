from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FrozenConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(FrozenConfigModel):
    name: str
    source_type: str
    expected_questions: int = Field(gt=0)
    archives_dir: str
    documents_dir: str
    gold_questions_file: str
    questions_file: str
    manifest_file: str


class QdrantConfig(FrozenConfigModel):
    url: str
    api_key: str
    collection: str
    vector_size: int = Field(gt=0)
    distance: Literal["Cosine", "Dot", "Euclid", "Manhattan"]


class EmbeddingConfig(FrozenConfigModel):
    provider: str
    model: str
    api_key: str
    base_url: str


class LlmConfig(FrozenConfigModel):
    provider: str
    model: str
    api_key: str
    base_url: str
    temperature: float
    max_tokens: int = Field(gt=0)


class RetrievalConfig(FrozenConfigModel):
    mode: Literal["dense", "bm25", "rank_sum", "rrf"]
    fixed_document_budget: int = Field(gt=0)
    dense_candidate_k: int = Field(gt=0)
    bm25_candidate_k: int = Field(gt=0)
    hybrid_candidate_k: int = Field(gt=0)
    deep_dense_candidate_k: int = Field(gt=0)
    deep_bm25_candidate_k: int = Field(gt=0)
    deep_hybrid_candidate_k: int = Field(gt=0)
    text_section_weight: float
    channel_rrf_k: int = Field(gt=0)
    max_queries: int = Field(gt=0)
    query_parallelism: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    candidate_documents: int = Field(gt=0)
    candidate_archive_documents: int = Field(gt=0)
    deep_candidate_documents: int = Field(gt=0)
    deep_rerank_chunk_chars: int = Field(gt=0)
    deep_rerank_pool_cap: int = Field(gt=0)
    deep_rerank_rrf_keep: int = Field(gt=0)
    reserved_documents_per_task: int = Field(gt=0)
    completeness_candidate_documents: int = Field(gt=0)
    completeness_candidate_archive_documents: int = Field(gt=0)
    completeness_reserved_documents_per_task: int = Field(gt=0)
    max_documents: int = Field(gt=0)
    chunks_per_document: int = Field(gt=0)
    rerank_chunk_chars: int = Field(gt=0)
    fusion_guard_top_k: int = Field(gt=0)
    fusion_guard_max_promotions: int = Field(gt=0)
    fusion_guard_chunk_chars: int = Field(gt=0)
    max_parent_chunks: int = Field(gt=0)
    answer_context_max_chunks: int = Field(gt=0)
    evidence_window_chars: int | None
    max_follow_up_queries: int = Field(gt=0)
    max_retrieval_rounds: int = Field(gt=0)
    entity_max_document_frequency: int = Field(gt=0)
    entity_seed_documents: int = Field(gt=0)
    max_linked_documents: int = Field(gt=0)
    entity_chunks_per_document: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_relationships(self) -> RetrievalConfig:
        if self.deep_rerank_rrf_keep > self.deep_rerank_pool_cap:
            raise ValueError("deep_rerank_rrf_keep must not exceed deep_rerank_pool_cap")
        if self.deep_rerank_pool_cap > self.deep_candidate_documents:
            raise ValueError("deep_rerank_pool_cap must not exceed deep_candidate_documents")
        if self.answer_context_max_chunks > self.max_parent_chunks:
            raise ValueError("answer_context_max_chunks must not exceed max_parent_chunks")
        return self


class GraphConfig(FrozenConfigModel):
    recursion_limit: int = Field(gt=0)


class ExperimentConfig(FrozenConfigModel):
    variant: str


class FeatureConfig(FrozenConfigModel):
    adaptive_planning: bool
    llm_rerank: bool
    fusion_rank_guard: bool
    parent_expansion: bool
    evidence_followup: bool
    answer_repair: bool


class CrossEncoderConfig(FrozenConfigModel):
    enabled: Literal[True]
    model_path: str
    model_id: str
    model_tree_sha256: str
    device: Literal["cuda", "cpu"]
    batch_size: int = Field(gt=0)
    predict_timeout_seconds: int = Field(gt=0)
    score_deep_rounds_only: Literal[True]
    promote_deep_rounds_only: Literal[True]
    promote_top_k: int = Field(gt=0)
    verify_trigger_top_k: int = Field(gt=0)
    verify_search_top_k: int = Field(gt=0)
    verify_group_size: int = Field(gt=0)
    enrich_top_k: int = Field(gt=0)
    enrich_max_chunks: int = Field(gt=0)
    trace_top_k: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_relationships(self) -> CrossEncoderConfig:
        if self.verify_trigger_top_k > self.verify_search_top_k:
            raise ValueError("verify_trigger_top_k must not exceed verify_search_top_k")
        if self.verify_search_top_k > self.promote_top_k:
            raise ValueError("verify_search_top_k must not exceed promote_top_k")
        return self


class PricingConfig(FrozenConfigModel):
    input_per_million: float | None
    output_per_million: float | None


class OutputConfig(FrozenConfigModel):
    runs_dir: str


class AppConfig(FrozenConfigModel):
    run_name: str
    data: DataConfig
    qdrant: QdrantConfig
    embedding: EmbeddingConfig
    llm: LlmConfig
    retrieval: RetrievalConfig
    graph: GraphConfig
    experiment: ExperimentConfig
    features: FeatureConfig
    cross_encoder: CrossEncoderConfig
    pricing: PricingConfig
    output: OutputConfig
