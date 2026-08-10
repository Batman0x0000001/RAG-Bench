from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph

from src.graphs.nodes import (
    assess_evidence_node,
    expand_entity_links_node,
    expand_parents_node,
    fuse_and_rerank_node,
    generate_answer_node,
    plan_question_node,
    repair_answer_node,
    retrieve_queries_node,
    route_after_assessment,
    route_after_generation,
)
from src.observability.telemetry import instrument_node
from src.retrieval.cross_encoder import CrossEncoderScorer
from src.graphs.retrieval_policy import build_retrieval_policies
from src.graphs.state import RagState


def build_rag_graph(
    retriever: BaseRetriever,
    llm: BaseChatModel,
    parent_documents: dict[str, list[Document]],
    config: dict[str, Any],
    entity_index: dict[str, list[str]] | None = None,
    deep_retriever: BaseRetriever | None = None,
):
    """构建项目唯一的 R49c2 主工作流。"""
    graph = StateGraph(RagState)
    features = config["features"]
    retrieval = config["retrieval"]
    cross_encoder_cfg = config["cross_encoder"]
    cross_encoder = (
        CrossEncoderScorer(
            model_path=cross_encoder_cfg["model_path"],
            device=cross_encoder_cfg["device"],
            batch_size=cross_encoder_cfg["batch_size"],
            predict_timeout_seconds=cross_encoder_cfg["predict_timeout_seconds"],
        )
        if cross_encoder_cfg["enabled"]
        else None
    )

    def add(name: str, node) -> None:
        graph.add_node(name, instrument_node(name, node))

    add(
        "plan_question",
        plan_question_node(
            llm,
            max_queries=retrieval["max_queries"],
            max_documents=retrieval["max_documents"],
            adaptive=features["adaptive_planning"],
            fixed_document_budget=retrieval["fixed_document_budget"],
        ),
    )
    add(
        "retrieve_queries",
        retrieve_queries_node(
            retriever,
            max_concurrency=retrieval["query_parallelism"],
            deep_retriever=deep_retriever,
        ),
    )
    add(
        "expand_entity_links",
        expand_entity_links_node(
            parent_documents,
            entity_index or {},
            seed_documents=retrieval["entity_seed_documents"],
            max_linked_documents=retrieval["max_linked_documents"],
            chunks_per_document=retrieval["entity_chunks_per_document"],
        ),
    )
    add(
        "fuse_and_rerank",
        fuse_and_rerank_node(
            llm,
            rrf_k=retrieval["rrf_k"],
            chunks_per_document=retrieval["chunks_per_document"],
            rerank_chunk_chars=retrieval["rerank_chunk_chars"],
            policies=build_retrieval_policies(retrieval),
            enabled=features["llm_rerank"],
            fusion_guard_enabled=features["fusion_rank_guard"],
            fusion_guard_top_k=retrieval["fusion_guard_top_k"],
            fusion_guard_chunk_chars=retrieval["fusion_guard_chunk_chars"],
            deep_pool_size=retrieval["deep_candidate_documents"],
            deep_rerank_chunk_chars=retrieval["deep_rerank_chunk_chars"],
            cross_encoder=cross_encoder,
            cross_encoder_promote_top_k=cross_encoder_cfg["promote_top_k"],
            cross_encoder_verify_trigger_top_k=cross_encoder_cfg["verify_trigger_top_k"],
            cross_encoder_verify_search_top_k=cross_encoder_cfg["verify_search_top_k"],
            cross_encoder_verify_group_size=cross_encoder_cfg["verify_group_size"],
            cross_encoder_enrich_top_k=cross_encoder_cfg["enrich_top_k"],
            cross_encoder_enrich_max_chunks=cross_encoder_cfg["enrich_max_chunks"],
            cross_encoder_promote_deep_rounds_only=cross_encoder_cfg["promote_deep_rounds_only"],
            cross_encoder_score_deep_rounds_only=cross_encoder_cfg["score_deep_rounds_only"],
            cross_encoder_trace_top_k=cross_encoder_cfg["trace_top_k"],
            deep_rerank_pool_cap=retrieval["deep_rerank_pool_cap"],
            deep_rerank_rrf_keep=retrieval["deep_rerank_rrf_keep"],
            parent_documents=parent_documents,
        ),
    )
    add(
        "expand_parents",
        expand_parents_node(
            parent_documents,
            max_parent_chunks=retrieval["max_parent_chunks"],
            enabled=features["parent_expansion"],
            fusion_guard_enabled=features["fusion_rank_guard"],
        ),
    )
    add(
        "assess_evidence",
        assess_evidence_node(
            llm,
            max_follow_up_queries=retrieval["max_follow_up_queries"],
            guard_max_promotions=(
                retrieval["fusion_guard_max_promotions"]
                if features["fusion_rank_guard"]
                else 0
            ),
            evidence_window_chars=(
                int(retrieval["evidence_window_chars"])
                if retrieval["evidence_window_chars"]
                else None
            ),
            answer_context_max_chunks=retrieval["answer_context_max_chunks"],
        ),
    )
    add("generate_answer", generate_answer_node(llm))
    add("repair_answer", repair_answer_node(llm))
    _add_main_edges(
        graph,
        max_retrieval_rounds=retrieval["max_retrieval_rounds"],
        followup_enabled=features["evidence_followup"],
        repair_enabled=features["answer_repair"],
    )
    return graph.compile(name="r49c2_enterprise_rag")


def _add_main_edges(
    graph: StateGraph,
    *,
    max_retrieval_rounds: int,
    followup_enabled: bool,
    repair_enabled: bool,
) -> None:
    graph.add_edge(START, "plan_question")
    graph.add_edge("plan_question", "retrieve_queries")
    graph.add_edge("retrieve_queries", "expand_entity_links")
    graph.add_edge("expand_entity_links", "fuse_and_rerank")
    graph.add_edge("fuse_and_rerank", "expand_parents")
    graph.add_edge("expand_parents", "assess_evidence")
    graph.add_conditional_edges(
        "assess_evidence",
        lambda state: (
            route_after_assessment(state, max_retrieval_rounds)
            if followup_enabled
            else "generate_answer"
        ),
        {
            "retrieve_queries": "retrieve_queries",
            "generate_answer": "generate_answer",
        },
    )
    graph.add_conditional_edges(
        "generate_answer",
        lambda state: route_after_generation(state) if repair_enabled else "end",
        {"repair_answer": "repair_answer", "end": END},
    )
    graph.add_edge("repair_answer", END)
