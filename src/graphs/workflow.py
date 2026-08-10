from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph

from src.config import AppConfig
from src.graphs.answer_nodes import (
    generate_answer_node,
    repair_answer_node,
    route_after_generation,
)
from src.graphs.evidence_nodes import assess_evidence_node, route_after_assessment
from src.graphs.planning import plan_question_node
from src.graphs.rerank_nodes import fuse_and_rerank_node
from src.graphs.retrieval_nodes import (
    expand_entity_links_node,
    expand_parents_node,
    retrieve_queries_node,
)
from src.graphs.state import RagState
from src.observability.telemetry import instrument_node
from src.retrieval.cross_encoder import CrossEncoderScorer


@dataclass(frozen=True)
class RagDependencies:
    llm: BaseChatModel
    retriever: BaseRetriever
    deep_retriever: BaseRetriever
    parent_documents: dict[str, list[Document]]
    entity_index: dict[str, list[str]]
    cross_encoder: CrossEncoderScorer


def build_rag_graph(*, config: AppConfig, dependencies: RagDependencies):
    """构建项目唯一的 R49c2 主工作流。"""
    graph = StateGraph(RagState)
    features = config.features
    retrieval = config.retrieval
    cross_encoder = config.cross_encoder

    def add(name: str, node) -> None:
        graph.add_node(name, instrument_node(name, node))

    add(
        "plan_question",
        plan_question_node(
            dependencies.llm,
            max_queries=retrieval.max_queries,
            max_documents=retrieval.max_documents,
            adaptive=features.adaptive_planning,
            fixed_document_budget=retrieval.fixed_document_budget,
        ),
    )
    add(
        "retrieve_queries",
        retrieve_queries_node(
            dependencies.retriever,
            max_concurrency=retrieval.query_parallelism,
            deep_retriever=dependencies.deep_retriever,
        ),
    )
    add(
        "expand_entity_links",
        expand_entity_links_node(
            dependencies.parent_documents,
            dependencies.entity_index,
            seed_documents=retrieval.entity_seed_documents,
            max_linked_documents=retrieval.max_linked_documents,
            chunks_per_document=retrieval.entity_chunks_per_document,
        ),
    )
    add(
        "fuse_and_rerank",
        fuse_and_rerank_node(
            llm=dependencies.llm,
            cross_encoder=dependencies.cross_encoder,
            cross_encoder_config=cross_encoder,
            parent_documents=dependencies.parent_documents,
            retrieval=retrieval,
            features=features,
        ),
    )
    add(
        "expand_parents",
        expand_parents_node(
            dependencies.parent_documents,
            retrieval,
            features,
        ),
    )
    add(
        "assess_evidence",
        assess_evidence_node(
            llm=dependencies.llm,
            retrieval=retrieval,
            features=features,
        ),
    )
    add("generate_answer", generate_answer_node(dependencies.llm))
    add("repair_answer", repair_answer_node(dependencies.llm))
    _add_main_edges(
        graph,
        max_retrieval_rounds=retrieval.max_retrieval_rounds,
        followup_enabled=features.evidence_followup,
        repair_enabled=features.answer_repair,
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
