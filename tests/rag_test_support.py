from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.config import AppConfig, load_config
from src.graphs.evidence_nodes import assess_evidence_node
from src.graphs.rerank_nodes import fuse_and_rerank_node
from src.graphs.workflow import RagDependencies, build_rag_graph


def graph_config(
    *,
    retrieval: dict[str, object] | None = None,
    features: dict[str, object] | None = None,
) -> AppConfig:
    raw = load_config().model_dump()
    raw["retrieval"].update(retrieval or {})
    raw["features"].update(features or {})
    return AppConfig.model_validate(raw)


class GraphCrossEncoder:
    status = "success"
    last_error = None
    last_latency_ms = 1.0
    last_scored_count = 0

    def score_documents(self, question, documents_by_dsid):
        self.last_scored_count = len(documents_by_dsid)
        return {dsid: 1.0 for dsid in documents_by_dsid}


class StaticRetriever(BaseRetriever):
    documents: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager):
        return self.documents


def judge_state() -> dict:
    document = Document(
        page_content="The exact limit is 10 MiB.",
        metadata={"dsid": "gold", "chunk_id": "gold::description::0"},
    )
    return {
        "question": "What is the exact limit?",
        "plan": {
            "requirements": ["exact limit"],
            "retrieval_tasks": [],
        },
        "retrieved_docs": [document],
        "executed_queries": ["What is the exact limit?"],
        "retrieval_round": 1,
        "model_calls": [],
    }


def evidence_node(
    llm,
    *,
    retrieval: dict[str, object] | None = None,
    features: dict[str, object] | None = None,
):
    config = graph_config(retrieval=retrieval, features=features)
    return assess_evidence_node(
        llm=llm,
        retrieval=config.retrieval,
        features=config.features,
    )


def rerank_node(
    llm,
    scorer,
    *,
    retrieval: dict[str, object] | None = None,
    features: dict[str, object] | None = None,
    cross_encoder: dict[str, object] | None = None,
    parent_documents: dict[str, list[Document]] | None = None,
):
    config = graph_config(retrieval=retrieval, features=features)
    if cross_encoder:
        config = config.model_copy(
            update={
                "cross_encoder": config.cross_encoder.model_copy(update=cross_encoder)
            }
        )
    return fuse_and_rerank_node(
        llm=llm,
        cross_encoder=scorer,
        cross_encoder_config=config.cross_encoder,
        parent_documents=parent_documents or {},
        retrieval=config.retrieval,
        features=config.features,
    )


def build_test_graph(
    retriever,
    llm,
    parent_documents,
    config,
    entity_index=None,
):
    return build_rag_graph(
        config=config,
        dependencies=RagDependencies(
            llm=llm,
            retriever=retriever,
            deep_retriever=retriever,
            parent_documents=parent_documents,
            entity_index=entity_index or {},
            cross_encoder=GraphCrossEncoder(),
        ),
    )
