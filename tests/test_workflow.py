from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.graphs.evidence_nodes import (
    EvidenceStatus,
)
from src.retrieval.vector_retriever import build_parent_document_store
from tests.rag_test_support import (
    StaticRetriever,
    build_test_graph,
    graph_config,
)


def test_guarded_rerank_graph_promotes_a_protected_document() -> None:
    primary = Document(
        page_content="Similar but incomplete evidence.",
        metadata={"dsid": "primary", "chunk_id": "primary::0"},
    )
    protected = Document(
        page_content="The exact limit is 10 MiB.",
        metadata={"dsid": "protected", "chunk_id": "protected::0"},
    )
    retriever = StaticRetriever(documents=[primary, protected])
    llm = FakeListChatModel(
        responses=[
            '{"strategy":"single","requirements":["exact limit"]}',
            '{"document_ids":["primary"],"coverage":['
            '{"task_id":"r1","document_ids":["primary"]}]}',
            '{"status":"SUFFICIENT","relevant_chunk_ids":['
            '"protected::0"],"missing_evidence":[],"follow_up_queries":[]}',
            "The exact limit is 10 MiB.",
        ]
    )
    config = graph_config(
        retrieval={
            "max_queries": 5,
            "max_documents": 10,
            "candidate_documents": 10,
            "fusion_guard_top_k": 6,
            "fusion_guard_max_promotions": 2,
            "fusion_guard_chunk_chars": 800,
            "max_retrieval_rounds": 2,
        },
        features={
            "adaptive_planning": True,
            "llm_rerank": True,
            "fusion_rank_guard": True,
            "parent_expansion": True,
            "evidence_followup": True,
            "answer_repair": True,
        },
    )
    graph = build_test_graph(
        retriever,
        llm,
        build_parent_document_store([primary, protected]),
        config,
    )

    state = graph.invoke({"question": "What is the exact limit?"})

    assert state["evidence_status"] == EvidenceStatus.SUFFICIENT.value
    assert state["selected_document_ids"] == ["primary", "protected"]
    assert state["fusion_guard_history"][-1]["promoted_document_ids"] == [
        "protected"
    ]
    assert state["answer"] == "The exact limit is 10 MiB."
