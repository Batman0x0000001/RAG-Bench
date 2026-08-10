from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.graphs.evidence_nodes import EvidenceStatus
from src.retrieval.vector_retriever import build_parent_document_store
from tests.rag_test_support import StaticRetriever, build_test_graph, graph_config


def test_main_graph_retries_unknown_then_refuses_with_node_telemetry() -> None:
    document = Document(
        page_content="Ambiguous evidence.",
        metadata={"dsid": "a", "chunk_id": "a::0"},
    )
    retriever = StaticRetriever(documents=[document])
    llm = FakeListChatModel(
        responses=[
            '{"strategy":"single","requirements":["exact value"]}',
            '{"document_ids":["a"]}',
            "invalid judge",
            "invalid retry",
            '{"document_ids":["a"]}',
            "invalid judge again",
            "invalid retry again",
        ]
    )
    config = graph_config(
        retrieval={
            "max_queries": 5,
            "max_documents": 10,
            "candidate_documents": 10,
            "max_retrieval_rounds": 2,
        },
        features={
            "adaptive_planning": True,
            "llm_rerank": True,
            "parent_expansion": True,
            "evidence_followup": True,
            "answer_repair": True,
        },
    )
    graph = build_test_graph(
        retriever,
        llm,
        build_parent_document_store([document]),
        config,
    )

    state = graph.invoke({"question": "What is the exact value?"})

    assert state["retrieval_round"] == 2
    assert state["evidence_status"] == EvidenceStatus.UNKNOWN.value
    assert "insufficient" in state["answer"].lower()
    assert state["answer_repaired"] is False
    assert {event["node"] for event in state["node_metrics"]} >= {
        "plan_question",
        "retrieve_queries",
        "assess_evidence",
        "generate_answer",
    }
