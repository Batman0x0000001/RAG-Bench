from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.graphs.answer_nodes import route_after_generation
from src.graphs.evidence_nodes import route_after_assessment
from src.graphs.node_utils import (
    prioritize_evidence_documents,
)
from src.retrieval.entity_links import (
    build_entity_link_index,
)
from src.retrieval.vector_retriever import (
    SimilarityCandidateRetriever,
    build_parent_document_store,
)
from tests.rag_test_support import build_test_graph, graph_config


def test_evidence_route_is_bounded() -> None:
    state = {
        "evidence_sufficient": False,
        "can_retry": True,
        "pending_queries": ["follow up"],
        "retrieval_round": 1,
    }
    assert route_after_assessment(state, max_retrieval_rounds=2) == "retrieve_queries"
    state["retrieval_round"] = 2
    assert route_after_assessment(state, max_retrieval_rounds=2) == "generate_answer"


def test_evidence_prioritization_keeps_parent_context() -> None:
    first = Document(page_content="first", metadata={"chunk_id": "a"})
    second = Document(page_content="second", metadata={"chunk_id": "b"})

    prioritized = prioritize_evidence_documents([first, second], ["b"])

    assert [document.page_content for document in prioritized] == ["second", "first"]


def test_langchain_components_run_inside_unified_langgraph() -> None:
    class FakeVectorStore:
        def similarity_search(self, query: str, **kwargs):
            return [
                Document(
                    page_content="The limit is 10 MiB.",
                    metadata={
                        "dsid": "a",
                        "chunk_id": "a::description::0",
                        "title": "Upload limit",
                    },
                )
            ]

    retriever = SimilarityCandidateRetriever.model_construct(
        vector_store=FakeVectorStore(),
        candidate_k=10,
    )
    llm = FakeListChatModel(
        responses=[
            '{"strategy":"single","queries":[],"document_budget":1,"requirements":["limit"]}',
            '{"document_ids":["a"]}',
            '{"status":"SUFFICIENT","relevant_chunk_ids":["a::description::0"],"missing_evidence":[],"follow_up_queries":[]}',
            "The limit is 10 MiB.",
        ]
    )
    graph = build_test_graph(
        retriever,
        llm,
        build_parent_document_store(retriever.invoke("seed")),
        graph_config(
            retrieval={
                "max_queries": 5,
                "max_documents": 10,
                "candidate_documents": 10,
                "max_retrieval_rounds": 2,
            },
            features={"answer_repair": True, "evidence_followup": True},
        ),
    )

    state = graph.invoke({"question": "What is the upload limit?"})

    assert state["answer"] == "The limit is 10 MiB."
    assert state["document_ids"] == ["a"]
    assert state["executed_queries"] == ["What is the upload limit?"]


def test_graph_repairs_answer_that_conflicts_with_sufficient_evidence() -> None:
    class FakeVectorStore:
        def similarity_search(self, query: str, **kwargs):
            return [
                Document(
                    page_content=(
                        "Explicit null is unset and falls back to model defaults."
                    ),
                    metadata={
                        "dsid": "a",
                        "chunk_id": "a::discussion::0",
                        "title": "Parameter normalization",
                    },
                )
            ]

    retriever = SimilarityCandidateRetriever.model_construct(
        vector_store=FakeVectorStore(),
        candidate_k=10,
    )
    llm = FakeListChatModel(
        responses=[
            '{"strategy":"single","source_scope":"single_source",'
            '"requirements":["null and omission behavior"]}',
            '{"document_ids":["a"]}',
            '{"status":"SUFFICIENT","relevant_chunk_ids":["a::discussion::0"],'
            '"missing_evidence":[],"follow_up_queries":[]}',
            "The provided context does not specify omission behavior.",
            "Null and omission are both unset and fall back to model defaults.",
        ]
    )
    graph = build_test_graph(
        retriever,
        llm,
        build_parent_document_store(retriever.invoke("seed")),
        graph_config(
            retrieval={
                "max_queries": 5,
                "max_documents": 10,
                "candidate_documents": 10,
            },
            features={"answer_repair": True, "evidence_followup": True},
        ),
    )

    state = graph.invoke({"question": "How do null and omission differ?"})

    assert route_after_generation(
        {"evidence_sufficient": True, "answer": "The context does not specify it."}
    ) == "repair_answer"
    assert state["original_answer"] == (
        "The provided context does not specify omission behavior."
    )
    assert state["answer"] == (
        "Null and omission are both unset and fall back to model defaults."
    )
    assert state["answer_repaired"] is True


def test_langgraph_expands_linked_entities_between_retrieval_and_rerank() -> None:
    class FakeVectorStore:
        def similarity_search(self, query: str, **kwargs):
            return [
                Document(
                    page_content="Incident references ENG-1234.",
                    metadata={"dsid": "seed", "chunk_id": "seed::0", "title": "Seed"},
                )
            ]

    seed = Document(
        page_content="Incident references ENG-1234.",
        metadata={"dsid": "seed", "chunk_id": "seed::0", "title": "Seed"},
    )
    linked = Document(
        page_content="ENG-1234 contains the rollout answer.",
        metadata={"dsid": "linked", "chunk_id": "linked::0", "title": "Linked"},
    )
    parents = build_parent_document_store([seed, linked])
    retriever = SimilarityCandidateRetriever.model_construct(
        vector_store=FakeVectorStore(),
        candidate_k=10,
    )
    llm = FakeListChatModel(
        responses=[
            '{"strategy":"multi_document","source_scope":"multiple_sources",'
            '"document_budget":2,"requirements":["rollout"],'
            '"retrieval_tasks":[{"requirement":"rollout","slot":"general",'
            '"query":"ENG-1234 rollout"}]}',
            '{"document_ids":["linked"],"coverage":['
            '{"task_id":"r1","document_ids":["linked"]}]}',
            '{"status":"SUFFICIENT","relevant_chunk_ids":["linked::0"],'
            '"missing_evidence":[],"follow_up_queries":[]}',
            "linked answer",
        ]
    )
    graph = build_test_graph(
        retriever,
        llm,
        parents,
        graph_config(
            retrieval={"max_queries": 10, "candidate_documents": 10},
            features={"answer_repair": True, "evidence_followup": True},
        ),
        entity_index=build_entity_link_index(parents),
    )

    state = graph.invoke({"question": "What was the rollout?"})

    assert state["document_ids"][0] == "linked"
    assert state["entity_expansions"][0]["linked_documents"] == {
        "linked": ["ENG-1234"]
    }
    assert state["executed_tasks"][0]["task_id"] == "r1"
    assert [document.metadata["dsid"] for document in state["query_results"][0]] == [
        "seed"
    ]
    assert state["query_results"][1][0].metadata["dsid"] == "linked"
    assert state["answer"] == "linked answer"


def test_unified_graph_runs_bounded_follow_up_retrieval() -> None:
    class FakeVectorStore:
        def similarity_search(self, query: str, **kwargs):
            dsid = "b" if query == "follow up detail" else "a"
            return [
                Document(
                    page_content=f"evidence {dsid}",
                    metadata={
                        "dsid": dsid,
                        "chunk_id": f"{dsid}::description::0",
                        "title": dsid,
                    },
                )
            ]

    retriever = SimilarityCandidateRetriever.model_construct(
        vector_store=FakeVectorStore(),
        candidate_k=10,
    )
    parent_documents = build_parent_document_store(
        retriever.batch(["original", "follow up detail"])
        [0]
        + retriever.batch(["follow up detail"])[0]
    )
    llm = FakeListChatModel(
        responses=[
            '{"strategy":"semantic","queries":["alternate wording"],'
            '"document_budget":2,"requirements":["detail"]}',
            '{"document_ids":["a"]}',
            '{"status":"INSUFFICIENT","relevant_chunk_ids":["a::description::0"],'
            '"missing_evidence":["detail"],"follow_up_queries":["follow up detail"]}',
            '{"document_ids":["b","a"]}',
            '{"status":"SUFFICIENT","relevant_chunk_ids":["b::description::0"],'
            '"missing_evidence":[],"follow_up_queries":[]}',
            "combined answer",
        ]
    )
    graph = build_test_graph(
        retriever,
        llm,
        parent_documents,
        graph_config(
            retrieval={
                "max_queries": 5,
                "max_documents": 10,
                "candidate_documents": 10,
                "max_retrieval_rounds": 2,
            },
            features={"answer_repair": True, "evidence_followup": True},
        ),
    )

    state = graph.invoke({"question": "original"})

    assert state["answer"] == "combined answer"
    assert state["retrieval_round"] == 2
    assert state["executed_queries"] == [
        "original",
        "alternate wording",
        "original",
        "follow up detail",
    ]
    assert state["document_ids"] == ["b", "a"]
