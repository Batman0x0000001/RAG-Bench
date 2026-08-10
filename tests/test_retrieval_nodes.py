from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.graphs.node_utils import format_query_aware_evidence, select_answer_context
from src.retrieval.vector_retriever import HybridCandidateRetriever
from tests.rag_test_support import (
    StaticRetriever,
)


def test_query_aware_evidence_window_finds_late_answer() -> None:
    content = (
        "Metadata block: " + "x" * 2000
        + "\n\nThe exact default is 10 MiB and the --limit flag is enabled."
    )
    document = Document(
        page_content=content,
        metadata={"chunk_id": "a::0", "dsid": "a"},
    )

    evidence = format_query_aware_evidence(
        [document],
        "What is the default upload size limit and its flag?",
        ["default upload size limit"],
        1500,
    )

    # 不是固定前缀截断：答案位于后部也必须出现在 Judge 证据里
    assert "10 MiB" in evidence
    assert "--limit" in evidence
    assert evidence.index("10 MiB") > 0


def test_answer_context_keeps_relevant_then_caps_extras() -> None:
    documents = [
        Document(page_content=f"content {index}", metadata={"chunk_id": f"c{index}"})
        for index in range(6)
    ]

    selected = select_answer_context(
        documents,
        ["c1", "c3"],
        max_chunks=4,
    )

    assert [document.metadata["chunk_id"] for document in selected] == [
        "c1",
        "c3",
        "c0",
        "c2",
    ]


def test_answer_context_never_drops_relevant_chunks() -> None:
    documents = [
        Document(page_content=f"content {index}", metadata={"chunk_id": f"c{index}"})
        for index in range(8)
    ]
    relevant = ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]

    selected = select_answer_context(documents, relevant, max_chunks=4)

    # relevant 超过 cap 时全部保留（允许略超），非 relevant 全部丢弃
    assert [document.metadata["chunk_id"] for document in selected] == relevant


def test_answer_context_dedups_chunk_ids() -> None:
    documents = [
        Document(page_content="first", metadata={"chunk_id": "c0"}),
        Document(page_content="duplicate", metadata={"chunk_id": "c0"}),
        Document(page_content="other", metadata={"chunk_id": "c1"}),
    ]

    selected = select_answer_context(documents, ["c0"], max_chunks=3)

    assert [document.metadata["chunk_id"] for document in selected] == ["c0", "c1"]


def test_hybrid_retriever_preserves_channel_union_and_fusion_trace() -> None:
    dense = StaticRetriever(
        documents=[
            Document(page_content="dense", metadata={"dsid": "a", "chunk_id": "a::0"})
        ]
    )
    bm25 = StaticRetriever(
        documents=[
            Document(page_content="bm25", metadata={"dsid": "b", "chunk_id": "b::0"})
        ]
    )
    retriever = HybridCandidateRetriever(
        dense_retriever=dense,
        bm25_retriever=bm25,
        candidate_k=10,
        mode="rrf",
    )

    documents = retriever.invoke("query")
    trace = documents[0].metadata["_retrieval_trace"]

    assert [row["dsid"] for row in trace["stages"]["dense"]] == ["a"]
    assert [row["dsid"] for row in trace["stages"]["bm25"]] == ["b"]
    assert {row["dsid"] for row in trace["stages"]["union"]} == {"a", "b"}
    assert {row["dsid"] for row in trace["stages"]["channel_fusion"]} == {"a", "b"}


def test_dense_only_does_not_call_bm25() -> None:
    class FailingRetriever(BaseRetriever):
        def _get_relevant_documents(self, query: str, *, run_manager):
            raise AssertionError("disabled channel was invoked")

    dense = StaticRetriever(
        documents=[
            Document(page_content="dense", metadata={"dsid": "a", "chunk_id": "a::0"})
        ]
    )
    retriever = HybridCandidateRetriever(
        dense_retriever=dense,
        bm25_retriever=FailingRetriever(),
        mode="dense",
    )

    assert retriever.invoke("query")[0].metadata["dsid"] == "a"
