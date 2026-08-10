from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.retrieval.entity_links import (
    build_entity_link_index,
    expand_documents_by_entity_links,
    extract_link_entities,
)
from src.retrieval.lexical_retriever import LocalBM25Retriever, tokenize_technical_text
from src.retrieval.vector_retriever import (
    HybridCandidateRetriever,
    SimilarityCandidateRetriever,
    build_parent_document_store,
    reciprocal_rank_fuse,
)


def test_similarity_candidate_retriever_uses_configured_k() -> None:
    class FakeVectorStore:
        def __init__(self) -> None:
            self.call: dict = {}

        def similarity_search(self, query: str, **kwargs):
            self.call = {"query": query, **kwargs}
            return [Document(page_content="a", metadata={"dsid": "a"})]

    store = FakeVectorStore()
    retriever = SimilarityCandidateRetriever.model_construct(
        vector_store=store,
        candidate_k=30,
    )
    assert retriever.invoke("query")[0].page_content == "a"
    assert store.call == {"query": "query", "k": 30}


def test_technical_tokenizer_keeps_identifier_and_parts() -> None:
    assert tokenize_technical_text("workspace_id v2.1") == [
        "workspace_id",
        "workspace",
        "id",
        "v2.1",
        "v2",
        "1",
    ]


def test_local_bm25_retrieves_exact_technical_identifier() -> None:
    retriever = LocalBM25Retriever(
        documents=[
            Document(
                page_content="The workspace_id controls tenant isolation.",
                metadata={"dsid": "exact", "chunk_id": "exact::0"},
            ),
            Document(
                page_content="Workspace setup and user permissions.",
                metadata={"dsid": "broad", "chunk_id": "broad::0"},
            ),
        ],
        k=2,
    )

    results = retriever.invoke("workspace_id")

    assert results[0].metadata["dsid"] == "exact"
    assert results[0].metadata["retrieval_channels"] == ["bm25"]


def test_hybrid_retriever_fuses_dense_and_bm25_channels() -> None:
    class StaticRetriever(BaseRetriever):
        documents: list[Document]

        def _get_relevant_documents(self, query: str, *, run_manager):
            return self.documents

    shared = Document(page_content="shared", metadata={"dsid": "a", "chunk_id": "a::0"})
    dense_only = Document(
        page_content="dense", metadata={"dsid": "b", "chunk_id": "b::0"}
    )
    bm25_only = Document(
        page_content="bm25", metadata={"dsid": "c", "chunk_id": "c::0"}
    )
    retriever = HybridCandidateRetriever(
        dense_retriever=StaticRetriever(documents=[dense_only, shared]),
        bm25_retriever=StaticRetriever(documents=[bm25_only, shared]),
        candidate_k=3,
        rrf_k=60,
    )

    results = retriever.invoke("query")

    assert results[0].metadata["dsid"] == "a"
    assert results[0].metadata["retrieval_channels"] == ["dense", "bm25"]
    assert results[0].metadata["retrieval_channel_ranks"] == {
        "dense": 2,
        "bm25": 2,
    }


def test_rrf_rewards_documents_retrieved_by_multiple_queries() -> None:
    a1 = Document(page_content="a1", metadata={"dsid": "a", "chunk_id": "a1"})
    a2 = Document(page_content="a2", metadata={"dsid": "a", "chunk_id": "a2"})
    b = Document(page_content="b", metadata={"dsid": "b", "chunk_id": "b1"})
    c = Document(page_content="c", metadata={"dsid": "c", "chunk_id": "c1"})

    fused = reciprocal_rank_fuse(
        [[b, a1], [c, a2]],
        max_documents=3,
        chunks_per_document=2,
        rrf_k=60,
    )

    assert list(fused)[0] == "a"
    assert [document.page_content for document in fused["a"]] == ["a1", "a2"]
    assert fused["a"][0].metadata["document_rrf_rank"] == 1
    assert fused["a"][0].metadata["query_hit_count"] == 2


def test_rrf_reserves_top_documents_for_each_requirement() -> None:
    first = [
        Document(page_content=f"a{i}", metadata={"dsid": f"a{i}", "chunk_id": f"a{i}"})
        for i in range(3)
    ]
    second = [
        Document(page_content=f"b{i}", metadata={"dsid": f"b{i}", "chunk_id": f"b{i}"})
        for i in range(3)
    ]

    fused = reciprocal_rank_fuse(
        [first, second],
        max_documents=4,
        chunks_per_document=1,
        reserved_documents_per_result=2,
    )

    assert list(fused) == ["a0", "b0", "a1", "b1"]


def test_rrf_does_not_reserve_entity_links_for_completeness() -> None:
    base = [
        Document(
            page_content=f"base{i}",
            metadata={"dsid": f"base{i}", "chunk_id": f"base{i}"},
        )
        for i in range(3)
    ]
    entity = [
        Document(
            page_content=f"entity{i}",
            metadata={
                "dsid": f"entity{i}",
                "chunk_id": f"entity{i}",
                "retrieval_slot": "entity_link",
            },
        )
        for i in range(3)
    ]

    fused = reciprocal_rank_fuse(
        [entity, base],
        max_documents=2,
        chunks_per_document=1,
        reserved_documents_per_result=2,
        reserve_entity_link_results=False,
    )

    assert list(fused) == ["base0", "base1"]


def test_bm25_does_not_double_downweight_text_sections() -> None:
    retriever = LocalBM25Retriever(
        documents=[
            Document(
                page_content="origin verification release index",
                metadata={"dsid": "direct", "section": "description"},
            ),
            Document(
                page_content="origin verification release index",
                metadata={"dsid": "notes", "section": "text"},
            ),
        ],
        k=2,
        text_section_weight=0.8,
    )

    results = retriever.invoke("origin verification release index")

    assert [document.metadata["dsid"] for document in results] == [
        "direct",
        "notes",
    ]
    # BM25 不再应用 section 先验（避免与融合层重复降权 0.8×0.8）；
    # 两篇内容相同、section 不同的文档得分应一致，顺序仅由索引 tie-break 决定。
    assert results[0].metadata["bm25_score"] == results[1].metadata["bm25_score"]


def test_entity_link_expansion_finds_documents_sharing_ticket() -> None:
    seed = Document(
        page_content="Root cause tracked in ENG-1234.",
        metadata={"dsid": "seed", "chunk_id": "seed::0"},
    )
    linked = Document(
        page_content="ENG-1234 rollout and mitigation details.",
        metadata={"dsid": "linked", "chunk_id": "linked::0"},
    )
    unrelated = Document(
        page_content="No shared identifier.",
        metadata={"dsid": "other", "chunk_id": "other::0"},
    )
    parents = build_parent_document_store([seed, linked, unrelated])
    index = build_entity_link_index(parents)

    expanded, trace = expand_documents_by_entity_links(
        [seed],
        parents,
        index,
        max_linked_documents=2,
    )

    assert extract_link_entities(seed.page_content) == {"ENG-1234"}
    assert [document.metadata["dsid"] for document in expanded] == ["seed", "linked"]
    assert expanded[1].metadata["retrieval_channels"] == ["entity_link"]
    assert trace == {"linked": ["ENG-1234"]}
    assert extract_link_entities("PR #157 and pr-157") == {"PR-157"}
