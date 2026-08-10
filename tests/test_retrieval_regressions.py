from __future__ import annotations

from langchain_core.documents import Document

from src.graphs.rerank_nodes import _enrich_rerank_chunks
from src.graphs.retrieval_nodes import (
    expand_parents_node,
    expand_selected_documents_query_aware,
)
from tests.rag_test_support import graph_config


def test_query_aware_parent_expansion_selects_deep_relevant_chunk() -> None:
    selected = Document(
        page_content="partial evidence",
        metadata={"dsid": "gold", "chunk_id": "gold::0"},
    )
    parent_chunks = [
        Document(
            page_content="Overview of unrelated batching migration.",
            metadata={"dsid": "gold", "chunk_id": "gold::1"},
        ),
        Document(
            page_content="The exact version 3.2.1 is enabled by --fast.",
            metadata={"dsid": "gold", "chunk_id": "gold::2"},
        ),
    ]

    expanded = expand_selected_documents_query_aware(
        ["gold"],
        {"gold": [selected]},
        {"gold": [*parent_chunks, selected]},
        question="Which flag enables version 3.2.1?",
        requirements=["flag"],
        max_parent_chunks=2,
    )

    # 旧逻辑按存储顺序取 doc::0 + doc::1；新逻辑必须 doc::0 + doc::2
    assert [document.metadata["chunk_id"] for document in expanded] == [
        "gold::0",
        "gold::2",
    ]


def test_parent_enrichment_orders_extra_chunks_by_relevance() -> None:
    selected = Document(
        page_content="partial evidence",
        metadata={"dsid": "gold", "chunk_id": "gold::0"},
    )
    parent_chunks = [
        Document(
            page_content="Overview of unrelated batching migration.",
            metadata={"dsid": "gold", "chunk_id": "gold::1"},
        ),
        Document(
            page_content="The exact default limit is 10 MiB per file.",
            metadata={"dsid": "gold", "chunk_id": "gold::2"},
        ),
    ]

    enriched = _enrich_rerank_chunks(
        {"gold": [selected]},
        {"gold": [*parent_chunks, selected]},
        ["gold"],
        max_chunks=3,
        question="What is the default file upload size limit?",
        requirements=["default file upload size limit"],
    )

    # 已命中 chunk 保持原位，补充 chunk 按相关性排序（答案 chunk 优先于无关总览）
    assert [document.metadata["chunk_id"] for document in enriched["gold"]] == [
        "gold::0",
        "gold::2",
        "gold::1",
    ]


def test_guard_parent_content_is_hidden_until_promotion() -> None:
    primary = Document(
        page_content="primary chunk",
        metadata={"dsid": "primary", "chunk_id": "primary::0"},
    )
    guard_chunk = Document(
        page_content="guard full candidate chunk",
        metadata={"dsid": "guard", "chunk_id": "guard::0"},
    )
    guard_excerpt = Document(
        page_content="guard short excerpt",
        metadata={
            "dsid": "guard",
            "chunk_id": "guard::0",
            "fusion_guard_candidate": True,
        },
    )
    state = {
        "retrieval_round": 1,
        "selected_document_ids": ["primary"],
        "candidate_groups": {
            "primary": [primary],
            "guard": [guard_chunk],
        },
        "guard_documents": [guard_excerpt],
    }
    parent_documents = {
        "primary": [primary],
        "guard": [
            guard_chunk,
            Document(
                page_content="guard hidden parent detail",
                metadata={"dsid": "guard", "chunk_id": "guard::1"},
            ),
        ],
    }

    config = graph_config(
        retrieval={"max_parent_chunks": 8},
        features={"parent_expansion": True, "fusion_rank_guard": True},
    )
    result = expand_parents_node(
        parent_documents,
        config.retrieval,
        config.features,
    )(state)

    assert [document.page_content for document in result["retrieved_docs"]] == [
        "primary chunk",
        "guard short excerpt",
    ]
    assert any(
        document.page_content == "guard hidden parent detail"
        for document in result["guard_parent_documents"]
    )
