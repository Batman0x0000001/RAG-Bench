from __future__ import annotations

from langchain_core.documents import Document

from src.graphs.node_utils import (
    apply_direct_evidence_guardrail,
    format_candidates,
    format_retrieval_guidance,
    parse_coverage_document_ids,
)
from src.graphs.rerank_nodes import merge_candidate_archives


def test_coverage_selection_preserves_each_requirement() -> None:
    groups = {
        "noise": [Document(page_content="noise", metadata={"retrieval_task_ids": []})],
        "a": [Document(page_content="a", metadata={"retrieval_task_ids": ["r1"]})],
        "b": [Document(page_content="b", metadata={"retrieval_task_ids": ["r2"]})],
    }
    tasks = [
        {"task_id": "r1", "requirement": "first", "slot": "general", "query": "a"},
        {"task_id": "r2", "requirement": "second", "slot": "general", "query": "b"},
    ]

    selected = parse_coverage_document_ids(
        '{"document_ids":["noise"]}',
        groups,
        tasks,
        strategy="multi_document",
        source_scope="multiple_sources",
        budget=2,
        minimum=2,
    )

    assert set(selected) == {"a", "b"}


def test_coverage_selection_reuses_one_document_for_all_requirements() -> None:
    groups = {
        "complete": [
            Document(
                page_content="covers both states",
                metadata={"retrieval_task_ids": ["r1", "r2"]},
            )
        ],
        "extra": [Document(page_content="analogous behavior", metadata={})],
    }
    tasks = [
        {"task_id": "r1", "requirement": "null", "slot": "general", "query": "null"},
        {"task_id": "r2", "requirement": "omitted", "slot": "general", "query": "omitted"},
    ]

    selected = parse_coverage_document_ids(
        '{"document_ids":["complete","extra"],"coverage":['
        '{"task_id":"r1","document_ids":["complete"]},'
        '{"task_id":"r2","document_ids":["complete"]}]}',
        groups,
        tasks,
        strategy="multi_document",
        source_scope="multiple_sources",
        budget=2,
        minimum=2,
    )

    assert selected == ["complete"]


def test_candidate_archive_prefers_current_round_documents() -> None:
    previous = {
        "gold": [Document(page_content="gold", metadata={"chunk_id": "gold::0"})]
    }
    current = {
        "new": [Document(page_content="new", metadata={"chunk_id": "new::0"})],
    }

    merged = merge_candidate_archives(previous, current, max_documents=2)

    # 当前轮候选是主真值，旧轮独有候选只在容量允许时保留
    assert list(merged) == ["new", "gold"]


def test_candidate_archive_merges_previous_chunks_without_overflow() -> None:
    previous = {
        "gold": [
            Document(page_content="old chunk", metadata={"chunk_id": "gold::0"}),
            Document(page_content="old extra", metadata={"chunk_id": "gold::1"}),
        ],
        "stale": [
            Document(page_content="stale", metadata={"chunk_id": "stale::0"})
        ],
    }
    current = {
        "gold": [Document(page_content="fresh", metadata={"chunk_id": "gold::0"})],
    }

    merged = merge_candidate_archives(previous, current, max_documents=2)

    # 当前轮候选优先；同 dsid 旧 chunk 追加为补充证据；旧轮独有候选在容量内保留
    assert list(merged) == ["gold", "stale"]
    assert [document.page_content for document in merged["gold"]] == [
        "fresh",
        "old extra",
    ]


def test_candidate_format_prioritizes_direct_time_evidence() -> None:
    overview = Document(
        page_content="General batching migration guidance.",
        metadata={
            "dsid": "a",
            "document_rrf_rank": 1,
            "query_hit_count": 2,
            "retrieval_channels": ["dense"],
            "retrieval_task_ids": ["r1"],
        },
    )
    direct = Document(
        page_content="Dedicated defaults to 10ms and Hosted defaults to 5ms.",
        metadata={
            "dsid": "a",
            "document_rrf_rank": 1,
            "query_hit_count": 2,
            "retrieval_channels": ["bm25"],
            "retrieval_task_ids": ["r1"],
        },
    )

    formatted = format_candidates(
        {"a": [overview, direct]},
        chunk_chars=800,
        question="What is the default wait time?",
        requirements=["Compare Dedicated and Hosted"],
    )

    assert formatted.index("10ms") < formatted.index("General batching")
    assert "Retrieval channels: bm25, dense" in formatted
    assert "Task matches: r1" in formatted


def test_direct_evidence_guardrail_recovers_time_value() -> None:
    groups = {
        "gold": [Document(page_content="Dedicated 10ms; Hosted 5ms.")],
        "wrong": [Document(page_content="Migration from max_wait_ms.")],
    }

    selected, reason = apply_direct_evidence_guardrail(
        "What is the default wait time for each tier?",
        strategy="single",
        budget=1,
        groups=groups,
        selected_ids=["wrong"],
    )

    assert selected == ["gold"]
    assert reason == "direct_evidence:time_value"


def test_time_limit_context_does_not_request_a_time_value() -> None:
    groups = {
        "gold": [Document(page_content="Added metric stream.timebox_finalized.")],
        "wrong": [Document(page_content="The default timebox is 30 seconds.")],
    }

    selected, reason = apply_direct_evidence_guardrail(
        "What is the metric name for sessions finalized due to the time limit?",
        strategy="single",
        budget=1,
        groups=groups,
        selected_ids=["gold"],
    )

    assert selected == ["gold"]
    assert reason is None


def test_direct_evidence_guardrail_recovers_three_named_modes() -> None:
    groups = {
        "selected": [Document(page_content="Preferred precision: fp32, bf16, int8.")],
        "unrelated": [
            Document(
                page_content=(
                    "KVPrefetchAdapter supports three modes: exact-layout, "
                    "dequant-inline, and universal."
                )
            )
        ],
        "gold": [
            Document(
                page_content=(
                    "The runtime precision toggle has three modes: strict (fp32), "
                    "balanced (fp16 with validators), and aggressive (fp16/int8 "
                    "once warmed)."
                )
            )
        ],
    }

    selected, reason = apply_direct_evidence_guardrail(
        "What are the three runtime precision settings and what does each allow?",
        strategy="single",
        budget=1,
        groups=groups,
        selected_ids=["selected"],
    )

    assert selected == ["gold"]
    assert reason == "direct_evidence:three_item_enumeration"


def test_retrieval_guidance_drops_overridden_llm_reason() -> None:
    guidance = format_retrieval_guidance(
        {
            "rerank_history": [
                {
                    "selection_reason": "The wrong tolerant-schema document is best.",
                    "guardrail_reason": "direct_evidence:http_status",
                }
            ]
        }
    )

    assert "wrong tolerant-schema" not in guidance
    assert "http_status" in guidance


def test_retrieval_guidance_keeps_unoverridden_reason() -> None:
    guidance = format_retrieval_guidance(
        {
            "rerank_history": [
                {
                    "selection_reason": "Both omitted and unset values use defaults.",
                    "guardrail_reason": None,
                }
            ]
        }
    )

    assert guidance == "Both omitted and unset values use defaults."


def test_direct_evidence_guardrail_requires_http_context() -> None:
    groups = {
        "gold": [Document(page_content="We return a 422 structured error payload.")],
        "wrong": [Document(page_content="612 additions and 174 deletions.")],
    }

    selected, reason = apply_direct_evidence_guardrail(
        "What HTTP status does schema validation return?",
        strategy="single",
        budget=1,
        groups=groups,
        selected_ids=["wrong"],
    )

    assert selected == ["gold"]
    assert reason == "direct_evidence:http_status"


def test_direct_evidence_guardrail_does_not_override_semantic_strategy() -> None:
    groups = {
        "gold": [Document(page_content="We return HTTP status 422.")],
        "selected": [Document(page_content="Schema validation behavior.")],
    }

    selected, reason = apply_direct_evidence_guardrail(
        "What HTTP status does validation return?",
        strategy="semantic",
        budget=1,
        groups=groups,
        selected_ids=["selected"],
    )

    assert selected == ["selected"]
    assert reason is None
