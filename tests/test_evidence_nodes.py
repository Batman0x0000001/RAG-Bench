from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.graphs.evidence_nodes import (
    EvidenceStatus,
    _build_followup_tasks,
    followup_identifiers_grounded,
    parse_evidence_assessment,
)
from src.graphs.rerank_nodes import (
    build_fusion_guard_candidates,
)
from tests.rag_test_support import evidence_node
from tests.rag_test_support import judge_state as _judge_state


def test_judge_answer_context_cap_keeps_relevant_and_caps_extras() -> None:
    llm = FakeListChatModel(
        responses=[
            '{"status":"SUFFICIENT","relevant_chunk_ids":["a::0"],'
            '"missing_evidence":[],"follow_up_queries":[]}'
        ]
    )
    state = {
        "question": "What is the exact limit?",
        "plan": {"requirements": ["exact limit"], "retrieval_tasks": []},
        "retrieved_docs": [
            Document(
                page_content=f"content {index}",
                metadata={"dsid": "a", "chunk_id": f"a::{index}"},
            )
            for index in range(8)
        ],
        "executed_queries": [],
        "retrieval_round": 1,
        "model_calls": [],
    }

    result = evidence_node(
        llm,
        retrieval={"answer_context_max_chunks": 4},
    )(state)

    chunk_ids = [document.metadata["chunk_id"] for document in result["answer_docs"]]
    assert chunk_ids[0] == "a::0"  # relevant 永远保留在最前
    assert len(chunk_ids) == 4


def test_strict_judge_parser_rejects_legacy_or_incomplete_payload() -> None:
    try:
        parse_evidence_assessment('{"sufficient":true}')
    except Exception:
        pass
    else:
        raise AssertionError("Legacy Judge payload must not be accepted by R49c2")


def test_followup_tasks_always_include_deep_recall_of_original_question() -> None:
    tasks = _build_followup_tasks(
        question="What is the default pass rate?",
        followups=["What is the exact threshold?", "Where is it configured?"],
        missing=["threshold", "location"],
    )

    assert tasks[0] == {
        "task_id": "deep_recall_1",
        "requirement": "What is the default pass rate?",
        "slot": "deep_recall",
        "query": "What is the default pass rate?",
    }
    assert [task["task_id"] for task in tasks] == [
        "deep_recall_1",
        "follow_up_1",
        "follow_up_2",
    ]
    assert tasks[1]["slot"] == "follow_up"
    assert tasks[1]["requirement"] == "threshold"


def test_followup_tasks_empty_when_no_followups() -> None:
    assert _build_followup_tasks("question", [], []) == []


def test_followup_identifier_hallucination_guard() -> None:
    question = "In the recent observability change for tool invocation tracking, what is the staged rollout schedule and the temporary kill switch name?"
    evidence = (
        "gated behind the experiment flag obs.route_tags_tool_calls; "
        "three days canary then 25% traffic then full rollout."
    )
    # 幻觉 PR 号必须被拒绝（qst_0207 的失败模式）
    assert not followup_identifiers_grounded(
        "What is the staged rollout schedule for the observability change in PR 28564?",
        question,
        evidence,
    )
    # 来自问题/证据的标识符放行
    assert followup_identifiers_grounded(
        "What is the kill switch named obs.route_tags_tool_calls and its rollout schedule?",
        question,
        evidence,
    )
    # 无技术标识符的普通查询放行
    assert followup_identifiers_grounded(
        "Where is the rollout schedule documented?",
        question,
        evidence,
    )


def test_judge_insufficient_with_rejected_followups_still_deep_recalls() -> None:
    llm = FakeListChatModel(
        responses=[
            '{"status":"INSUFFICIENT","relevant_chunk_ids":[],'
            '"missing_evidence":["rollout schedule"],'
            '"follow_up_queries":["What is the rollout schedule in PR 999999?"]}'
        ]
    )
    state = _judge_state()
    state["question"] = (
        "What is the staged rollout schedule for tool invocation tracking?"
    )
    state["plan"]["requirements"] = ["rollout schedule"]
    state["executed_queries"] = []

    result = evidence_node(llm)(state)

    assert result["evidence_status"] == EvidenceStatus.INSUFFICIENT.value
    assert result["can_retry"] is True
    # 幻觉 PR 号查询被拒绝后，退化为原问题深度召回
    assert "PR 999999" not in "\n".join(result["pending_queries"])
    assert state["question"] in result["pending_queries"]


def test_invalid_judge_output_fails_closed_to_unknown_and_followup() -> None:
    llm = FakeListChatModel(responses=["not-json", "still-not-json"])

    state = evidence_node(llm)(_judge_state())

    assert state["evidence_status"] == EvidenceStatus.UNKNOWN.value
    assert state["evidence_sufficient"] is False
    assert state["can_retry"] is True
    assert state["pending_queries"]


def test_judge_fallback_marks_missing_direct_signal_insufficient() -> None:
    llm = FakeListChatModel(responses=["not-json", "still-not-json"])
    state = _judge_state()
    state["question"] = "Which HTTP status code is returned?"
    state["plan"]["requirements"] = ["HTTP status code"]

    result = evidence_node(llm)(state)

    assert result["evidence_status"] == EvidenceStatus.INSUFFICIENT.value
    assert result["evidence_sufficient"] is False
    assert result["can_retry"] is True
    assert result["judge_attempts"][-1]["fallback_reason"] == (
        "deterministic_missing_signals"
    )


def test_no_documents_still_generates_a_conservative_followup() -> None:
    state = _judge_state()
    state["retrieved_docs"] = []

    result = evidence_node(
        FakeListChatModel(responses=["must not be used"])
    )(state)

    assert result["evidence_status"] == EvidenceStatus.INSUFFICIENT.value
    assert result["evidence_sufficient"] is False
    assert result["can_retry"] is True
    assert result["pending_queries"]


def test_fusion_guard_collects_channel_and_document_candidates() -> None:
    groups = {
        dsid: [
            Document(
                page_content=(dsid + " evidence ") * 100,
                metadata={"dsid": dsid, "chunk_id": f"{dsid}::0"},
            )
        ]
        for dsid in ("primary", "document-guard", "channel-guard")
    }
    state = {
        "retrieval_stage_history": [
            {
                "stages": {
                    "channel_fusion": [
                        {"dsid": "primary"},
                        {"dsid": "channel-guard"},
                    ]
                }
            }
        ]
    }

    documents, trace = build_fusion_guard_candidates(
        state,
        groups,
        selected_ids=["primary"],
        top_k=2,
        chunk_chars=80,
    )

    assert {document.metadata["dsid"] for document in documents} == {
        "channel-guard",
        "document-guard",
    }
    assert all(len(document.page_content) == 80 for document in documents)
    assert trace["candidate_document_ids"] == [
        "channel-guard",
        "document-guard",
    ]


def test_guarded_judge_promotes_only_relevant_parent_document() -> None:
    primary = Document(
        page_content="primary full evidence",
        metadata={"dsid": "primary", "chunk_id": "primary::0"},
    )
    relevant_guard = Document(
        page_content="relevant guard excerpt",
        metadata={
            "dsid": "guard-1",
            "chunk_id": "guard-1::0",
            "fusion_guard_candidate": True,
        },
    )
    irrelevant_guard = Document(
        page_content="irrelevant guard excerpt",
        metadata={
            "dsid": "guard-2",
            "chunk_id": "guard-2::0",
            "fusion_guard_candidate": True,
        },
    )
    state = {
        **_judge_state(),
        "retrieved_docs": [primary, relevant_guard, irrelevant_guard],
        "answer_docs": [primary],
        "selected_document_ids": ["primary"],
        "document_ids": ["primary"],
        "guard_documents": [relevant_guard, irrelevant_guard],
        "guard_parent_documents": [
            Document(
                page_content="guard-1 complete parent evidence",
                metadata={"dsid": "guard-1", "chunk_id": "guard-1::0"},
            ),
            Document(
                page_content="guard-2 complete parent evidence",
                metadata={"dsid": "guard-2", "chunk_id": "guard-2::0"},
            ),
        ],
        "fusion_guard_history": [
            {
                "candidate_document_ids": ["guard-1", "guard-2"],
                "promoted_document_ids": [],
            }
        ],
    }
    llm = FakeListChatModel(
        responses=[
            '{"status":"SUFFICIENT","relevant_chunk_ids":['
            '"primary::0","guard-1::0"],"missing_evidence":[],'
            '"follow_up_queries":[]}'
        ]
    )

    result = evidence_node(
        llm,
        retrieval={"fusion_guard_max_promotions": 1},
        features={"fusion_rank_guard": True},
    )(state)

    assert result["selected_document_ids"] == ["primary", "guard-1"]
    assert result["fusion_guard_history"][-1]["promoted_document_ids"] == [
        "guard-1"
    ]
    assert {document.metadata["dsid"] for document in result["answer_docs"]} == {
        "primary",
        "guard-1",
    }
    assert any(
        document.page_content == "guard-1 complete parent evidence"
        for document in result["answer_docs"]
    )
