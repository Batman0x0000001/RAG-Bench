from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.graphs.evidence_nodes import EvidenceStatus
from tests.rag_test_support import evidence_node
from tests.rag_test_support import judge_state as _judge_state


def test_judge_without_context_cap_keeps_all_documents() -> None:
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
                page_content="The exact limit is 10 MiB.",
                metadata={"dsid": "a", "chunk_id": "a::0"},
            ),
            Document(
                page_content="extra parent context",
                metadata={"dsid": "a", "chunk_id": "a::1"},
            ),
        ],
        "executed_queries": [],
        "retrieval_round": 1,
        "model_calls": [],
    }

    result = evidence_node(llm)(state)

    # 默认未开启 cap 时保持兼容行为：所有文档都进入 answer context
    assert len(result["answer_docs"]) == 2


def test_judge_retry_can_recover_valid_structured_output() -> None:
    llm = FakeListChatModel(
        responses=[
            "not-json",
            '{"status":"SUFFICIENT","relevant_chunk_ids":['
            '"gold::description::0"],"missing_evidence":[],"follow_up_queries":[]}',
        ]
    )

    state = evidence_node(llm)(_judge_state())

    assert state["evidence_status"] == EvidenceStatus.SUFFICIENT.value
    assert state["evidence_sufficient"] is True
    assert len(state["judge_attempts"]) == 2
    assert len(state["model_calls"]) == 2


def test_main_judge_receives_the_full_answer_evidence(monkeypatch) -> None:
    tail_marker = "PHASED_ROLLOUT_DETAILS_AT_DOCUMENT_END"
    state = _judge_state()
    state["retrieved_docs"][0].page_content = "x" * 2_500 + tail_marker
    captured: dict[str, str] = {}

    def fake_invoke_text_model(llm, prompt, **kwargs):
        captured["prompt"] = str(prompt)
        return (
            '{"status":"SUFFICIENT","relevant_chunk_ids":['
            '"gold::description::0"],"missing_evidence":[],"follow_up_queries":[]}',
            [],
        )

    monkeypatch.setattr(
        "src.graphs.evidence_nodes.invoke_text_model",
        fake_invoke_text_model,
    )

    result = evidence_node(FakeListChatModel(responses=[]))(state)

    assert result["evidence_status"] == EvidenceStatus.SUFFICIENT.value
    assert tail_marker in captured["prompt"]
