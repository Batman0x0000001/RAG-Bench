from __future__ import annotations

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.graphs.answer_nodes import generate_answer_node, route_after_generation
from src.graphs.evidence_nodes import (
    EvidenceStatus,
)
from tests.rag_test_support import judge_state as _judge_state


def test_unknown_evidence_refuses_without_calling_generator_or_repair() -> None:
    llm = FakeListChatModel(responses=["must not be used"])
    state = {
        **_judge_state(),
        "evidence_status": EvidenceStatus.UNKNOWN.value,
        "evidence_sufficient": False,
        "missing_evidence": ["exact limit"],
    }

    result = generate_answer_node(llm)(state)

    assert "insufficient" in result["answer"].lower()
    assert result["answer_repaired"] is False
    assert result.get("model_calls", []) == []
    assert route_after_generation(result) == "end"


def test_insufficient_evidence_refuses_without_calling_generator_or_repair() -> None:
    llm = FakeListChatModel(responses=["must not be used"])
    state = {
        **_judge_state(),
        "evidence_status": EvidenceStatus.INSUFFICIENT.value,
        "evidence_sufficient": False,
        "missing_evidence": ["exact limit"],
    }

    result = generate_answer_node(llm)(state)

    assert "insufficient" in result["answer"].lower()
    assert result["answer_repaired"] is False
    assert result.get("model_calls", []) == []
    assert route_after_generation(result) == "end"
