from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.graphs.rerank_nodes import (
    verify_cross_encoder_candidates,
)
from tests.rag_test_support import (
    rerank_node,
)


def _ce_groups(count: int) -> dict[str, list[Document]]:
    return {
        f"d{index}": [
            Document(
                page_content=f"candidate {index}",
                metadata={"dsid": f"d{index}", "chunk_id": f"d{index}::0"},
            )
        ]
        for index in range(count)
    }


def _ce_ranked(count: int) -> list[str]:
    return [f"d{index}" for index in range(count)]


def test_verify_llm_pick_in_ce_top5_skips_tournament() -> None:
    groups = _ce_groups(20)
    llm = FakeListChatModel(responses=[])  # 不应触发任何 Verify 调用

    selected, entry, calls = verify_cross_encoder_candidates(
        llm=llm,
        state={"question": "question", "model_calls": []},
        groups=groups,
        parent_documents=None,
        llm_pick="d2",
        ce_ranked=_ce_ranked(20),
        trigger_top_k=5,
        search_top_k=20,
        group_size=5,
        requirements=["requirement"],
    )

    assert selected == "d2"
    assert entry == {"verification_triggered": False}
    assert calls == []


def test_verify_search_window_reaches_ce_rank_12_and_15() -> None:
    groups = _ce_groups(20)
    llm = FakeListChatModel(
        responses=[
            '{"document_id":"d0","selection_reason":"g1"}',
            '{"document_id":"d5","selection_reason":"g2"}',
            '{"document_id":"d10","selection_reason":"g3"}',
            '{"document_id":"d15","selection_reason":"g4"}',
            '{"document_id":"d10","selection_reason":"final"}',
        ]
    )

    selected, entry, calls = verify_cross_encoder_candidates(
        llm=llm,
        state={"question": "question", "model_calls": []},
        groups=groups,
        parent_documents=None,
        llm_pick="d10",
        ce_ranked=_ce_ranked(20),
        trigger_top_k=5,
        search_top_k=20,
        group_size=5,
        requirements=["requirement"],
    )

    assert entry["verification_triggered"] is True
    assert entry["verification_trigger_ids"] == ["d0", "d1", "d2", "d3", "d4"]
    # CE rank 12/15 都进入搜索空间（对应 d11/d14）
    assert "d11" in entry["verification_search_ids"]
    assert "d14" in entry["verification_search_ids"]
    assert entry["verification_search_ids"][-1] == "d10"  # LLM 首选不丢失
    assert len(entry["verification_groups"]) == 4
    assert all(
        len(group["candidate_ids"]) <= 5 for group in entry["verification_groups"]
    )
    # finalists <= ceil(search_top_k / group_size) + 1
    assert len(entry["verification_finalists"]) <= 5
    assert entry["verification_selected_id"] == "d10"
    assert len(calls) == 5


def test_verify_group_parse_failure_falls_back_to_ce_top() -> None:
    groups = _ce_groups(20)
    llm = FakeListChatModel(
        responses=[
            "not-json",  # group 1 解析失败
            '{"document_id":"d5","selection_reason":"g2"}',
            '{"document_id":"d10","selection_reason":"g3"}',
            '{"document_id":"d15","selection_reason":"g4"}',
            '{"document_id":"d0","selection_reason":"final"}',
        ]
    )

    selected, entry, calls = verify_cross_encoder_candidates(
        llm=llm,
        state={"question": "question", "model_calls": []},
        groups=groups,
        parent_documents=None,
        llm_pick="d10",
        ce_ranked=_ce_ranked(20),
        trigger_top_k=5,
        search_top_k=20,
        group_size=5,
        requirements=["requirement"],
    )

    # group 1 回退为该组 CE 排名最靠前文档
    assert entry["verification_groups"][0]["status"] == "group_parse_failed"
    assert entry["verification_groups"][0]["fallback"] == "ce_top"
    assert entry["verification_groups"][0]["winner"] == "d0"
    assert entry["verification_selected_id"] == "d0"


def test_verify_final_parse_failure_keeps_llm_pick() -> None:
    groups = _ce_groups(20)
    llm = FakeListChatModel(
        responses=[
            '{"document_id":"d0","selection_reason":"g1"}',
            '{"document_id":"d5","selection_reason":"g2"}',
            '{"document_id":"d10","selection_reason":"g3"}',
            '{"document_id":"d15","selection_reason":"g4"}',
            "still-not-json",  # Final 解析失败
        ]
    )

    selected, entry, calls = verify_cross_encoder_candidates(
        llm=llm,
        state={"question": "question", "model_calls": []},
        groups=groups,
        parent_documents=None,
        llm_pick="d10",
        ce_ranked=_ce_ranked(20),
        trigger_top_k=5,
        search_top_k=20,
        group_size=5,
        requirements=["requirement"],
    )

    assert entry["verification_final_status"] == "final_parse_failed"
    assert entry["verification_selected_id"] == "d10"
    assert selected == "d10"


class _RecordingCrossEncoder:
    """记录调用次数并返回确定性得分的 fake cross-encoder。"""

    def __init__(self, count: int) -> None:
        self.count = count
        self.calls = 0
        self.status = "success"
        self.last_error = None
        self.last_latency_ms = 12.3
        self.last_scored_count = 0

    def score_documents(self, question, documents_by_dsid):
        self.calls += 1
        self.last_scored_count = len(documents_by_dsid)
        return {
            dsid: 1.0 - index / 100
            for index, dsid in enumerate(documents_by_dsid)
        }


class _OrderedCrossEncoder(_RecordingCrossEncoder):
    """按给定顺序打分的 fake cross-encoder，用于构造 CE rank 分歧场景。"""

    def __init__(self, order: list[str]) -> None:
        super().__init__(len(order))
        self.order = order

    def score_documents(self, question, documents_by_dsid):
        self.calls += 1
        self.last_scored_count = len(documents_by_dsid)
        return {
            dsid: 1.0 - self.order.index(dsid) / 100
            for dsid in documents_by_dsid
            if dsid in self.order
        }


def test_ce_trace_records_ranks_31_to_40() -> None:
    documents = [
        Document(
            page_content=f"content {index}",
            metadata={"dsid": f"d{index}", "chunk_id": f"d{index}::0"},
        )
        for index in range(45)
    ]
    scorer = _RecordingCrossEncoder(count=45)
    llm = FakeListChatModel(
        responses=[
            '{"document_ids":["d0"],"coverage":[{"task_id":"r1",'
            '"document_ids":["d0"]}],"selection_reason":"first"}'
        ]
    )
    plan = {
        "strategy": "single",
        "source_scope": "single_source",
        "requirements": ["question"],
        "document_budget": 1,
        "minimum_documents": 1,
        "retrieval_tasks": [
            {
                "task_id": "r1",
                "slot": "general",
                "requirement": "question",
                "query": "question",
            }
        ],
        "queries": ["question"],
    }
    node = rerank_node(
        llm,
        scorer,
        retrieval={"chunks_per_document": 1, "rerank_chunk_chars": 100},
    )

    state = node(
        {
            "question": "question",
            "plan": plan,
            "query_results": [[document] for document in documents],
            "candidate_archive": {},
            "retrieval_round": 2,
            "retrieval_stage_history": [
                {
                    "stages": {
                        "channel_fusion": [
                            {"dsid": f"d{index}"} for index in range(45)
                        ]
                    }
                }
            ],
            "rerank_history": [],
            "fusion_guard_history": [],
            "model_calls": [],
            "node_metrics": [],
        }
    )

    rankings = state["rerank_history"][-1]["cross_encoder_rankings"]
    ranks = {row["rank"] for row in rankings}
    assert len(rankings) == 45
    assert {31, 32, 33, 34, 35, 36, 37, 38, 39, 40} <= ranks


def test_fuse_node_keeps_selected_ids_as_list_after_tournament() -> None:
    documents = [
        Document(
            page_content=f"content {index}",
            metadata={"dsid": f"d{index}", "chunk_id": f"d{index}::0"},
        )
        for index in range(15)
    ]
    # CE rank: d10 被压到最后（分歧场景，触发 verify）
    order = [f"d{index}" for index in range(15) if index != 10] + ["d10"]
    scorer = _OrderedCrossEncoder(order)
    llm = FakeListChatModel(
        responses=[
            '{"document_ids":["d10"],"coverage":[{"task_id":"r1",'
            '"document_ids":["d10"]}],"selection_reason":"llm"}',
            '{"document_id":"d0","selection_reason":"g1"}',
            '{"document_id":"d5","selection_reason":"g2"}',
            '{"document_id":"d11","selection_reason":"g3"}',
            '{"document_id":"d10","selection_reason":"final"}',
        ]
    )
    node = rerank_node(
        llm,
        scorer,
        retrieval={"chunks_per_document": 1, "rerank_chunk_chars": 100},
    )

    state = node(
        {
            "question": "question",
            "plan": _single_plan(),
            "query_results": [[document] for document in documents],
            "candidate_archive": {},
            "retrieval_round": 2,
            "rerank_history": [],
            "fusion_guard_history": [],
            "model_calls": [],
            "node_metrics": [],
        }
    )

    # tournament 结果必须是列表，且只有 Final Verify 能改变选择
    assert isinstance(state["selected_document_ids"], list)
    assert state["selected_document_ids"] == ["d10"]
    assert state["rerank_history"][-1]["verification"]["verification_triggered"] is True


def _single_plan() -> dict:
    return {
        "strategy": "single",
        "source_scope": "single_source",
        "requirements": ["question"],
        "document_budget": 1,
        "minimum_documents": 1,
        "retrieval_tasks": [
            {
                "task_id": "r1",
                "slot": "general",
                "requirement": "question",
                "query": "question",
            }
        ],
        "queries": ["question"],
    }


def _ce_rerank_state(documents: list[Document], retrieval_round: int) -> dict:
    return {
        "question": "question",
        "plan": _single_plan(),
        "query_results": [[document] for document in documents],
        "candidate_archive": {},
        "retrieval_round": retrieval_round,
        "rerank_history": [],
        "fusion_guard_history": [],
        "model_calls": [],
        "node_metrics": [],
    }


def _build_ce_node(scorer, score_deep_rounds_only: bool):
    return rerank_node(
        FakeListChatModel(
            responses=[
                '{"document_ids":["d0"],"coverage":[{"task_id":"r1",'
                '"document_ids":["d0"]}],"selection_reason":"first"}'
            ]
        ),
        scorer,
        retrieval={"chunks_per_document": 1, "rerank_chunk_chars": 100},
        cross_encoder={"score_deep_rounds_only": score_deep_rounds_only},
    )


def test_deep_only_ce_skips_initial_round_scoring() -> None:
    documents = [
        Document(
            page_content=f"content {index}",
            metadata={"dsid": f"d{index}", "chunk_id": f"d{index}::0"},
        )
        for index in range(5)
    ]
    scorer = _RecordingCrossEncoder(count=5)
    node = _build_ce_node(scorer, score_deep_rounds_only=True)

    shallow_state = node(_ce_rerank_state(documents, retrieval_round=1))
    entry = shallow_state["rerank_history"][-1]
    assert scorer.calls == 0
    assert entry["cross_encoder_status"] == "skipped_initial_round"
    assert entry["cross_encoder_scored_count"] == 0
    assert entry["retrieval_mode"] == "initial"

    deep_state = node(
        {
            **_ce_rerank_state(documents, retrieval_round=2),
            "candidate_archive": shallow_state["candidate_archive"],
            "rerank_history": shallow_state["rerank_history"],
            "model_calls": shallow_state["model_calls"],
        }
    )
    deep_entry = deep_state["rerank_history"][-1]
    assert scorer.calls == 1
    assert deep_entry["cross_encoder_status"] == "success"
    assert deep_entry["retrieval_mode"] == "deep"


def test_score_deep_rounds_only_false_keeps_initial_ce_scoring() -> None:
    documents = [
        Document(
            page_content=f"content {index}",
            metadata={"dsid": f"d{index}", "chunk_id": f"d{index}::0"},
        )
        for index in range(5)
    ]
    scorer = _RecordingCrossEncoder(count=5)
    node = _build_ce_node(scorer, score_deep_rounds_only=False)

    state = node(_ce_rerank_state(documents, retrieval_round=1))
    entry = state["rerank_history"][-1]

    assert scorer.calls == 1
    assert entry["cross_encoder_status"] == "success"
    assert entry["cross_encoder_scored_count"] == 5


def test_first_rerank_round_uses_shallow_pool_only() -> None:
    documents = [
        Document(
            page_content=f"content {index}",
            metadata={"dsid": f"d{index}", "chunk_id": f"d{index}::0"},
        )
        for index in range(50)
    ]
    llm = FakeListChatModel(
        responses=['{"document_ids":["d0"],"coverage":[{"task_id":"r1",'
                   '"document_ids":["d0"]}],"selection_reason":"first"}']
    )
    plan = {
        "strategy": "single",
        "source_scope": "single_source",
        "requirements": ["question"],
        "document_budget": 1,
        "minimum_documents": 1,
        "retrieval_tasks": [
            {
                "task_id": "r1",
                "slot": "general",
                "requirement": "question",
                "query": "question",
            }
        ],
        "queries": ["question"],
    }
    node = rerank_node(
        llm,
        _RecordingCrossEncoder(count=50),
        retrieval={"chunks_per_document": 1, "rerank_chunk_chars": 100},
    )

    shallow_state = node(
        {
            "question": "question",
            "plan": plan,
            "query_results": [documents],
            "candidate_archive": {},
            "retrieval_round": 1,
            "rerank_history": [],
            "fusion_guard_history": [],
            "model_calls": [],
            "node_metrics": [],
        }
    )
    shallow_entry = shallow_state["rerank_history"][0]
    assert shallow_entry["retrieval_mode"] == "initial"
    # 首轮受 candidate_documents/candidate_archive_documents 限制，不进入 150 池
    assert len(shallow_entry["candidate_document_ids"]) <= 32

    deep_state = node(
        {
            "question": "question",
            "plan": plan,
            "query_results": [documents],
            "candidate_archive": shallow_state["candidate_archive"],
            "retrieval_round": 2,
            "rerank_history": shallow_state["rerank_history"],
            "fusion_guard_history": [],
            "model_calls": shallow_state["model_calls"],
            "node_metrics": [],
        }
    )
    deep_entry = deep_state["rerank_history"][-1]
    assert deep_entry["retrieval_mode"] == "deep"
    assert len(deep_entry["candidate_document_ids"]) == 50
