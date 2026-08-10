from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever

from src.graphs.nodes import (
    EvidenceStatus,
    _build_followup_tasks,
    _enrich_rerank_chunks,
    assess_evidence_node,
    build_fusion_guard_candidates,
    expand_selected_documents_query_aware,
    expand_parents_node,
    format_query_aware_evidence,
    followup_identifiers_grounded,
    fuse_and_rerank_node,
    generate_answer_node,
    parse_evidence_assessment,
    route_after_generation,
    select_answer_context,
    verify_cross_encoder_candidates,
)
from src.graphs.retrieval_policy import build_retrieval_policies
from src.graphs.workflow import build_rag_graph
from src.retrieval.vector_retriever import build_parent_document_store
from src.retrieval.vector_retriever import HybridCandidateRetriever
from src.utils.config import load_config


def _graph_config(
    *,
    retrieval: dict[str, object] | None = None,
    features: dict[str, object] | None = None,
) -> dict[str, object]:
    config = load_config()
    config["cross_encoder"]["enabled"] = False
    config["retrieval"].update(retrieval or {})
    config["features"].update(features or {})
    return config


class StaticRetriever(BaseRetriever):
    documents: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager):
        return self.documents


def _judge_state() -> dict:
    document = Document(
        page_content="The exact limit is 10 MiB.",
        metadata={"dsid": "gold", "chunk_id": "gold::description::0"},
    )
    return {
        "question": "What is the exact limit?",
        "plan": {
            "requirements": ["exact limit"],
            "retrieval_tasks": [],
        },
        "retrieved_docs": [document],
        "executed_queries": ["What is the exact limit?"],
        "retrieval_round": 1,
        "model_calls": [],
    }


def _ce_groups(count: int) -> dict[str, list[Document]]:
    return {
        f"d{index}": [
            Document(
                page_content=f"content {index}",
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
    node = fuse_and_rerank_node(
        llm,
        rrf_k=60,
        chunks_per_document=1,
        rerank_chunk_chars=100,
        policies=build_retrieval_policies({}),
        deep_pool_size=150,
        cross_encoder=scorer,
        cross_encoder_promote_top_k=40,
        cross_encoder_trace_top_k=50,
        deep_rerank_pool_cap=60,
        deep_rerank_rrf_keep=20,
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
    node = fuse_and_rerank_node(
        llm,
        rrf_k=60,
        chunks_per_document=1,
        rerank_chunk_chars=100,
        policies=build_retrieval_policies({}),
        deep_pool_size=150,
        cross_encoder=scorer,
        cross_encoder_promote_top_k=40,
        cross_encoder_verify_trigger_top_k=5,
        cross_encoder_verify_search_top_k=20,
        cross_encoder_verify_group_size=5,
    )

    state = node(
        {
            "question": "question",
            "plan": _single_plan(),
            "query_results": [[document] for document in documents],
            "candidate_archive": {},
            "retrieval_round": 1,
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
    return fuse_and_rerank_node(
        FakeListChatModel(
            responses=[
                '{"document_ids":["d0"],"coverage":[{"task_id":"r1",'
                '"document_ids":["d0"]}],"selection_reason":"first"}'
            ]
        ),
        rrf_k=60,
        chunks_per_document=1,
        rerank_chunk_chars=100,
        policies=build_retrieval_policies({}),
        deep_pool_size=150,
        cross_encoder=scorer,
        cross_encoder_promote_top_k=40,
        cross_encoder_score_deep_rounds_only=score_deep_rounds_only,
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

    result = assess_evidence_node(llm, 2)(state)

    # 默认未开启 cap 时保持兼容行为：所有文档都进入 answer context
    assert len(result["answer_docs"]) == 2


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

    result = assess_evidence_node(llm, 2, answer_context_max_chunks=4)(state)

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

    result = assess_evidence_node(llm, 2)(state)

    assert result["evidence_status"] == EvidenceStatus.INSUFFICIENT.value
    assert result["can_retry"] is True
    # 幻觉 PR 号查询被拒绝后，退化为原问题深度召回
    assert "PR 999999" not in "\n".join(result["pending_queries"])
    assert state["question"] in result["pending_queries"]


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
    node = fuse_and_rerank_node(
        llm,
        rrf_k=60,
        chunks_per_document=1,
        rerank_chunk_chars=100,
        policies=build_retrieval_policies({}),
        deep_pool_size=150,
        cross_encoder=None,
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


def test_judge_retry_can_recover_valid_structured_output() -> None:
    llm = FakeListChatModel(
        responses=[
            "not-json",
            '{"status":"SUFFICIENT","relevant_chunk_ids":['
            '"gold::description::0"],"missing_evidence":[],"follow_up_queries":[]}',
        ]
    )

    state = assess_evidence_node(llm, 2)(_judge_state())

    assert state["evidence_status"] == EvidenceStatus.SUFFICIENT.value
    assert state["evidence_sufficient"] is True
    assert len(state["judge_attempts"]) == 2
    assert len(state["model_calls"]) == 2


def test_invalid_judge_output_fails_closed_to_unknown_and_followup() -> None:
    llm = FakeListChatModel(responses=["not-json", "still-not-json"])

    state = assess_evidence_node(llm, 2)(_judge_state())

    assert state["evidence_status"] == EvidenceStatus.UNKNOWN.value
    assert state["evidence_sufficient"] is False
    assert state["can_retry"] is True
    assert state["pending_queries"]


def test_judge_fallback_marks_missing_direct_signal_insufficient() -> None:
    llm = FakeListChatModel(responses=["not-json", "still-not-json"])
    state = _judge_state()
    state["question"] = "Which HTTP status code is returned?"
    state["plan"]["requirements"] = ["HTTP status code"]

    result = assess_evidence_node(llm, 2)(state)

    assert result["evidence_status"] == EvidenceStatus.INSUFFICIENT.value
    assert result["evidence_sufficient"] is False
    assert result["can_retry"] is True
    assert result["judge_attempts"][-1]["fallback_reason"] == (
        "deterministic_missing_signals"
    )


def test_no_documents_still_generates_a_conservative_followup() -> None:
    state = _judge_state()
    state["retrieved_docs"] = []

    result = assess_evidence_node(
        FakeListChatModel(responses=["must not be used"]), 2
    )(state)

    assert result["evidence_status"] == EvidenceStatus.INSUFFICIENT.value
    assert result["evidence_sufficient"] is False
    assert result["can_retry"] is True
    assert result["pending_queries"]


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
        "src.graphs.nodes.invoke_text_model",
        fake_invoke_text_model,
    )

    result = assess_evidence_node(FakeListChatModel(responses=[]), 2)(state)

    assert result["evidence_status"] == EvidenceStatus.SUFFICIENT.value
    assert tail_marker in captured["prompt"]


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

    result = assess_evidence_node(llm, 2, guard_max_promotions=1)(state)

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

    result = expand_parents_node(
        parent_documents,
        max_parent_chunks=8,
        enabled=True,
        fusion_guard_enabled=True,
    )(state)

    assert [document.page_content for document in result["retrieved_docs"]] == [
        "primary chunk",
        "guard short excerpt",
    ]
    assert any(
        document.page_content == "guard hidden parent detail"
        for document in result["guard_parent_documents"]
    )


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
    config = _graph_config(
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
    graph = build_rag_graph(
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


def test_guarded_rerank_graph_promotes_a_protected_document() -> None:
    primary = Document(
        page_content="Similar but incomplete evidence.",
        metadata={"dsid": "primary", "chunk_id": "primary::0"},
    )
    protected = Document(
        page_content="The exact limit is 10 MiB.",
        metadata={"dsid": "protected", "chunk_id": "protected::0"},
    )
    retriever = StaticRetriever(documents=[primary, protected])
    llm = FakeListChatModel(
        responses=[
            '{"strategy":"single","requirements":["exact limit"]}',
            '{"document_ids":["primary"],"coverage":['
            '{"task_id":"r1","document_ids":["primary"]}]}',
            '{"status":"SUFFICIENT","relevant_chunk_ids":['
            '"protected::0"],"missing_evidence":[],"follow_up_queries":[]}',
            "The exact limit is 10 MiB.",
        ]
    )
    config = _graph_config(
        retrieval={
            "max_queries": 5,
            "max_documents": 10,
            "candidate_documents": 10,
            "fusion_guard_top_k": 6,
            "fusion_guard_max_promotions": 2,
            "fusion_guard_chunk_chars": 800,
            "max_retrieval_rounds": 2,
        },
        features={
            "adaptive_planning": True,
            "llm_rerank": True,
            "fusion_rank_guard": True,
            "parent_expansion": True,
            "evidence_followup": True,
            "answer_repair": True,
        },
    )
    graph = build_rag_graph(
        retriever,
        llm,
        build_parent_document_store([primary, protected]),
        config,
    )

    state = graph.invoke({"question": "What is the exact limit?"})

    assert state["evidence_status"] == EvidenceStatus.SUFFICIENT.value
    assert state["selected_document_ids"] == ["primary", "protected"]
    assert state["fusion_guard_history"][-1]["promoted_document_ids"] == [
        "protected"
    ]
    assert state["answer"] == "The exact limit is 10 MiB."
