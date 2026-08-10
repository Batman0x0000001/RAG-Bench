from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever

from src.graphs.rag_graph import build_adaptive_rag_graph
from src.graphs.workflow import build_rag_graph
from src.utils.config import load_config, validate_config


class EmptyRetriever(BaseRetriever):
    def _get_relevant_documents(self, query: str):
        return []


def _build(builder):
    config = load_config()
    return builder(
        EmptyRetriever(),
        FakeListChatModel(responses=[]),
        {},
        config,
        deep_retriever=EmptyRetriever(),
    )


def test_main_workflow_has_the_only_supported_topology() -> None:
    graph = _build(build_rag_graph)
    drawable = graph.get_graph()

    assert graph.name == "r49c2_enterprise_rag"
    assert set(drawable.nodes) == {
        "__start__",
        "plan_question",
        "retrieve_queries",
        "expand_entity_links",
        "fuse_and_rerank",
        "expand_parents",
        "assess_evidence",
        "generate_answer",
        "repair_answer",
        "__end__",
    }


def test_compatibility_builder_uses_the_main_workflow() -> None:
    assert set(_build(build_adaptive_rag_graph).get_graph().nodes) == set(
        _build(build_rag_graph).get_graph().nodes
    )


def test_main_config_is_the_frozen_r49c2_baseline() -> None:
    config = load_config()
    retrieval = config["retrieval"]
    ce = config["cross_encoder"]

    assert retrieval["candidate_documents"] == 32
    assert retrieval["candidate_archive_documents"] == 32
    assert retrieval["deep_dense_candidate_k"] == 200
    assert retrieval["deep_bm25_candidate_k"] == 200
    assert retrieval["deep_hybrid_candidate_k"] == 200
    assert retrieval["deep_candidate_documents"] == 150
    assert retrieval["deep_rerank_pool_cap"] == 60
    assert retrieval["deep_rerank_rrf_keep"] == 20
    assert retrieval["max_parent_chunks"] == 8
    assert retrieval["answer_context_max_chunks"] == 6
    assert retrieval["evidence_window_chars"] is None
    assert ce["score_deep_rounds_only"] is True
    assert ce["promote_deep_rounds_only"] is True
    assert ce["promote_top_k"] == 40
    assert ce["verify_trigger_top_k"] == 5
    assert ce["verify_search_top_k"] == 20
    assert ce["verify_group_size"] == 5


def test_config_validation_rejects_invalid_ce_top_k_relationships() -> None:
    config = copy.deepcopy(load_config())
    config["cross_encoder"]["verify_search_top_k"] = 41

    with pytest.raises(ValueError, match="must not exceed promote_top_k"):
        validate_config(config)


def test_config_validation_rejects_missing_required_field() -> None:
    config = copy.deepcopy(load_config())
    del config["retrieval"]["rrf_k"]

    with pytest.raises(ValueError, match="retrieval.rrf_k"):
        validate_config(config)


def test_custom_config_is_a_partial_override_of_main(tmp_path: Path) -> None:
    override = tmp_path / "override.yaml"
    override.write_text("retrieval:\n  max_queries: 7\n", encoding="utf-8")

    config = load_config(override)

    assert config["retrieval"]["max_queries"] == 7
    assert config["retrieval"]["candidate_documents"] == 32
    assert config["data"]["expected_questions"] == 39


@pytest.mark.parametrize(
    "module",
    [
        "scripts.run_benchmark",
        "scripts.evaluate",
        "scripts.prepare_evaluation_protocol",
        "scripts.certify_baseline",
    ],
)
def test_public_clis_do_not_expose_dataset_switch(module: str) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=True,
        text=True,
    )

    assert "--dataset" not in completed.stdout
