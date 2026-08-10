from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever
from pydantic import ValidationError

from src.config import AppConfig, load_config
from src.config import loader as config_loader
from src.evaluation.reproducibility import sha256_text
from src.graphs.prompt_registry import benchmark_prompt_texts
from src.graphs.workflow import RagDependencies, build_rag_graph
from src.retrieval.cross_encoder import CrossEncoderScorer


class EmptyRetriever(BaseRetriever):
    def _get_relevant_documents(self, query: str, *, run_manager):
        return []


def _build_graph():
    retriever = EmptyRetriever()
    dependencies = RagDependencies(
        llm=FakeListChatModel(responses=[]),
        retriever=retriever,
        deep_retriever=retriever,
        parent_documents={},
        entity_index={},
        cross_encoder=CrossEncoderScorer(model_path="unused"),
    )
    return build_rag_graph(config=load_config(), dependencies=dependencies)


def test_main_workflow_has_the_only_supported_topology() -> None:
    graph = _build_graph()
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
    assert {
        (edge.source, edge.target, edge.conditional) for edge in drawable.edges
    } == {
        ("__start__", "plan_question", False),
        ("plan_question", "retrieve_queries", False),
        ("retrieve_queries", "expand_entity_links", False),
        ("expand_entity_links", "fuse_and_rerank", False),
        ("fuse_and_rerank", "expand_parents", False),
        ("expand_parents", "assess_evidence", False),
        ("assess_evidence", "retrieve_queries", True),
        ("assess_evidence", "generate_answer", True),
        ("generate_answer", "repair_answer", True),
        ("generate_answer", "__end__", True),
        ("repair_answer", "__end__", False),
    }


def test_prompt_registry_hashes_match_the_frozen_baseline() -> None:
    hashes = {
        name: sha256_text(prompt) for name, prompt in benchmark_prompt_texts().items()
    }

    assert hashes == {
        "answer": "c4af137d1946b7a77b7ed27e7e9840367b8be49d74b7da5c9e79eece7ea0e23e",
        "answer_repair": "b03abdfda88e75f2eaacb67e402b7fbe714a62ef60614c94dcbe1c9f5e55e81d",
        "evidence": "b6fe3be10f9de78d01ed4d1d69c2126aa4ddd7f446f2812d0bfbb5aa1252ab2c",
        "evidence_repair": "d383a1f7fc3aa8a7f4f8a8e8293dfe916a6b0fb36ef41193287c731bbd8401f4",
        "planning": "1fcd6a58a5ded1070db39ee49f57ba1bfe3e0864fef1fc527c9671cf6b5a3d44",
        "rerank": "6d1cad7ca205982d88e6014a30f19e66fe1454bef86a1dc6a4c66a7da0ea8c49",
        "rerank_verify_final": "865d9278dfb61094b2a5055a61d39452bf9ccc98b5471753b3bf56076054473f",
        "rerank_verify_group": "bf0e83487c027f14d9e08e109d6c71e0db954c6b08538deb4de764122498f34e",
        "rerank_verify_version": "d6c76c02bb98912ded3d94dfe7c73b5ba48f2825b711d37affec40e12d4cc1c4",
    }


def test_main_config_is_the_frozen_r49c2_baseline() -> None:
    config = load_config()
    retrieval = config.retrieval
    ce = config.cross_encoder

    assert retrieval.candidate_documents == 32
    assert retrieval.candidate_archive_documents == 32
    assert retrieval.deep_dense_candidate_k == 200
    assert retrieval.deep_bm25_candidate_k == 200
    assert retrieval.deep_hybrid_candidate_k == 200
    assert retrieval.deep_candidate_documents == 150
    assert retrieval.deep_rerank_pool_cap == 60
    assert retrieval.deep_rerank_rrf_keep == 20
    assert retrieval.max_parent_chunks == 8
    assert retrieval.answer_context_max_chunks == 6
    assert retrieval.evidence_window_chars is None
    assert ce.score_deep_rounds_only is True
    assert ce.promote_deep_rounds_only is True
    assert ce.promote_top_k == 40
    assert ce.verify_trigger_top_k == 5
    assert ce.verify_search_top_k == 20
    assert ce.verify_group_size == 5


def test_config_validation_rejects_invalid_ce_top_k_relationships() -> None:
    raw = load_config().model_dump()
    raw["cross_encoder"]["verify_search_top_k"] = 41

    with pytest.raises(ValidationError, match="must not exceed promote_top_k"):
        AppConfig.model_validate(raw)


def test_config_validation_rejects_missing_required_field() -> None:
    raw = load_config().model_dump()
    del raw["retrieval"]["rrf_k"]

    with pytest.raises(ValidationError, match="rrf_k"):
        AppConfig.model_validate(raw)


def test_custom_config_is_a_partial_override_of_main(tmp_path: Path) -> None:
    override = tmp_path / "override.yaml"
    override.write_text("retrieval:\n  max_queries: 7\n", encoding="utf-8")

    config = load_config(override)

    assert config.retrieval.max_queries == 7
    assert config.retrieval.candidate_documents == 32
    assert config.data.expected_questions == 39


def test_config_has_no_python_default_copy() -> None:
    source = Path(config_loader.__file__).read_text(encoding="utf-8")

    assert "DEFAULT_CONFIG" not in source
    assert config_loader.MAIN_CONFIG_PATH.is_file()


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
