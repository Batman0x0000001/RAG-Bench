from __future__ import annotations

from src.graphs.node_utils import parse_document_ids
from src.retrieval.candidate_text import extract_relevant_window


def test_parse_document_ids_filters_unknown_and_fills_minimum() -> None:
    selected = parse_document_ids(
        '{"document_ids":["b","unknown"]}',
        available_ids=["a", "b", "c"],
        budget=3,
        minimum=2,
    )
    assert selected == ["b", "a"]


def test_extract_relevant_window_prefers_mid_chunk_evidence() -> None:
    header = (
        "title: some-change\n"
        "section: description\n"
        "repo: redwood\n"
        "labels: observability, tracing\n"
        "\n"
        "Section: description\n"
        "Chunk: 0\n"
        "\n"
        "description:\n"
    )
    body = (
        "Motivation: this change improves tracing broadly and touches many "
        "observability surfaces across the runtime. "
        "The exact answer: the baseline token cost is computed using a rolling "
        "median of the first 32 tokens for the route/model combo. "
        "Other paragraphs only mention unrelated details and generic observability "
        "notes without the requested computation method."
    )
    content = header + body

    window = extract_relevant_window(
        content,
        question="How is the baseline token cost computed for the metric?",
        requirements=["baseline token cost computation"],
        chunk_chars=300,
    )

    assert "rolling median of the first 32 tokens" in window
    assert "title: some-change" not in window


def test_extract_relevant_window_keeps_short_content() -> None:
    content = "short chunk without a query marker"
    window = extract_relevant_window(
        content,
        question="How is the baseline token cost computed?",
        requirements=[],
        chunk_chars=300,
    )
    assert window == content
