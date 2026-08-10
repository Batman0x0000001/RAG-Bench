from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.retrieval.cross_encoder import CrossEncoderScorer


class _FakeCrossEncoderModel:
    def __init__(self, delay: float = 0.0, score: float = 1.0) -> None:
        self.delay = delay
        self.score = score

    def predict(self, pairs, batch_size=32):
        import time

        time.sleep(self.delay)
        return [self.score] * len(pairs)


def test_cross_encoder_timeout_aborts() -> None:
    scorer = CrossEncoderScorer(
        model_path="unused",
        device="cuda",
        predict_timeout_seconds=0.05,
    )
    scorer._model = _FakeCrossEncoderModel(delay=0.2)
    documents = {"a": [Document(page_content="evidence", metadata={"chunk_id": "a::0"})]}

    with pytest.raises(TimeoutError, match="predict exceeded"):
        scorer.score_documents("question", documents)

    assert scorer.last_status == "inference_timeout"


def test_cross_encoder_inference_failure_aborts() -> None:
    class BrokenModel:
        def predict(self, pairs, batch_size=32):
            raise RuntimeError("broken inference")

    scorer = CrossEncoderScorer(model_path="unused", device="cuda")
    scorer._model = BrokenModel()
    documents = {"a": [Document(page_content="evidence", metadata={"chunk_id": "a::0"})]}

    with pytest.raises(RuntimeError, match="broken inference"):
        scorer.score_documents("question", documents)

    assert scorer.last_status == "inference_failed"


def test_cross_encoder_missing_model_aborts(tmp_path: Path) -> None:
    scorer = CrossEncoderScorer(model_path=str(tmp_path / "missing"), device="cuda")
    documents = {"a": [Document(page_content="evidence", metadata={"chunk_id": "a::0"})]}

    with pytest.raises(FileNotFoundError, match="model path not found"):
        scorer.score_documents("question", documents)

    assert scorer.last_status == "model_missing"


def test_cross_encoder_load_failure_aborts(monkeypatch, tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    scorer = CrossEncoderScorer(model_path=str(model_dir), device="cuda")
    documents = {"a": [Document(page_content="evidence", metadata={"chunk_id": "a::0"})]}

    def fail_load(*args, **kwargs):
        raise RuntimeError("broken model")

    monkeypatch.setattr("sentence_transformers.CrossEncoder", fail_load)
    with pytest.raises(RuntimeError, match="broken model"):
        scorer.score_documents("question", documents)

    assert scorer.last_status == "load_failed"


def test_cross_encoder_resets_stale_telemetry_per_call() -> None:
    scorer = CrossEncoderScorer(model_path="unused", device="cuda")
    scorer.last_status = "inference_failed"
    scorer.last_error = "stale error"
    scorer.last_latency_ms = 999.0
    scorer.last_scored_count = 42

    scores = scorer.score_documents("question", {})

    assert scores == {}
    assert scorer.last_status == "success"
    assert scorer.last_error is None
    assert scorer.last_latency_ms is not None
    assert scorer.last_scored_count == 0
