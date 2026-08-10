from __future__ import annotations

import threading
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.documents import Document

from src.retrieval.candidate_text import extract_relevant_window, rank_candidate_chunks


class CrossEncoderScorer:
    """R49c2 本地 cross-encoder；任何失败都会立即终止当前 benchmark。"""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        chunk_chars: int = 400,
        passage_chars: int = 1000,
        batch_size: int = 32,
        predict_timeout_seconds: float = 120.0,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.chunk_chars = chunk_chars
        self.passage_chars = passage_chars
        self.batch_size = batch_size
        self.predict_timeout_seconds = predict_timeout_seconds
        self._model: Any | None = None
        self.last_status: str = "uninitialized"
        self.last_error: str | None = None
        self.last_latency_ms: float | None = None
        self.last_scored_count: int = 0

    @property
    def status(self) -> str:
        return self.last_status

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if not Path(self.model_path).is_dir():
            self.last_status = "model_missing"
            self.last_error = f"model path not found: {self.model_path}"
            raise FileNotFoundError(self.last_error)
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_path, device=self.device)
            return self._model
        except Exception as exc:
            self.last_status = "load_failed"
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(self.last_error) from exc

    def _predict_with_timeout(
        self,
        model: Any,
        pairs: list[list[str]],
    ) -> list[float]:
        box: dict[str, Any] = {}
        errors: list[Exception] = []

        def _run() -> None:
            try:
                box["scores"] = model.predict(pairs, batch_size=self.batch_size)
            except Exception as exc:  # pragma: no cover - 在线程结束后重新抛出
                errors.append(exc)

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        thread.join(timeout=self.predict_timeout_seconds)
        if thread.is_alive():
            self.last_status = "inference_timeout"
            self.last_error = (
                f"predict exceeded {self.predict_timeout_seconds}s on {self.device}"
            )
            raise TimeoutError(self.last_error)
        if errors:
            raise errors[0]
        scores = box.get("scores")
        if scores is None:
            raise RuntimeError("cross-encoder prediction returned no scores")
        return scores

    def score_documents(
        self,
        question: str,
        documents_by_dsid: dict[str, list[Document]],
    ) -> dict[str, float]:
        started = perf_counter()
        self.last_status = "running"
        self.last_error = None
        self.last_latency_ms = None
        self.last_scored_count = 0
        try:
            pairs: list[list[str]] = []
            pair_dsids: list[str] = []
            for dsid, chunks in documents_by_dsid.items():
                if not chunks:
                    continue
                ordered = rank_candidate_chunks(question, [question], chunks)
                parts: list[str] = []
                total = 0
                for chunk in ordered:
                    window = extract_relevant_window(
                        chunk.page_content,
                        question,
                        [question],
                        self.chunk_chars,
                    )
                    parts.append(window)
                    total += len(window) + 3
                    if total >= self.passage_chars:
                        break
                passage = "\n".join(parts)[: self.passage_chars + 600]
                pairs.append([question, passage])
                pair_dsids.append(dsid)

            if not pairs:
                self.last_status = "success"
                self.last_latency_ms = (perf_counter() - started) * 1000
                return {}

            model = self._load()
            scores = self._predict_with_timeout(model, pairs)
            if len(pair_dsids) != len(scores):
                raise RuntimeError(
                    "cross-encoder dsid/score count mismatch: "
                    f"{len(pair_dsids)} != {len(scores)}"
                )
            self.last_status = "success"
            self.last_error = None
            self.last_latency_ms = (perf_counter() - started) * 1000
            self.last_scored_count = len(pair_dsids)
            return {
                dsid: float(score)
                for dsid, score in zip(pair_dsids, scores)
                if score is not None
            }
        except Exception as exc:
            if self.last_status not in {
                "model_missing",
                "load_failed",
                "inference_timeout",
            }:
                self.last_status = "inference_failed"
                self.last_error = f"{type(exc).__name__}: {exc}"
            self.last_latency_ms = (perf_counter() - started) * 1000
            raise
