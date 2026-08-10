from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.documents import Document

from src.graphs.state import RagState
from src.retrieval.candidate_text import (
    document_evidence_signals,
    extract_relevant_window,
    rank_candidate_chunks,
    required_evidence_signals,
)


def _json_object(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def parse_document_ids(
    response: str,
    available_ids: list[str],
    budget: int,
    minimum: int,
) -> list[str]:
    payload = _json_object(response)
    raw_ids = payload.get("document_ids", [])
    allowed = set(available_ids)
    selected: list[str] = []
    if isinstance(raw_ids, list):
        for dsid in raw_ids:
            if isinstance(dsid, str) and dsid in allowed and dsid not in selected:
                selected.append(dsid)
            if len(selected) >= budget:
                break
    for dsid in available_ids:
        if len(selected) >= minimum:
            break
        if dsid not in selected:
            selected.append(dsid)
    return selected[:budget]


def parse_coverage_document_ids(
    response: str,
    groups: dict[str, list[Document]],
    tasks: list[dict[str, str]],
    strategy: str,
    source_scope: str,
    budget: int,
    minimum: int,
) -> list[str]:
    available_ids = list(groups)
    if strategy == "single" or source_scope == "single_source":
        return parse_document_ids(response, available_ids, budget, minimum)

    payload = _json_object(response)
    allowed = set(available_ids)
    coverage_by_task: dict[str, list[str]] = {}
    raw_coverage = payload.get("coverage", [])
    if isinstance(raw_coverage, list):
        for item in raw_coverage:
            if not isinstance(item, dict) or not isinstance(item.get("task_id"), str):
                continue
            ids = item.get("document_ids", [])
            if isinstance(ids, list):
                coverage_by_task[item["task_id"]] = [
                    dsid for dsid in ids if isinstance(dsid, str) and dsid in allowed
                ]

    raw_ids = payload.get("document_ids", [])
    selected = (
        [
            dsid
            for dsid in raw_ids
            if isinstance(dsid, str) and dsid in allowed
        ][:budget]
        if isinstance(raw_ids, list)
        else []
    )
    selected = list(dict.fromkeys(selected))
    task_ids = [task["task_id"] for task in tasks]
    shared_coverage = [
        dsid
        for dsid in selected
        if task_ids
        and all(dsid in coverage_by_task.get(task_id, []) for task_id in task_ids)
    ]
    if shared_coverage:
        return [shared_coverage[0]]

    protected: set[str] = set()
    for task in tasks:
        task_id = task["task_id"]
        candidates = coverage_by_task.get(task_id, [])
        selected_support = [
            dsid
            for dsid in selected
            if any(
                task_id in document.metadata.get("retrieval_task_ids", [])
                for document in groups[dsid]
            )
        ]
        if not candidates and selected_support:
            protected.add(selected_support[0])
            continue
        if not candidates:
            candidates = [
                dsid
                for dsid, documents in groups.items()
                if any(
                    task_id in document.metadata.get("retrieval_task_ids", [])
                    for document in documents
                )
            ]
        if candidates:
            choice = candidates[0]
            if choice not in selected:
                if len(selected) < budget:
                    selected.append(choice)
                else:
                    replace_index = next(
                        (
                            index
                            for index in range(len(selected) - 1, -1, -1)
                            if selected[index] not in protected
                        ),
                        None,
                    )
                    if replace_index is not None:
                        selected[replace_index] = choice
            protected.add(choice)
    for dsid in available_ids:
        if len(selected) >= minimum:
            break
        if dsid not in selected:
            selected.append(dsid)
    return selected[:budget]

def format_candidates(
    groups: dict[str, list[Document]],
    chunk_chars: int,
    question: str,
    requirements: list[str],
) -> str:
    blocks: list[str] = []
    for dsid, documents in groups.items():
        first = documents[0]
        ranked_documents = rank_candidate_chunks(
            question,
            requirements,
            documents,
        )
        excerpts = "\n---\n".join(
            extract_relevant_window(
                doc.page_content,
                question,
                requirements,
                chunk_chars,
            )
            for doc in ranked_documents
        )
        channels = sorted(
            {
                channel
                for document in documents
                for channel in document.metadata.get("retrieval_channels", [])
            }
        )
        task_ids = sorted(
            {
                task_id
                for document in documents
                for task_id in document.metadata.get("retrieval_task_ids", [])
            }
        )
        blocks.append(
            f"ID: {dsid}\n"
            f"Document RRF rank: {first.metadata.get('document_rrf_rank', '')}\n"
            f"Query hits: {first.metadata.get('query_hit_count', '')}\n"
            f"Retrieval channels: {', '.join(channels) or 'unknown'}\n"
            f"Task matches: {', '.join(task_ids) or 'unknown'}\n"
            f"Title: {first.metadata.get('title', '')}\n"
            f"Path: {first.metadata.get('relative_path', '')}\nEvidence:\n{excerpts}"
        )
    return "\n\n=====\n\n".join(blocks)
def apply_direct_evidence_guardrail(
    question: str,
    strategy: str,
    budget: int,
    groups: dict[str, list[Document]],
    selected_ids: list[str],
) -> tuple[list[str], str | None]:
    required = set(required_evidence_signals(question))
    if strategy != "single" or budget != 1 or not required or not selected_ids:
        return selected_ids, None

    selected_id = selected_ids[0]
    if document_evidence_signals(question, groups[selected_id]) >= required:
        return selected_ids, None

    for dsid, documents in groups.items():
        if document_evidence_signals(question, documents) >= required:
            return [dsid], f"direct_evidence:{','.join(sorted(required))}"
    return selected_ids, None


def format_retrieval_guidance(state: RagState) -> str:
    history = state.get("rerank_history", [])
    if not history:
        return "No additional retrieval assessment is available."
    latest = history[-1]
    guardrail_reason = latest.get("guardrail_reason")
    if guardrail_reason:
        signals = str(guardrail_reason).removeprefix("direct_evidence:")
        return (
            "The final document was selected because it contains the required direct "
            f"evidence signals: {signals}. Verify their exact values in the context."
        )
    reason = str(latest.get("selection_reason") or "").strip()
    return reason or "The selected documents best cover the retrieval requirements."


def format_evidence(
    documents: list[Document],
    chunk_chars: int | None,
) -> str:
    blocks: list[str] = []
    for document in documents:
        chunk_id = document.metadata.get("chunk_id", "unknown")
        dsid = document.metadata.get("dsid", "unknown")
        content = (
            document.page_content[:chunk_chars]
            if chunk_chars is not None
            else document.page_content
        )
        guard_role = (
            "\nRole: protected fusion candidate; promote only when directly relevant"
            if document.metadata.get("fusion_guard_candidate")
            else ""
        )
        blocks.append(
            f"Chunk: {chunk_id}\nDocument: {dsid}{guard_role}\n{content}"
        )
    return "\n\n---\n\n".join(blocks)


def format_query_aware_evidence(
    documents: list[Document],
    question: str,
    requirements: list[str],
    chunk_chars: int,
) -> str:
    """Evidence Judge 使用 query-aware 窗口，而不是整 chunk 全文输入（R49c）。

    直接复用 extract_relevant_window：长 chunk 的答案常位于中后段，固定前缀
    截断会让 Judge 看不到关键证据（qst_0103/qst_0161 的历史失败模式）。
    """
    blocks: list[str] = []
    for document in documents:
        chunk_id = document.metadata.get("chunk_id", "unknown")
        dsid = document.metadata.get("dsid", "unknown")
        content = extract_relevant_window(
            document.page_content,
            question,
            requirements,
            chunk_chars,
        )
        guard_role = (
            "\nRole: protected fusion candidate; promote only when directly relevant"
            if document.metadata.get("fusion_guard_candidate")
            else ""
        )
        blocks.append(
            f"Chunk: {chunk_id}\nDocument: {dsid}{guard_role}\n{content}"
        )
    return "\n\n---\n\n".join(blocks)


def prioritize_evidence_documents(
    documents: list[Document],
    relevant_chunk_ids: list[str],
) -> list[Document]:
    """把相关证据移到前面，但保留父文档的其余上下文。"""
    by_chunk_id = {
        str(document.metadata.get("chunk_id")): document for document in documents
    }
    prioritized: list[Document] = []
    seen: set[str] = set()
    for chunk_id in relevant_chunk_ids:
        document = by_chunk_id.get(chunk_id)
        if document is not None and chunk_id not in seen:
            prioritized.append(document)
            seen.add(chunk_id)
    for document in documents:
        chunk_id = str(document.metadata.get("chunk_id"))
        if chunk_id not in seen:
            prioritized.append(document)
            seen.add(chunk_id)
    return prioritized


def select_answer_context(
    documents: list[Document],
    relevant_chunk_ids: list[str],
    max_chunks: int,
) -> list[Document]:
    """Final Answer context 预算（R49c）。

    Judge 明确标记的 relevant chunk 永远保留（允许略超 cap）；
    其余 chunk 按传入顺序补足到 max_chunks，并按 chunk_id 去重。
    """
    relevant_set = set(relevant_chunk_ids)
    relevant: list[Document] = []
    extras: list[Document] = []
    seen: set[str] = set()
    for document in documents:
        chunk_id = str(document.metadata.get("chunk_id"))
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        if chunk_id in relevant_set:
            relevant.append(document)
        else:
            extras.append(document)
    if len(relevant) >= max_chunks:
        return relevant
    return relevant + extras[: max(0, max_chunks - len(relevant))]
