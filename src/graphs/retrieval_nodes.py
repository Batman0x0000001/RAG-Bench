from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.config import FeatureConfig, RetrievalConfig
from src.graphs.state import RagState
from src.retrieval.candidate_text import rank_candidate_chunks
from src.retrieval.entity_links import expand_documents_by_entity_links


def retrieve_queries_node(
    retriever: BaseRetriever,
    max_concurrency: int,
    deep_retriever: BaseRetriever | None = None,
):
    def _node(state: RagState) -> RagState:
        tasks = state.get("pending_tasks", [])
        if not tasks:
            tasks = [
                {
                    "task_id": f"follow_up_{index + 1}",
                    "requirement": "\n".join(state.get("missing_evidence", [])),
                    "slot": "follow_up",
                    "query": query,
                }
                for index, query in enumerate(state.get("pending_queries", []))
            ]
        queries = [task["query"] for task in tasks]
        # 第二轮起使用深度检索（更深的 Dense/BM25 候选），补召回被挤出的 Gold 文档
        active_retriever = (
            deep_retriever
            if deep_retriever is not None and state.get("retrieval_round", 0) >= 1
            else retriever
        )
        results = (
            active_retriever.batch(
                queries,
                config={"max_concurrency": max_concurrency},
            )
            if queries
            else []
        )
        tagged_results: list[list[Document]] = []
        retrieval_stage_history = list(state.get("retrieval_stage_history", []))
        for task, documents in zip(tasks, results):
            retrieval_trace = (
                documents[0].metadata.get("_retrieval_trace") if documents else None
            )
            if isinstance(retrieval_trace, dict):
                retrieval_stage_history.append(
                    {
                        **retrieval_trace,
                        "round": state.get("retrieval_round", 0) + 1,
                        "task_id": task["task_id"],
                        "slot": task["slot"],
                    }
                )
            tagged_results.append(
                [
                    Document(
                        page_content=document.page_content,
                        metadata={
                            **{
                                key: value
                                for key, value in document.metadata.items()
                                if key != "_retrieval_trace"
                            },
                            "retrieval_task_ids": [task["task_id"]],
                            "retrieval_slot": task["slot"],
                        },
                    )
                    for document in documents
                ]
            )
        return {
            **state,
            "pending_queries": [],
            "pending_tasks": [],
            "executed_queries": state.get("executed_queries", []) + queries,
            "executed_tasks": state.get("executed_tasks", []) + tasks,
            "base_query_results": state.get("base_query_results", []) + tagged_results,
            "query_results": state.get("base_query_results", []) + tagged_results,
            "result_tasks": state.get("executed_tasks", []) + tasks,
            "retrieval_round": state.get("retrieval_round", 0) + 1,
            "retrieval_stage_history": retrieval_stage_history,
        }

    return _node


def expand_entity_links_node(
    parent_documents: dict[str, list[Document]],
    entity_index: dict[str, list[str]],
    seed_documents: int,
    max_linked_documents: int,
    chunks_per_document: int,
):
    def _node(state: RagState) -> RagState:
        base_results = state.get("base_query_results", state.get("query_results", []))
        tasks = state.get("executed_tasks", [])
        if (
            state.get("plan", {}).get("source_scope") != "multiple_sources"
            or state.get("plan", {}).get("strategy")
            not in {"multi_document", "conflicting", "completeness"}
        ):
            return {
                **state,
                "query_results": base_results,
                "result_tasks": tasks,
                "entity_expansions": [],
            }

        expanded_results: list[list[Document]] = []
        result_tasks: list[dict[str, str]] = []
        expansion_trace: list[dict[str, Any]] = []
        for index, documents in enumerate(base_results):
            expanded, links = expand_documents_by_entity_links(
                documents,
                parent_documents,
                entity_index,
                seed_documents=seed_documents,
                max_linked_documents=max_linked_documents,
                chunks_per_document=chunks_per_document,
            )
            task_id = tasks[index]["task_id"] if index < len(tasks) else "unknown"
            task = tasks[index] if index < len(tasks) else {
                "task_id": task_id,
                "requirement": "",
                "slot": "general",
                "query": "",
            }
            expanded_results.append(documents)
            result_tasks.append(task)
            linked_documents = [
                document
                for document in expanded
                if "entity_link" in document.metadata.get("retrieval_channels", [])
            ]
            if linked_documents:
                expanded_results.append(
                [
                    Document(
                        page_content=document.page_content,
                        metadata={
                            **document.metadata,
                            "retrieval_task_ids": list(
                                dict.fromkeys(
                                    [
                                        *document.metadata.get("retrieval_task_ids", []),
                                        task_id,
                                    ]
                                )
                            ),
                        },
                    )
                    for document in linked_documents
                ]
                )
                result_tasks.append({**task, "slot": "entity_link"})
            expansion_trace.append({"task_id": task_id, "linked_documents": links})
        return {
            **state,
            "query_results": expanded_results,
            "result_tasks": result_tasks,
            "entity_expansions": expansion_trace,
        }

    return _node

def expand_selected_documents_query_aware(
    selected_ids: list[str],
    candidate_groups: dict[str, list[Document]],
    parent_documents: dict[str, list[Document]],
    question: str,
    requirements: list[str],
    max_parent_chunks: int,
) -> list[Document]:
    """按问题相关性补齐父文档证据（R49c）。

    候选 chunk 始终优先；剩余父 chunk 去重后按 rank_candidate_chunks 相关性
    排序，而不是按父文档存储顺序截断，避免答案位于文档后部时被
    max_parent_chunks 挤出。与 _enrich_rerank_chunks 的语义保持一致。
    """
    selected: list[Document] = []
    for dsid in selected_ids:
        candidates = candidate_groups[dsid]
        if dsid not in parent_documents:
            selected.extend(candidates)
            continue
        existing_chunk_ids = {
            str(document.metadata.get("chunk_id")) for document in candidates
        }
        extra = [
            document
            for document in parent_documents[dsid]
            if str(document.metadata.get("chunk_id")) not in existing_chunk_ids
        ]
        combined = list(candidates)
        if extra:
            combined.extend(
                rank_candidate_chunks(question, requirements, extra)
            )
        selected.extend(combined[:max_parent_chunks])
    return selected


def expand_parents_node(
    parent_documents: dict[str, list[Document]],
    retrieval: RetrievalConfig,
    features: FeatureConfig,
):
    max_parent_chunks = retrieval.max_parent_chunks
    enabled = features.parent_expansion
    fusion_guard_enabled = features.fusion_rank_guard
    def _node(state: RagState) -> RagState:
        selected_ids = state.get("selected_document_ids", [])
        question = state.get("question", "")
        requirements = state.get("plan", {}).get("requirements", [])
        candidate_groups = state.get("candidate_groups", {})
        if not selected_ids:
            documents: list[Document] = []
        elif enabled:
            documents = expand_selected_documents_query_aware(
                selected_ids,
                candidate_groups,
                parent_documents=parent_documents,
                question=question,
                requirements=requirements,
                max_parent_chunks=max_parent_chunks,
            )
        else:
            documents = [
                document
                for dsid in selected_ids
                for document in candidate_groups.get(dsid, [])
            ]
        guard_documents = (
            list(state.get("guard_documents", [])) if fusion_guard_enabled else []
        )
        guard_ids = list(
            dict.fromkeys(
                str(document.metadata.get("dsid"))
                for document in guard_documents
                if document.metadata.get("dsid") in candidate_groups
            )
        )
        if not guard_ids:
            guard_parent_documents: list[Document] = []
        elif enabled:
            guard_parent_documents = expand_selected_documents_query_aware(
                guard_ids,
                candidate_groups,
                parent_documents=parent_documents,
                question=question,
                requirements=requirements,
                max_parent_chunks=max_parent_chunks,
            )
        else:
            guard_parent_documents = [
                document
                for dsid in guard_ids
                for document in candidate_groups.get(dsid, [])
            ]
        expansion_entry = {
            "round": state.get("retrieval_round", 0),
            "enabled": enabled,
            "document_ids": list(dict.fromkeys(selected_ids)),
            "chunk_ids": [
                str(document.metadata.get("chunk_id"))
                for document in documents
                if document.metadata.get("chunk_id")
            ],
        }
        return {
            **state,
            "retrieved_docs": documents + guard_documents,
            "answer_docs": documents,
            "guard_parent_documents": guard_parent_documents,
            "parent_expansion_history": state.get("parent_expansion_history", [])
            + [expansion_entry],
        }

    return _node
