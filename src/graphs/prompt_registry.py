from __future__ import annotations

from src.chains.langchain_rag import ANSWER_PROMPT
from src.graphs.answer_nodes import ANSWER_REPAIR_PROMPT
from src.graphs.evidence_nodes import EVIDENCE_PROMPT, EVIDENCE_REPAIR_PROMPT
from src.graphs.planning import PLAN_PROMPT
from src.graphs.rerank_nodes import (
    RERANK_PROMPT,
    RERANK_VERIFY_FINAL_PROMPT,
    RERANK_VERIFY_GROUP_PROMPT,
    RERANK_VERIFY_PROMPT_VERSION,
)


def benchmark_prompt_texts() -> dict[str, str]:
    """返回全部影响主流程行为的 prompt，供协议统一签名。"""
    return {
        "planning": PLAN_PROMPT,
        "rerank": RERANK_PROMPT,
        "rerank_verify_group": RERANK_VERIFY_GROUP_PROMPT,
        "rerank_verify_final": RERANK_VERIFY_FINAL_PROMPT,
        "rerank_verify_version": RERANK_VERIFY_PROMPT_VERSION,
        "evidence": EVIDENCE_PROMPT,
        "evidence_repair": EVIDENCE_REPAIR_PROMPT,
        "answer": str(ANSWER_PROMPT),
        "answer_repair": ANSWER_REPAIR_PROMPT,
    }
