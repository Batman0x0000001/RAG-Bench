from __future__ import annotations

import re

from langchain_core.language_models import BaseChatModel

from src.chains.langchain_rag import ANSWER_PROMPT, format_context
from src.graphs.evidence_nodes import EvidenceStatus
from src.graphs.node_utils import format_retrieval_guidance
from src.graphs.state import RagState
from src.observability.telemetry import invoke_text_model

ANSWER_REPAIR_PROMPT = """Revise the draft answer using only the provided context.
The evidence assessment marked the evidence sufficient, but the draft claims that a requested
item is unknown, unavailable, or not provided. Treat that assessment as a routing signal, not
proof: resolve the contradiction only when the context or documented semantics support it.
Never infer exact numbers, labels, configuration mappings, or current/previous behavior from
an analogous metric, field, or document. If direct support is genuinely absent, retain the
limitation instead of inventing an answer. For parameter normalization, an omitted field is
unset; when the context says unset values fall back to defaults, omission does too unless an
exception is documented. Label any such minimal semantic inference. Do not mention this
revision process and return only the corrected answer.

Question:
{question}

Required coverage:
{requirements}

Evidence assessment:
{retrieval_guidance}

Applicable semantic rules:
{semantic_rules}

Context:
{context}

Draft answer:
{answer}
"""

def generate_answer_node(llm: BaseChatModel):
    def _node(state: RagState) -> RagState:
        if state.get("evidence_status") != EvidenceStatus.SUFFICIENT.value:
            missing = "; ".join(state.get("missing_evidence", []))
            answer = "The available evidence is insufficient to answer reliably."
            if missing:
                answer += f" Missing evidence: {missing}."
            return {**state, "answer": answer, "answer_repaired": False}

        plan = state["plan"]
        prompt_value = ANSWER_PROMPT.invoke(
            {
                "question": state["question"],
                "requirements": "\n".join(f"- {x}" for x in plan["requirements"]),
                "retrieval_guidance": format_retrieval_guidance(state),
                "context": format_context(state.get("answer_docs", [])),
            }
        )
        answer, model_calls = invoke_text_model(
            llm,
            prompt_value,
            node="generate_answer",
            state=state,
        )
        return {
            **state,
            "answer": answer,
            "answer_repaired": False,
            "model_calls": model_calls,
        }

    return _node


_INSUFFICIENT_ANSWER_PATTERNS = (
    r"(?:provided )?context (?:does not|doesn't) (?:provide|state|describe|specify)",
    r"(?:unknown|unavailable|cannot be determined|can't be determined) "
    r"(?:from|in) (?:the )?(?:provided )?context",
    r"(?:insufficient|not enough) (?:evidence|information)",
)


def route_after_generation(state: RagState) -> str:
    if not state.get("evidence_sufficient", False):
        return "end"
    answer = state.get("answer", "").lower()
    if any(re.search(pattern, answer) for pattern in _INSUFFICIENT_ANSWER_PATTERNS):
        return "repair_answer"
    return "end"


def repair_answer_node(llm: BaseChatModel):
    def _node(state: RagState) -> RagState:
        plan = state["plan"]
        original_answer = state.get("answer", "")
        lowered_question = state["question"].lower()
        is_null_omission_comparison = (
            "null" in lowered_question
            and any(
                phrase in lowered_question
                for phrase in ("omit", "leaving it out", "left out", "missing field")
            )
        )
        semantic_rules = (
            "A missing parameter is unset. Therefore, when explicit null is documented "
            "as unset and unset falls back to defaults, omission also falls back to "
            "defaults unless an exception is present. The revised answer must state both "
            "sides of this comparison."
            if is_null_omission_comparison
            else "No additional deterministic semantic rule applies."
        )
        prompt = ANSWER_REPAIR_PROMPT.format(
                    question=state["question"],
                    requirements="\n".join(f"- {x}" for x in plan["requirements"]),
                    retrieval_guidance=format_retrieval_guidance(state),
                    semantic_rules=semantic_rules,
                    context=format_context(state.get("answer_docs", [])),
                    answer=original_answer,
                )
        answer, model_calls = invoke_text_model(
            llm,
            prompt,
            node="repair_answer",
            state=state,
        )
        return {
            **state,
            "original_answer": original_answer,
            "answer": answer,
            "answer_repaired": True,
            "model_calls": model_calls,
        }

    return _node
