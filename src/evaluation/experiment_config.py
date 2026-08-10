from __future__ import annotations

import copy
from typing import Any


ABLATION_VARIANTS: dict[str, dict[str, Any]] = {
    "main": {},
    "dense_only": {"retrieval.mode": "dense"},
    "bm25_only": {"retrieval.mode": "bm25"},
    "hybrid_rank_sum": {"retrieval.mode": "rank_sum"},
    "fixed_planning": {"features.adaptive_planning": False},
    "no_rerank": {"features.llm_rerank": False},
    "no_fusion_guard": {"features.fusion_rank_guard": False},
    "no_parent_expansion": {"features.parent_expansion": False},
    "no_followup": {"features.evidence_followup": False},
    "no_answer_repair": {"features.answer_repair": False},
}


def _set_path(config: dict[str, Any], path: str, value: Any) -> None:
    target = config
    keys = path.split(".")
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value


def apply_experiment_variant(config: dict[str, Any], variant: str) -> dict[str, Any]:
    """在完整 main 配置上应用一个预注册的单变量消融。"""
    if variant not in ABLATION_VARIANTS:
        raise ValueError(f"Unknown ablation variant: {variant}")
    resolved = copy.deepcopy(config)
    for path, value in ABLATION_VARIANTS[variant].items():
        _set_path(resolved, path, value)
    resolved["experiment"]["variant"] = variant
    return resolved


def validate_ablation_registry() -> None:
    for name, overrides in ABLATION_VARIANTS.items():
        if name == "main":
            if overrides:
                raise ValueError("main must not override the frozen baseline")
            continue
        if len(overrides) != 1:
            raise ValueError(f"{name} must change exactly one configuration path")


validate_ablation_registry()
