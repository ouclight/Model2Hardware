"""C20 conditional no-DP/EP assembly contracts, without importing upstream."""

import ast
from pathlib import Path
from typing import Any

from model2hardware.prepare_finalize_sources import run
from model2hardware.remaining_expert_analysis import audit_remaining_experts
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified

FORMATS = ("Standard", "PaddedStandard", "BatchedExperts")


def format_compatible(experts: str, prepare: str) -> bool:
    """Directional storage-format check only; never an admission decision."""
    if experts not in FORMATS or prepare not in FORMATS:
        raise ValueError("Unreviewed activation format")
    return experts == prepare or (experts == "PaddedStandard" and prepare == "Standard")


def local_branch(
    *,
    passthrough: bool | None,
    all2all: bool | None,
    allow_new: bool | None,
    xpu_batched: bool | None,
    dp_size: int | None,
    monolithic: bool | None,
) -> dict[str, Any]:
    for value in (passthrough, all2all, allow_new, xpu_batched, monolithic):
        if value is not None and type(value) is not bool:
            raise ValueError("Boolean or unknown premise required")
    if dp_size is not None and (type(dp_size) is not int or dp_size < 1):
        raise ValueError("Positive DP size or unknown required")
    branch = None
    if passthrough is True:
        branch = "passthrough_outside_scope"
    elif passthrough is False and all2all is False:
        if allow_new is False:
            branch = "no_new_interface"
        elif allow_new is True:
            if xpu_batched is True:
                branch = "xpu_batched_outside_scope"
            elif xpu_batched is False and dp_size is not None:
                if dp_size > 1:
                    branch = "naive_dp_ep_outside_scope"
                elif monolithic is not None:
                    branch = "NoDPEPMonolithic" if monolithic else "NoDPEPModular"
    return {"branch": branch, "selected": False, "admissible": None}


def pairing(experts: str, prepare: str, *, batch_invariant: bool) -> dict[str, Any]:
    if type(batch_invariant) is not bool:
        raise ValueError("Explicit batch-invariance premise required")
    formats = {
        "MarlinExperts": "Standard",
        "BatchedMarlinExperts": "BatchedExperts",
        "HummingIndexedExperts": "PaddedStandard",
        "HummingGroupedExperts": "PaddedStandard",
        "BatchedHummingGroupedExperts": "BatchedExperts",
    }
    if experts not in formats:
        raise ValueError("Unreviewed experts class")
    compatible = format_compatible(formats[experts], prepare)
    reasons = []
    if not compatible:
        reasons.append("activation_format_mismatch")
    if batch_invariant and experts in {"MarlinExperts", "BatchedMarlinExperts"}:
        reasons.append("batch_invariance_not_supported")
    return {
        "class": experts,
        "prepare_format": prepare,
        "batch_invariant_premise": batch_invariant,
        "format_compatible": compatible,
        "reasons": reasons,
        "admissible": False if reasons else None,
        "selected": False,
    }


def class_methods(text: str, name: str) -> list[str]:
    """Inspect declarations only; never import a fixed upstream module."""
    classes = [n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == name]
    if len(classes) != 1:
        raise ValueError("Expected exactly one source class")
    return sorted(n.name for n in classes[0].body if isinstance(n, ast.FunctionDef))


def audit_prepare_finalize(sources_root: Path = Path("sources")) -> dict[str, Any]:
    prior = audit_remaining_experts(sources_root)
    receipt = run(sources_root)
    texts = {}
    for record in receipt["files"]:
        texts[record["path"]] = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / record["path"],
            record["sha256"],
            record["bytes"],
        ).decode("utf-8")
    mixin = class_methods(
        texts["vllm/model_executor/layers/fused_moe/experts/lora_experts_mixin.py"],
        "LoRAExpertsMixin",
    )
    classes = list(prior["formats_and_reducers"])
    return {
        "purpose": "developer_prepare_finalize_audit",
        "report_version": "m2c20-prepare-1",
        "sources": receipt,
        "inherited_evidence": prior,
        "layer_indices": prior["layer_indices"],
        "scope": "Conditional no-passthrough/no-all2all, new interface, non-XPU-batched, DP=1",
        "local_cases": [
            local_branch(
                passthrough=False,
                all2all=False,
                allow_new=True,
                xpu_batched=False,
                dp_size=1,
                monolithic=m,
            )
            for m in (False, True)
        ],
        "format_matrix": [
            {"experts": e, "prepare": p, "compatible": format_compatible(e, p)}
            for e in FORMATS
            for p in FORMATS
        ],
        "pairings": [
            pairing(c, "Standard", batch_invariant=b) for c in classes for b in (False, True)
        ],
        "marlin_inheritance": {
            "mixin_declared_methods": mixin,
            "batch_invariance_provider": "FusedMoEExperts._supports_batch_invariance returns False",
            "chain": (
                "MarlinExperts / LoRAExpertsMixin / MarlinExpertsBase / FusedMoEExpertsModular"
            ),
            "batched_chain": "BatchedMarlinExperts / MarlinExpertsBase / FusedMoEExpertsModular",
            "situ_unmasked_predicate": True,
            "situ_masked_predicate": True,
            "activation_scope": "Membership predicates only, not kernel execution or beta validity",
        },
        "local_contract": {
            "format": "Standard",
            "num_dispatchers": 1,
            "output_is_reduced": False,
            "topk_indices_dtype": None,
            "supports_deferred_moe_finalize": True,
            "prepare": "defer_input_quant returns input alias and no scale; else quantize helper",
            "router_weight_on_input": "Only topk=1; otherwise assertion, not silent support",
            "modular_finalize": "Delegate replaced by Contiguous; reducer writes caller output",
            "monolithic_finalize": "Returns expert result unchanged; no dtype conversion",
            "quantization_deferral_is_output_deferral": False,
        },
        "remaining": [
            "Concrete deployment parallel/backend selection remains unset",
            "Reducer and quantization helper implementations; external Humming applicability",
            "Actual latent input precision and final merge; DP/EP and passthrough branches",
        ],
        "backend_selected": None,
        "default_moe_output_dtype": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
