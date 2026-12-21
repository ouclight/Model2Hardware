"""F01 conditional type-chain composition, never a deployment selector."""

from pathlib import Path
from typing import Any

from model2hardware.dispatch_analysis import audit_dispatch, norm_contract
from model2hardware.kda_producer_sources import verify as verify_linear_sources
from model2hardware.native_boundary_analysis import audit_native_boundary
from model2hardware.prepare_finalize_analysis import pairing
from model2hardware.remaining_expert_analysis import output_contract
from model2hardware.runtime_profile import load_runtime_baseline
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified


def chain_case(
    *,
    input_dtype: str | None,
    shared_dtype: str | None,
    linear: str,
    expert: str,
    norm: str,
    deferred: bool = False,
) -> dict[str, Any]:
    """Compose only reviewed CUDA/no-residual/TP=EP=1 storage contracts.

    BF16 input/weights, ordinary loader, no autocast or online overrides,
    successful calls and local Standard prepare are premises, not detected facts.
    Even an unbroken type chain does not prove expert admission or execution.
    """
    if input_dtype not in {None, "BF16"} or shared_dtype not in {None, "BF16"}:
        raise ValueError("Only BF16 or unknown premises reviewed")
    if linear not in {"unselected", "auto_cuda", "batch_invariant_bf16", "torch214_native_2d_bf16"}:
        raise ValueError("Unreviewed linear case")
    if norm not in {"unselected", "native", "vllm_c", "oink"}:
        raise ValueError("Unreviewed norm case")
    if type(deferred) is not bool:
        raise ValueError("Explicit finalize premise required")
    batch = linear == "batch_invariant_bf16"
    compatibility = pairing(expert, "Standard", batch_invariant=batch)
    rejected = compatibility["admissible"] is False
    typed_linear = batch or linear == "torch214_native_2d_bf16"
    down = input_dtype if typed_linear else None
    routed = output_contract(down, deferred=deferred)["returned_tensor_dtype"]
    normalized = (
        norm_contract(norm, routed)["output_dtype_under_successful_call"]
        if norm != "unselected"
        else None
    )
    up = normalized if typed_linear else None
    merged = "BF16" if up == shared_dtype == "BF16" and not rejected else None
    blockers = list(compatibility["reasons"])
    if not typed_linear:
        blockers.append("actual_linear_and_F_linear_fallback_contract_unresolved")
    if input_dtype is None:
        blockers.append("input_storage_dtype_unresolved")
    if shared_dtype is None:
        blockers.append("shared_output_dtype_unresolved")
    if norm in {"unselected", "oink"}:
        blockers.append("norm_provider_or_external_output_unresolved")
    if deferred:
        blockers.append("deferred_output_not_a_final_tensor_contract")
    stages = [
        ("input", input_dtype),
        ("latent_down", down),
        ("expert_finalized", routed),
        ("latent_norm", normalized),
        ("latent_up", up),
        ("shared_routed_merge", merged),
    ]
    return {
        "premises": {
            "input_dtype": input_dtype,
            "shared_dtype": shared_dtype,
            "linear": linear,
            "expert": expert,
            "norm": norm,
            "deferred": deferred,
        },
        "stages": [
            {
                "stage": stage,
                "storage_dtype_under_premises": dtype if not rejected else None,
                "compute_dtype": None,
                "accumulation_dtype": None,
            }
            for stage, dtype in stages
        ],
        "native_norm_variance_dtype": "F32" if norm == "native" and not rejected else None,
        "compatibility": compatibility,
        "type_blockers": blockers,
        "admission_blockers": [
            "Concrete device/shape/quantization/dependency gates not all proven",
            "Runtime provider priority and matching loader/override conditions not selected",
        ],
        "status": "rejected" if rejected else "conditional_type_chain" if merged else "unresolved",
        "merged_output_dtype_under_premises": merged,
        "default_moe_output_dtype": None,
        "selected": False,
        "admissible": False if rejected else None,
    }


def audit_precision_chain(sources_root: Path = Path("sources")) -> dict[str, Any]:
    """Verify existing receipts and compose C13/C14/C20/C22 without backfill."""
    prior = audit_native_boundary(sources_root)
    dispatch = audit_dispatch(sources_root)
    profile = load_runtime_baseline()
    linear_receipt = verify_linear_sources(sources_root)
    records = {r["path"]: r for r in linear_receipt["files"]}
    evidence = {}
    for key, path, first, last in (
        ("linear_apply", "vllm/model_executor/layers/linear.py", 235, 245),
        ("auto_cuda", "vllm/model_executor/layers/utils.py", 566, 637),
        ("linear_selection", "vllm/model_executor/layers/utils.py", 861, 893),
        ("batch_allocation", "vllm/model_executor/determinism/batch_invariant.py", 284, 303),
        ("batch_bridge", "vllm/model_executor/determinism/batch_invariant.py", 775, 781),
        ("batch_entry", "vllm/model_executor/determinism/batch_invariant.py", 1147, 1153),
    ):
        record = records[path]
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / path,
            record["sha256"],
            record["bytes"],
        )
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("Invalid precision-chain source range")
        evidence[key] = {**record, "lines": [first, last]}
    cases = [
        chain_case(
            input_dtype="BF16",
            shared_dtype="BF16",
            linear=linear,
            expert=expert,
            norm=norm,
        )
        for linear in ("auto_cuda", "batch_invariant_bf16")
        for expert in ("MarlinExperts", "HummingIndexedExperts", "BatchedHummingGroupedExperts")
        for norm in ("native", "vllm_c", "oink")
    ]
    return {
        "purpose": "developer_f01_precision_chain_audit",
        "report_version": "m2-f01-chain-1",
        "inherited_evidence": prior,
        "dispatch_evidence": dispatch,
        "linear_evidence": evidence,
        "approved_profile": {"sha256": profile.sha256, **profile.as_dict()},
        "unexpressed_conditions": [
            "VLLM_BATCH_INVARIANT",
            "linear_backend",
            "norm_provider_priority",
            "external_dependency_versions",
            "autocast_and_online_override_exclusions",
        ],
        "layer_indices": prior["layer_indices"],
        "scope": "CUDA, ordinary loader, no autocast/online overrides, local Standard, "
        "TP=EP=1, successful modular finalized calls, no residual shortcut",
        "cases": cases,
        "evidence_map": {
            "latent_down_up": "linear_evidence; C11 normalization/loading premises",
            "expert_finalized": "inherited_evidence C19 allocation / C20 format and batch gates",
            "latent_norm": "dispatch_evidence native_norm / c_norm / oink_norm / priority",
            "shared_routed_merge": "inherited_evidence C21 runner; BF16 shared branch premise",
            "attnres_consumer": "Not a producer proof; C9/C10 remain 95/187 conditionally closed",
        },
        "remaining": [
            "Auto CUDA skinny/F.linear and actual latent down/up output contract",
            "Humming external implementation and full admission under compatible conditions",
            "Actual norm priority/provider and any selected external dependency version",
            "Input/shared dtype premises and all 92 layer instances before product integration",
        ],
        "baseline_moe_outputs_unknown": len(prior["layer_indices"]),
        "f01_complete": False,
        "backend_selected": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
