"""C18 declaration absence and DeepGEMM FP4 exclusions; never run upstream."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from model2hardware.expert_gate_sources import run
from model2hardware.router_analysis import audit_router
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified
from model2hardware.source_ids import MODEL_COMMIT, MODEL_REPOSITORY


def substitution_absence(root: dict[str, Any], text: dict[str, Any]) -> dict[str, Any]:
    """Prove absence only; declarations require their own parser/validation."""
    approximate = text.get("approximate_experts")
    if approximate is None:
        approximate = root.get("approximate_experts")
    compression = root.get("compression_config")
    transform = compression.get("transform_config") if isinstance(compression, Mapping) else None
    declared = transform.get("expert_substitution") if isinstance(transform, Mapping) else None
    conflict = approximate is not None and declared is not None
    absent = approximate is None and declared is None
    return {
        "declarations_absent": absent,
        "conflicting_declarations": conflict,
        "substitution_present": False if absent else None,
        "require_decomposed_backend": False if absent else None,
        "scope": "C17 router; runtime HF config preserves these declarations without injection",
    }


def deepgemm_case(
    *,
    batch_invariant: bool | None = None,
    activation_key: str | None = None,
    fi_nvl_two_sided: bool | None = None,
    fi_nvl_one_sided: bool | None = None,
) -> dict[str, Any]:
    for value in (batch_invariant, fi_nvl_two_sided, fi_nvl_one_sided):
        if value is not None and type(value) is not bool:
            raise ValueError("C18 boolean or unknown premise required")
    if activation_key not in {None, "fp8_dynamic_128_sym", "mxfp8", "unquantized"}:
        raise ValueError("C18 unreviewed activation key")
    reasons = []
    if batch_invariant is True:
        reasons.append("batch_invariance_not_supported")
    if activation_key is not None and activation_key != "fp8_dynamic_128_sym":
        reasons.append("activation_quant_key_not_supported")
    if fi_nvl_two_sided is True or fi_nvl_one_sided is True:
        reasons.append("flashinfer_nvlink_parallel_mode_not_supported")
    return {
        "class": "DeepGemmFP4Experts",
        "weight_key_premise": "kMxfp4Static",
        "activation_key_premise": activation_key,
        "batch_invariant_premise": batch_invariant,
        "fi_nvl_two_sided_premise": fi_nvl_two_sided,
        "fi_nvl_one_sided_premise": fi_nvl_one_sided,
        "situ_predicate_supported": True,
        "activation_format": "PaddedStandard",
        "reasons": reasons,
        "admissible": False if reasons else None,
        "selected": False,
    }


def audit_expert_gate(sources_root: Path = Path("sources")) -> dict[str, Any]:
    prior = audit_router(sources_root)
    receipt = run(sources_root)
    record = prior["config_evidence"]
    root = json.loads(
        _read_verified(
            sources_root / "models" / MODEL_REPOSITORY / MODEL_COMMIT / "config.json",
            record["sha256"],
            record["bytes"],
        )
    )
    evidence = {}
    for record in receipt["files"]:
        _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / record["path"],
            record["sha256"],
            record["bytes"],
        )
        evidence[record["path"]] = record
    return {
        "purpose": "developer_expert_gate_audit",
        "report_version": "m2c18-expert-gate-1",
        "model_commit": MODEL_COMMIT,
        "runtime_commit": RUNTIME_COMMIT,
        "sources": receipt,
        "evidence": evidence,
        "config_evidence": prior["config_evidence"],
        "router_resolution": prior["resolution"],
        "inherited_evidence": prior["candidate_evidence"],
        "layer_indices": prior["layer_indices"],
        "substitution": substitution_absence(root, root["text_config"]),
        "deepgemm_cases": [
            deepgemm_case(),
            deepgemm_case(batch_invariant=True),
            deepgemm_case(activation_key="fp8_dynamic_128_sym"),
        ],
        "deepgemm_source_contract": {
            "oracle_activation_key": "kFp8Dynamic128Sym",
            "device_gate": "is_deep_gemm_supported() and capability family 100 or 120",
            "act_and_mul_required": True,
            "quant_pair": ["kMxfp4Static", "kFp8Dynamic128Sym"],
            "output": "apply writes caller destination via deepgemm_unpermute_and_reduce",
            "finalized_output_dtype": None,
            "internal_accumulation_dtype": None,
            "note": "FP8 intermediate views do not prove final output or accumulation dtype",
        },
        "remaining": [
            "Marlin/Humming and prepare/finalize implementations",
            "DeepGEMM helper/device applicability and output buffer producer",
            "Runtime configuration injection/overrides are outside the absence proof",
        ],
        "backend_selected": None,
        "default_moe_output_dtype": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
