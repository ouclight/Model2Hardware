"""C19 static candidate contracts; not backend selection or runtime execution."""

from pathlib import Path
from typing import Any

from model2hardware.expert_gate_analysis import audit_expert_gate
from model2hardware.expert_sources import run as expert_sources
from model2hardware.remaining_expert_sources import run


def candidate_case(family: str, *, fi_nvl_two_sided: bool | None = None) -> dict[str, Any]:
    if family not in {"marlin", "humming"}:
        raise ValueError("Unreviewed expert family")
    if fi_nvl_two_sided is not None and type(fi_nvl_two_sided) is not bool:
        raise ValueError("Boolean or unknown premise required")
    reasons = []
    if family == "marlin" and fi_nvl_two_sided is True:
        reasons.append("flashinfer_two_sided_not_supported")
    return {
        "family": family,
        "fi_nvl_two_sided_premise": fi_nvl_two_sided,
        "reasons": reasons,
        "admissible": False if reasons else None,
        "selected": False,
    }


def output_contract(input_dtype: str | None, *, deferred: bool) -> dict[str, Any]:
    if input_dtype not in {None, "BF16", "FP16", "FP32"} or type(deferred) is not bool:
        raise ValueError("Unreviewed output premise")
    return {
        "scope": "successful modular apply/_finalize return; not monolithic",
        "input_dtype_premise": input_dtype,
        "deferred": deferred,
        "returned_tensor_dtype": None if deferred else input_dtype,
        "selected": False,
        "note": "Destination storage dtype only; no accumulation or execution proof",
    }


def audit_remaining_experts(sources_root: Path = Path("sources")) -> dict[str, Any]:
    prior = audit_expert_gate(sources_root)
    receipt = run(sources_root)
    modular = expert_sources(sources_root)
    return {
        "purpose": "developer_remaining_expert_audit",
        "report_version": "m2c19-remaining-expert-1",
        "model_commit": prior["model_commit"],
        "runtime_commit": prior["runtime_commit"],
        "sources": receipt,
        "modular_sources": modular,
        "inherited_evidence": prior,
        "layer_indices": prior["layer_indices"],
        "cases": [candidate_case(f) for f in ("marlin", "humming")]
        + [candidate_case("marlin", fi_nvl_two_sided=True)],
        "contracts": {
            "MarlinExpertsBase": {
                "device_gate": "CUDA and capability >= 7.5",
                "mxfp4_weight_predicate": True,
                "activation_key_checked_by_quant_predicate": False,
                "constructor_caveat": (
                    "Requires supported w4a16/w8a16 config; predicate alone insufficient"
                ),
                "activation_gate": "apply_moe_activation_supported; batched uses masked helper",
                "parallel_gate": "not use_fi_nvl_two_sided_kernels",
                "batch_invariance": None,
                "remaining": (
                    "Resolve full class MRO and activation helpers before batch/SITU claim"
                ),
            },
            "HummingExpertsBase": {
                "device_gate": "has_humming() and CUDA and capability >= 7.5",
                "mxfp4_activation_keys": [
                    "None",
                    "kMxfp4Dynamic",
                    "kMxfp8Dynamic",
                    "kFp8DynamicTokenSym",
                    "kFp8Dynamic128Sym",
                ],
                "batch_invariance": True,
                "parallel_predicate": True,
                "activation_gate": "apply_moe_activation_supported",
                "input_quantization": (
                    "Usually deferred to Humming; block FP8 prequantizes before dispatch"
                ),
                "caveat": "Input quantization deferral is not output finalize deferral",
            },
        },
        "formats_and_reducers": {
            "MarlinExperts": ["Standard", "NoOP"],
            "BatchedMarlinExperts": ["BatchedExperts", "Delegate"],
            "HummingIndexedExperts": ["PaddedStandard", "NoOP"],
            "HummingGroupedExperts": ["PaddedStandard", "NoOP"],
            "BatchedHummingGroupedExperts": ["BatchedExperts", "Delegate"],
        },
        "output_producer": {
            "source": "modular_kernel.py:1596,1643; _finalize:1509-1550",
            "allocation": "hidden_states.new_empty(...output_hidden_dim...) before prepare",
            "normal_return": "sync/async finalize receives destination; _finalize returns output",
            "deferred_return": (
                "UnfinalizedMoEOutput bypasses _finalize; requires prepare/finalize opt-in"
            ),
            "cases": [
                output_contract(None, deferred=False),
                output_contract("BF16", deferred=False),
                output_contract("BF16", deferred=True),
            ],
        },
        "remaining": [
            "Concrete prepare/finalize selection, format compatibility and helper implementations",
            "Marlin MRO/batch-invariance and masked/unmasked SITU activation predicates",
            "Humming external helper availability, shapes and full candidate admission",
            "Actual latent input dtype, selected linear/norm backend and final merge",
        ],
        "backend_selected": None,
        "default_moe_output_dtype": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
