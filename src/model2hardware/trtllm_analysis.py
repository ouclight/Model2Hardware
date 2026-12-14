"""C15 TRTLLM class restrictions and successful-return storage contracts."""

from pathlib import Path
from typing import Any

from model2hardware.expert_sources import run as expert_sources
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified
from model2hardware.trtllm_sources import run

EXPERT = "vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py"
BASE = "vllm/model_executor/layers/fused_moe/"
CLASSES = (
    "TrtLlmMxfp4ExpertsMonolithic",
    "TrtLlmMxfp4Mxfp8ExpertsModular",
    "TrtLlmMxfp4ExpertsModular",
)
PROOFS = (
    ("order", BASE + "oracle/mxfp4.py", 231, 249),
    ("device_activation", EXPERT, 122, 153),
    ("monolithic_gates", EXPERT, 156, 205),
    ("monolithic_output", EXPERT, 225, 284),
    ("modular_gates", EXPERT, 287, 345),
    ("modular_output", EXPERT, 365, 424),
    ("quant_pairs", EXPERT, 488, 513),
    ("generic_gates", BASE + "modular_kernel.py", 640, 696),
    ("inherited", BASE + "modular_kernel.py", 749, 783),
    ("return_alias", BASE + "moe_output.py", 91, 122),
)


def class_case(
    name: str,
    *,
    batch_invariant: bool | None = None,
    activation_key: str | None = None,
    has_hash_routing: bool | None = None,
    require_decomposed: bool | None = None,
) -> dict[str, Any]:
    """Only report proven exclusions; passing these checks never proves admission.

    activation_key=None means unknown; 'unquantized' represents the upstream
    None activation quant key. Weight key is explicitly premised kMxfp4Static.
    """
    if name not in CLASSES or activation_key not in {None, "unquantized", "mxfp8"}:
        raise ValueError("C15 unreviewed class or activation quant key")
    if any(
        v is not None and type(v) is not bool
        for v in (batch_invariant, has_hash_routing, require_decomposed)
    ):
        raise ValueError("C15 requires boolean or unknown premises")
    mono = name == CLASSES[0]
    supported_keys = (
        ["unquantized", "mxfp8"] if mono else ["mxfp8" if name == CLASSES[1] else "unquantized"]
    )
    rejected = []
    if batch_invariant is True:
        rejected.append("batch_invariance_not_supported")
    if mono and has_hash_routing is True:
        rejected.append("monolithic_hash_routing_not_supported")
    if mono and require_decomposed is True:
        rejected.append("monolithic_disallowed_by_decomposed_requirement")
    if activation_key is not None and activation_key not in supported_keys:
        rejected.append("activation_quant_key_not_supported")
    return {
        "class": name,
        "weight_key_premise": "kMxfp4Static",
        "activation_key_premise": activation_key,
        "batch_invariant_premise": batch_invariant,
        "has_hash_routing_premise": has_hash_routing,
        "require_decomposed_premise": require_decomposed,
        "supported_activation_keys": supported_keys,
        "excluded_by_reviewed_checks": bool(rejected),
        "reasons": rejected,
        "admissible": False if rejected else None,
        "selected": False,
        "remaining_checks": [
            "CUDA capability family 100 and FlashInfer availability",
            "SITU requires FlashInfer SITU support; act_and_mul required",
            "Actual routing/parallel/activation format/LoRA and constructor prerequisites",
            "External kernel shape/layout applicability and successful execution",
        ],
    }


def output_contract(
    name: str, *, deferred: bool, destination_dtype: str | None = None
) -> dict[str, Any]:
    if name not in CLASSES or type(deferred) is not bool:
        raise ValueError("C15 invalid output contract")
    if destination_dtype not in {None, "BF16", "F16", "F32"}:
        raise ValueError("C15 unreviewed destination dtype")
    dtype = None if deferred else ("BF16" if name == CLASSES[0] else destination_dtype)
    return {
        "class": name,
        "deferred": deferred,
        "provided_destination_dtype_premise": destination_dtype,
        "finalized_output_dtype_under_successful_call": dtype,
        "output_kind": "UnfinalizedMoEOutput" if deferred else "finalized_destination",
        "internal_accumulation_dtype": None,
        "selected": False,
        "reason": "Deferred route rows are not a finalized token output"
        if deferred
        else "Monolithic BF16 destination plus shape/dtype/device/pointer return validation"
        if name == CLASSES[0]
        else "Modular kernel receives caller destination; no independent dtype inference",
    }


def audit_trtllm(sources_root: Path = Path("sources")) -> dict[str, Any]:
    receipt = run(sources_root)
    previous = expert_sources(sources_root)
    records = {r["path"]: r for s in (receipt, previous) for r in s["files"]}
    evidence = {}
    for key, path, first, last in PROOFS:
        record = records[path]
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / path,
            record["sha256"],
            record["bytes"],
        )
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("C15 invalid source range")
        evidence[key] = {**record, "lines": [first, last]}
    return {
        "purpose": "developer_trtllm_class_audit",
        "report_version": "m2c15-trtllm-1",
        "runtime_commit": RUNTIME_COMMIT,
        "sources": receipt,
        "evidence": evidence,
        "scope": "First TRTLLM candidate family; no Artifact/profile/device selection",
        "classes": [class_case(n) for n in CLASSES],
        "batch_invariant_cases": [class_case(n, batch_invariant=True) for n in CLASSES],
        "output_contracts": [
            output_contract(n, deferred=d) for n in CLASSES for d in (False, True)
        ],
        "conditions": [
            "Candidate order is not deployment availability or selection",
            "Inherited shape predicate True is not external kernel shape validation",
            "Monolithic requires no all2all kernels/EPLB, DP<=1 and supported routing enum",
            "Modular accepts routing/parallel predicates but retains all generic gates",
            "C13 batch-invariant example cannot use any of these three classes",
        ],
        "remaining": [
            "Bind actual KIMI routing/configuration to candidate exclusions",
            "Review DeepGEMM/Marlin/Humming and successful prepare/finalize chains",
            "Baseline MoE outputs remain unknown; no product backfill",
        ],
        "backend_selected": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
