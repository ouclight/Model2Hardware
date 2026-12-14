"""C21 reducer/quantization boundaries; no upstream execution or resource backfill."""

from pathlib import Path
from typing import Any

from model2hardware.mlp_sources import run as mlp_sources
from model2hardware.prepare_finalize_analysis import audit_prepare_finalize
from model2hardware.reduction_sources import run


def noop_case(*, destination: bool, same_object: bool | None = None) -> dict[str, Any]:
    if type(destination) is not bool or (same_object is not None and type(same_object) is not bool):
        raise ValueError("Explicit boolean or unknown identity required")
    if not destination and same_object is not None:
        raise ValueError("Identity requires a destination")
    action = (
        "return_source"
        if not destination
        else (
            "return_destination"
            if same_object is True
            else "shape_check_and_copy"
            if same_object is False
            else None
        )
    )
    return {
        "destination_present": destination,
        "same_python_object": same_object,
        "action": action,
        "logical_bytes": None,
        "selected": False,
    }


def quantization_case(
    mode: str | None,
    *,
    defer: bool | None,
    xpu: bool | None = None,
    emulation: bool | None = False,
) -> dict[str, Any]:
    if mode not in {None, "unquantized", "fp8", "int8", "nvfp4", "mxfp4", "mxfp8"}:
        raise ValueError("Unreviewed quantization mode")
    for value in (defer, xpu, emulation):
        if value is not None and type(value) is not bool:
            raise ValueError("Boolean or unknown premise required")
    action = None
    if defer is True:
        action = "input_alias_no_scale"
    elif defer is False and mode == "unquantized":
        action = "input_and_scale_alias"
    elif defer is False and mode is not None and emulation is not None:
        if (
            (mode == "int8" and emulation)
            or (mode == "mxfp4" and xpu is False and not emulation)
            or (mode == "mxfp8" and xpu is False and emulation)
        ):
            action = "raises_not_implemented"
        elif (
            mode not in {"mxfp4", "mxfp8"}
            or xpu is not None
            or (mode == "mxfp4" and emulation)
            or (mode == "mxfp8" and not emulation)
        ):
            action = "delegate_quantization_helper"
    return {
        "mode": mode,
        "defer_input_quant": defer,
        "xpu": xpu,
        "emulation": emulation,
        "action": action,
        "output_storage_dtype": None,
        "selected": False,
    }


def early_reduce_case(
    *,
    transform: bool,
    commutative: bool,
    sequence_parallel: bool,
    tp_size: int,
    ep_size: int,
    already_reduced: bool,
) -> bool:
    for value in (transform, commutative, sequence_parallel, already_reduced):
        if type(value) is not bool:
            raise ValueError("Explicit boolean premise required")
    if any(type(v) is not int or v < 1 for v in (tp_size, ep_size)):
        raise ValueError("Positive parallel sizes required")
    return (
        transform
        and not commutative
        and not sequence_parallel
        and (tp_size > 1 or ep_size > 1)
        and not already_reduced
    )


def audit_reduction(sources_root: Path = Path("sources")) -> dict[str, Any]:
    prior = audit_prepare_finalize(sources_root)
    receipt = run(sources_root)
    runner = mlp_sources(sources_root)
    return {
        "purpose": "developer_reduction_audit",
        "report_version": "m2c21-reduction-1",
        "sources": receipt,
        "runner_sources": runner,
        "inherited_evidence": prior,
        "layer_indices": prior["layer_indices"],
        "noop_cases": [
            noop_case(destination=False),
            noop_case(destination=True),
            noop_case(destination=True, same_object=True),
            noop_case(destination=True, same_object=False),
        ],
        "reducer_contracts": {
            "Delegate": "Direct apply raises; caller must replace with concrete reducer",
            "NoOP": "Already weighted/reduced; identity check is Python is, not shared storage",
            "Contiguous": {
                "shape": "[M,topk,K], flatten view accepted; target [M,K]",
                "weight": "In-place mul unless router weight applied to input",
                "allocation": "Missing target allocated with source dtype/device",
                "sum": "ops.moe_sum writes target; native accumulation not proved",
            },
            "NaiveBatched": {
                "destination": "Allocate zeros or clear supplied output",
                "weight": "Local gathered rows weighted unless already applied on input",
                "write": "index_add_ of gathered.to(output.dtype)",
                "scope": "Not selected by the C20 local Standard pairing",
            },
        },
        "quantization_cases": [
            quantization_case(None, defer=None),
            quantization_case(None, defer=True),
            *[
                quantization_case(m, defer=False, xpu=False, emulation=e)
                for m in ("unquantized", "fp8", "int8", "nvfp4", "mxfp4", "mxfp8")
                for e in (False, True)
            ],
        ],
        "runner_contract": {
            "source": "runner/moe_runner.py:369-410,461-490,729-739,775-814",
            "input": "Routed transform returns its tensor (tuple first); shared retains original",
            "pretransformed": "Non-null shared_experts_input skips routed input transform",
            "sequence": [
                "trim routed output",
                "conditional early TP reduce",
                "match shared reduction",
                "routed scale",
                "output transform",
                "out-of-place shared+routed add",
                "conditional final reduce/zero expert",
            ],
            "early_reduce_tp1": early_reduce_case(
                transform=True,
                commutative=False,
                sequence_parallel=False,
                tp_size=1,
                ep_size=1,
                already_reduced=False,
            ),
            "early_reduce_tp2": early_reduce_case(
                transform=True,
                commutative=False,
                sequence_parallel=False,
                tp_size=2,
                ep_size=1,
                already_reduced=False,
            ),
            "dtype": (
                "Transforms/merge have no explicit cast here; actual linear/norm still required"
            ),
        },
        "remaining": [
            "NVFP4 emulation delegation additionally requires a non-null input scale",
            "Native moe_sum accumulation and quantization helper outputs",
            "Humming external dependencies and actual latent linear/norm providers",
            "Concrete dtype/alias/shape premises before resource integration",
        ],
        "backend_selected": None,
        "default_moe_output_dtype": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
