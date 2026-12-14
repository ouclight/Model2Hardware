"""C22 pinned native accumulation and local MXFP8 output contracts."""

from pathlib import Path
from typing import Any

from model2hardware.activation_sources import run as activation_sources
from model2hardware.native_boundary_sources import run
from model2hardware.reduction_analysis import audit_reduction


def sum_contract(dtype: str | None, *, matching_output: bool | None) -> dict[str, Any]:
    if dtype not in {None, "BF16", "FP16", "F32"}:
        raise ValueError("Unreviewed scalar type")
    if matching_output is not None and type(matching_output) is not bool:
        raise ValueError("Boolean or unknown match required")
    valid = dtype is not None and matching_output is True
    return {
        "input_dtype_premise": dtype,
        "matching_output_premise": matching_output,
        "accumulation_dtype": "F32" if valid else None,
        "written_scalar_dtype": dtype if valid else None,
        "status": "conditional_contract" if valid else "unresolved",
        "scope": (
            "Successfully instantiated CUDA scalar/vector templates; valid shape/device/layout"
        ),
        "admissible": None,
        "selected": False,
    }


def mxfp8_contract(provider: str, *, width: int, rows: int) -> dict[str, Any]:
    if provider not in {"torch", "triton", "flashinfer", "xpu", "unselected"}:
        raise ValueError("Unreviewed provider")
    if any(type(v) is not int or v < 1 for v in (width, rows)) or width % 32:
        raise ValueError("Positive 2D shape with width multiple of 32 required")
    local = provider in {"torch", "triton"}
    return {
        "provider_premise": provider,
        "scope": "2D non-swizzled successful local path",
        "value_dtype": "float8_e4m3fn" if local else None,
        "scale_dtype": "uint8_UE8M0" if local else None,
        "value_shape": [rows, width] if local else None,
        "scale_shape": [rows, width // 32] if local else None,
        "selected": False,
        "admissible": None,
    }


def audit_native_boundary(sources_root: Path = Path("sources")) -> dict[str, Any]:
    prior = audit_reduction(sources_root)
    receipt = run(sources_root)
    wrapper = activation_sources(sources_root)
    return {
        "purpose": "developer_native_boundary_audit",
        "report_version": "m2c22-native-1",
        "sources": receipt,
        "wrapper_sources": wrapper,
        "inherited_evidence": prior,
        "layer_indices": prior["layer_indices"],
        "sum_evidence": {
            "wrapper": "vllm/_custom_ops.py:2068-2074 -> torch.ops._moe_C.moe_sum",
            "binding": "csrc/moe/torch_bindings.cpp:39,174",
            "kernels": "moe_align_sum_kernels.cu:420-539,830-1003",
            "accumulator": "float acc[VEC] or float x; explicit float reads and scalar_t writes",
            "destination": "Contiguous required; pointer interpreted using input scalar_t",
            "obligation": "Matching output dtype is a caller premise, not an explicit dtype check",
            "vectorization": "Hidden stride=1, dimensions/row strides and pointers 16B-aligned",
            "fallback": "Stride-aware scalar input reads; no implicit input contiguous copy",
            "padding": "Optional topk/expert-map masking; not selected for C21 Contiguous caller",
            "cases": [
                sum_contract(None, matching_output=None),
                sum_contract("BF16", matching_output=True),
                sum_contract("BF16", matching_output=False),
            ],
        },
        "mxfp8_evidence": {
            "source": "mxfp8_utils.py:10-13,40-87,179-214,230-271,330-340",
            "dispatch": "Available FlashInfer first; then 2D non-swizzled ROCm Triton; else torch",
            "compiled": (
                "Custom op registered to same impl; fake allocation is not runtime evidence"
            ),
            "torch_compute": "FP32 blocked values, amax and exponent scale calculation",
            "caveat": "External FlashInfer/XPU output not proved by local constants or fake impl",
            "cases": [
                mxfp8_contract(p, width=64, rows=1)
                for p in ("torch", "triton", "flashinfer", "xpu", "unselected")
            ],
            "shape_scope": "Synthetic contract example only, not KIMI deployment dimensions",
        },
        "remaining": [
            "Native dispatch build/device validity and caller dtype premises",
            "FlashInfer/Humming dependencies; other quantization implementations",
            "Actual latent linear/norm providers; no full MoE dtype closure",
        ],
        "backend_selected": None,
        "default_moe_output_dtype": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
