"""F04-B. Single-group routing evidence, independent of product resource accounting."""

import math
import struct
from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact
from model2hardware.conv_conditions import verify_case_sources
from model2hardware.kimi3 import _check_scenario
from model2hardware.linear_path_sources import routing_kernel_sources
from model2hardware.mla_conditions import verify_mla_conditions
from model2hardware.native_boundary_sources import run as native_sources
from model2hardware.routing_conditions import check_layers as check_layers
from model2hardware.routing_conditions import routing_case
from model2hardware.runtime_profile import MLA_PROFILE, load_runtime_baseline
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    MANIFEST_SHA256,
    load_kimi3_runtime_baseline_evidence,
    load_kimi3_sources,
)
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT


def _fp32(value: float) -> float:
    return float(struct.unpack("f", struct.pack("f", value))[0])


def route_example(
    logits: list[float], bias: list[float], k: int, *, fused: bool, padded: bool = False
) -> dict[str, Any]:
    """Small golden examples. Never infer invalid IDs or break a fallback cutoff tie."""
    if type(k) is not int or not 1 <= k <= min(32, len(logits)) or len(logits) != len(bias):
        raise ValueError("invalid single group geometry")
    if padded:
        return {"status": "padding", "ids": [-1] * k, "weights": [0.0] * k}
    scores: dict[int, float] = {}
    corrected: dict[int, float] = {}
    for i, (x, b) in enumerate(zip(logits, bias, strict=True)):
        x, b = _fp32(x), _fp32(b)
        if not math.isfinite(x) or not math.isfinite(b):
            if not fused:
                return {"status": "nonfinite_unverified", "weights": None, "ids": None}
            continue
        if fused:
            s = _fp32(0.5 * _fp32(math.tanh(0.5 * x)) + 0.5)
        else:
            t = math.exp(-abs(x))
            s = _fp32((1 if x >= 0 else t) / (1 + t))
        scores[i] = s
        corrected[i] = _fp32(s + b)
    if not scores:
        return {"status": "all_invalid", "weights": [_fp32(1 / k)] * k, "ids": [None] * k}
    ranked = sorted(scores, key=lambda i: (-corrected[i], i))
    if not fused and k < len(ranked) and corrected[ranked[k - 1]] == corrected[ranked[k]]:
        threshold = corrected[ranked[k]]
        return {
            "status": "cutoff_tie",
            "ids": None,
            "weights": None,
            "required": [i for i in ranked if corrected[i] > threshold],
            "tied": [i for i in ranked if corrected[i] == threshold],
        }
    selected = ranked[:k]
    total = _fp32(math.fsum(scores[i] for i in selected))
    if not fused:
        # Canonical listing for comparisons, not a runtime ordering promise.
        selected.sort()
        if total == 0:
            return {"status": "zero_over_zero", "ids": selected, "weights": None}
        weights = [_fp32(scores[i] / total) for i in selected]
    else:
        factor = _fp32(1 / _fp32(total + _fp32(1e-20)))
        weights = [_fp32(scores[i] * factor) for i in selected]
    missing = k - len(selected)
    return {
        "status": "partial_invalid" if missing else "ok",
        "ids": [*selected, *([None] * missing)],
        "weights": weights + [0.0] * missing,
    }


def examples() -> dict[str, Any]:
    cases = {
        "bias_changes_selection": ([math.log(3), 0.0, -math.log(3)], [0.0, 0.0, 1.0], 2),
        "cutoff_tie": ([0.0] * 896, [0.0] * 896, 16),
        "finite_zero": ([-1000.0] * 16, [0.0] * 16, 16),
        "tanh_saturation": ([-30.0, -30.0], [0.0, 0.0], 2),
        "all_invalid": ([math.inf] * 16, [0.0] * 16, 16),
        "partial_invalid": ([0.0, 0.0], [math.nan, 0.0], 2),
    }
    return {
        name: {
            branch: route_example(x, b, k, fused=fused)
            for branch, fused in (("cuda", True), ("torch", False))
        }
        for name, (x, b, k) in cases.items()
    }


def audit_routing_semantics(artifact: Artifact, root: Path = Path("sources")) -> dict[str, Any]:
    profile = load_runtime_baseline(MLA_PROFILE)
    scenario = _check_scenario(artifact.scenario, root, runtime_profile=profile)
    verify_case_sources(root, DEFAULT_MANIFEST)
    verify_mla_conditions(root)
    receipt = routing_kernel_sources(root)
    binding = next(
        r for r in native_sources(root)["files"] if r["path"] == "csrc/moe/torch_bindings.cpp"
    )
    src = load_kimi3_sources(root)
    src.snapshot.code_sources[0].files.extend(load_kimi3_runtime_baseline_evidence(root))
    if (
        src.checkpoint is None
        or artifact.snapshot != src.snapshot
        or artifact.analysis is None
        or artifact.analysis.formula_version != "m2-resource-5-mla-projection"
    ):
        raise ValueError("expected the fixed F03 v3 artifact")
    config = routing_case(src.text_config)
    params = config["parameters"]
    rows = check_layers(
        artifact.ir, scenario.id + ".decode", src.checkpoint, config["layer_indices"]
    )
    return {
        "summary": {
            "scope": "f04_b_modular_single_group_static_only",
            "layers": len(rows),
            "router": "GroupedTopKRouter",
            "experts": 896,
            "k": 16,
            "selected_backend": None,
            "product_boundary": "unsupported",
        },
        "scenario": scenario.model_dump(mode="json"),
        "parameters": params,
        "model_commit": MODEL_COMMIT,
        "manifest_sha256": MANIFEST_SHA256,
        "runtime_commit": RUNTIME_COMMIT,
        "sources": receipt,
        "binding": binding,
        "conditions": [
            "non-MegaMoE modular CUDA",
            "valid token",
            "no substitution, EPLB remap or simulation",
        ],
        "per_layer_boundary_B": {
            "logits_fp32": 896 * 4,
            "bias_fp32": 896 * 4,
            "weights_fp32": 16 * 4,
            "indices_int32": 16 * 4,
        },
        "downstream_index_dtype": None,
        "paths": {
            "cuda": {
                "fused_switch_default": True,
                "tier": [896, 16],
                "epsilon": 1e-20,
                "tie": "lower index first",
                "all_invalid": "uniform weights, invalid IDs unspecified",
            },
            "torch": {"epsilon": None, "tie": "unspecified", "zero_sum": "0/0"},
        },
        "examples": examples(),
        "layers": rows,
    }
