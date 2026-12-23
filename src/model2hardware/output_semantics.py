"""F04-C static output evidence and independent numeric examples for Kimi3 Decode."""

import math
from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact
from model2hardware.conv_conditions import verify_case_sources
from model2hardware.kimi3 import _check_scenario
from model2hardware.linear_path_analysis import plan_shapes
from model2hardware.linear_path_sources import output_dependencies, output_sources
from model2hardware.linear_path_sources import run as linear_sources
from model2hardware.mla_conditions import verify_mla_conditions
from model2hardware.output_conditions import BLOCK, EPS, H, V
from model2hardware.output_conditions import check_output as check_output
from model2hardware.runtime_profile import MLA_PROFILE, load_runtime_baseline
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    MANIFEST_SHA256,
    _read_verified,
    load_kimi3_runtime_baseline_evidence,
    load_kimi3_sources,
)
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT
from model2hardware.torch_linear_sources import run as torch_sources


def project(x: list[float], scale: list[float], weights: list[list[float]]) -> list[float]:
    """Real-number reference without device rounding or accumulator assumptions."""
    inverse = 1 / math.sqrt(math.fsum(a * a for a in x) / len(x) + EPS)
    y = [a * inverse * w for a, w in zip(x, scale, strict=True)]
    return [math.sumprod(row, y) for row in weights]


def combine_blocks(maxima: list[float], ids: list[int]) -> int:
    if not maxima or len(maxima) != len(ids):
        raise ValueError("invalid block results")
    for i, v in enumerate(maxima):
        if math.isnan(v):
            return ids[i]
    return ids[maxima.index(max(maxima))]


def greedy(logits: list[float]) -> int | None:
    """Conditional on Triton's left tie break. Local NaN reduction order is unknown."""
    if any(math.isnan(v) for v in logits):
        return None
    ids = []
    maxima = []
    for offset in range(0, len(logits), BLOCK):
        block = logits[offset : offset + BLOCK]
        best = max(block)
        ids.append(offset + block.index(best))
        maxima.append(best)
    return combine_blocks(maxima, ids)


def audit_output_semantics(artifact: Artifact, root: Path = Path("sources")) -> dict[str, Any]:
    profile = load_runtime_baseline(MLA_PROFILE)
    scenario = _check_scenario(artifact.scenario, root, runtime_profile=profile)
    verify_case_sources(root, DEFAULT_MANIFEST)
    verify_mla_conditions(root)
    src = load_kimi3_sources(root)
    src.snapshot.code_sources[0].files.extend(load_kimi3_runtime_baseline_evidence(root))
    if (
        src.checkpoint is None
        or artifact.snapshot != src.snapshot
        or artifact.analysis is None
        or artifact.analysis.formula_version != "m2-resource-5-mla-projection"
    ):
        raise ValueError("expected the fixed F03 v3 artifact")
    cfg = src.text_config
    if (
        cfg["hidden_size"],
        cfg["vocab_size"],
        cfg["rms_norm_eps"],
        cfg.get("logit_scale", 1.0),
        cfg.get("head_dtype"),
    ) != (H, V, EPS, 1.0, None):
        raise ValueError("unexpected K3 output configuration")
    linear = linear_sources(root)
    plan = next(r for r in linear["files"] if r["path"].endswith("skinny_gemm_plans.py"))
    text = _read_verified(
        root / "runtimes/vllm" / RUNTIME_COMMIT / plan["path"], plan["sha256"], plan["bytes"]
    ).decode()
    if (V, H) in plan_shapes(text):
        raise ValueError("review head linear dispatch")
    rows = check_output(
        artifact.ir, scenario.id + ".decode", src.checkpoint, artifact.analysis.metrics
    )
    blocks = V // BLOCK
    example = project([3.0, 4.0], [1.0, 2.0], [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    return {
        "summary": {
            "scope": "f04_c_output_static_only",
            "operators": len(rows),
            "product_logits_processing": "unsupported",
            "selected_backend": None,
            "macs": H * V,
            "flops": 2 * H * V,
            "semantic_argmax_comparisons": V - 1,
        },
        "scenario": scenario.model_dump(mode="json"),
        "model_commit": MODEL_COMMIT,
        "manifest_sha256": MANIFEST_SHA256,
        "runtime_commit": RUNTIME_COMMIT,
        "sources": output_sources(root),
        "linear_sources": linear,
        "torch_sources": torch_sources(root),
        "conditional_triton_reference": output_dependencies(root),
        "conditions": [
            "ordinary V1 GPU runner, TP=PP=1, unsharded, no specialized decode or custom sampler",
            "successful eager BF16 input, matching unquantized weights, "
            "ordinary linear, no autocast, compilation or overrides",
            "temperature=0, top_k disabled, top_p=1, min_p=0, no grammar, "
            "active processors, thinking constraints, penalties, logprobs, replay or drafting",
            "block ties conditional on pinned Triton reference",
        ],
        "order": [
            "select one hidden row",
            "final RMSNorm",
            "biasless head",
            "trim to vocabulary (identity)",
            "no soft cap, scale=1",
            "sampler bypass",
            "load as FP32",
            "block maxima",
            "combine",
        ],
        "norm": {
            "hidden": H,
            "epsilon": EPS,
            "formula": "weight * x / sqrt(mean(x*x) + epsilon)",
            "output": "BF16",
            "provider": None,
        },
        "head": {
            "vocab": V,
            "output": "BF16",
            "accumulation": None,
            "logits_B": V * 2,
            "gather": False,
            "scale": 1.0,
        },
        "conditional_payload_B": {
            "selected_hidden_bf16": H * 2,
            "normalized_bf16": H * 2,
            "head_output_and_bypass_input_shared": V * 2,
            "local_max_write_then_read_fp32": blocks * 4,
            "local_ids_write": blocks * 8,
            "winning_id_read": 8,
            "sampled_write": 8,
        },
        "alternatives": {
            "fp32_head": "eligible CUDA mm out_dtype=float32 before sampling",
            "active_processing": "copy to FP32 before processors, thinking budget, "
            "temperature, min_p, top_k/top_p",
            "fp32_row_B": V * 4,
        },
        "greedy": {
            "block": BLOCK,
            "blocks": blocks,
            "padded_blocks": 1 << (blocks - 1).bit_length(),
            "local_ids_int64_B": blocks * 8,
            "local_max_fp32_B": blocks * 4,
            "alternative_local_max_fp64_B": blocks * 8,
            "sampled_int64_B": 8,
            "tie": "lowest token ID for equal non-NaN maxima",
            "nan": "first reported NaN block wins; local NaN result unspecified",
            "physical_traffic_B": None,
        },
        "example": {"logits": example, "token": greedy(example)},
        "stages": rows,
    }
