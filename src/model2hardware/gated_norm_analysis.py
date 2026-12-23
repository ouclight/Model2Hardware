"""F04-A. Independent KDA output Norm evidence for the explicit F03 v3 graph."""

import math
from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact
from model2hardware.conv_conditions import verify_case_sources
from model2hardware.gated_norm_conditions import EPS, norm_weight
from model2hardware.gated_norm_conditions import check_epsilon as check_epsilon
from model2hardware.gated_norm_conditions import check_graph as check_graph
from model2hardware.kimi3 import _check_scenario, _layer_kinds
from model2hardware.linear_path_sources import gated_norm_sources
from model2hardware.mla_conditions import verify_mla_conditions
from model2hardware.runtime_profile import MLA_PROFILE, load_runtime_baseline
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    MANIFEST_SHA256,
    RUNTIME_KDA,
    _read_verified,
    load_kimi3_runtime_baseline_evidence,
    load_kimi3_sources,
)
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT


def reference(x: list[float], gate: list[float], weight: list[float]) -> list[float]:
    """Single head, finite mathematical examples only. No simulated device rounding."""
    if not x or len(x) != len(gate) or len(x) != len(weight):
        raise ValueError("gated Norm requires equal nonempty vectors")
    if not all(math.isfinite(v) for row in (x, gate, weight) for v in row):
        raise ValueError("finite examples only")
    denom = math.sqrt(math.fsum(v * v for v in x) / len(x) + EPS)
    result = []
    for v, g, w in zip(x, gate, weight, strict=True):
        t = math.exp(-abs(g))
        sigmoid = (1 if g >= 0 else t) / (1 + t)
        result.append(v / denom * w * sigmoid)
    return result


def audit_gated_norm(artifact: Artifact, root: Path = Path("sources")) -> dict[str, Any]:
    profile = load_runtime_baseline(MLA_PROFILE)
    scenario = _check_scenario(artifact.scenario, root, runtime_profile=profile)
    verify_case_sources(root, DEFAULT_MANIFEST)
    verify_mla_conditions(root)
    receipt = gated_norm_sources(root)
    fla = receipt["files"][-1]
    check_epsilon(
        _read_verified(
            root / "runtimes" / "vllm" / RUNTIME_COMMIT / fla["path"], fla["sha256"], fla["bytes"]
        )
    )
    src = load_kimi3_sources(root)
    runtime = src.snapshot.code_sources[0]
    runtime.files.extend(load_kimi3_runtime_baseline_evidence(root))
    if (
        src.checkpoint is None
        or src.snapshot != artifact.snapshot
        or artifact.analysis is None
        or artifact.analysis.formula_version != "m2-resource-5-mla-projection"
    ):
        raise ValueError("expected the fixed F03 v3 artifact")
    config = src.text_config
    linear = config["linear_attn_config"]
    indices = [i for i, (kind, _) in enumerate(_layer_kinds(config)) if kind == "KDA"]
    if (len(indices), linear["num_heads"], linear["head_dim"]) != (69, 96, 128):
        raise ValueError("unexpected KDA dimensions")
    roots = [f"{scenario.id}.decode.layer.{i:03d}.attention" for i in indices]
    check_graph(artifact.ir, roots)
    layers = []
    for i, key in zip(indices, roots, strict=True):
        entry = norm_weight(src.checkpoint, i)
        layers.append(
            dict(
                layer=i,
                epsilon_node=key + ".output_norm.epsilon",
                eps=EPS,
                checkpoint_weight=entry.name,
                checkpoint_dtype=entry.dtype,
                header=entry.header,
                header_sha256=src.checkpoint.files[entry.header].sha256,
                runtime_weight_dtype=None,
            )
        )
    return {
        "summary": {
            "scope": "f04_a_kda_output_norm_static_only",
            "layers": len(layers),
            "eps": EPS,
            "product_epsilon_status": "unsupported",
            "selected_provider": None,
        },
        "scenario": scenario.model_dump(mode="json"),
        "model_commit": MODEL_COMMIT,
        "manifest_sha256": MANIFEST_SHA256,
        "runtime_sources": receipt,
        "caller": next(f for f in runtime.files if f.path == RUNTIME_KDA).model_dump(mode="json"),
        "semantics": {
            "axis": -1,
            "activation": "sigmoid",
            "compute": "FP32",
            "output_dtype": "x.dtype",
            "weight_shared_across_heads": True,
            "bias": False,
            "prenorm": False,
            "residual": False,
        },
        "per_layer_elements": {"x": 12288, "gate": 12288, "weight": 128, "output": 12288},
        "conditional_paths": {
            "native_eager": {"copy_back_elements": 12288, "compiled_traffic_B": None},
            "triton_contiguous_x": {
                "output_alias": "x",
                "extra_copy_back_elements": 0,
                "rstd_write_elements_fp32": 96,
            },
        },
        "examples": [
            {"x": x, "gate": g, "weight": w, "output": reference(x, g, w)}
            for x, g, w in [
                ([0.0], [0.0], [1.0]),
                ([0.001], [0.0], [2.0]),
                ([3.0, -4.0], [1000.0, -1000.0], [2.0, 1.0]),
            ]
        ],
        "layers": layers,
    }
