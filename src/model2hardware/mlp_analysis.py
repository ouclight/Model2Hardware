"""C10 final FFN boundary evidence; no product mutation or backend selection."""

import re
from pathlib import Path
from typing import Any

from model2hardware.activation_analysis import KDA, LAYERS
from model2hardware.attnres_analysis import audit_attnres
from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import Artifact
from model2hardware.kda_producer_sources import verify
from model2hardware.kimi3 import _layer_kinds
from model2hardware.mlp_sources import RECEIPT, run
from model2hardware.runtime_profile import DEFAULT_PROFILE
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_COMMIT,
    _manifest_records,
    _read_verified,
    load_kimi3_sources,
)

CT = LAYERS + "quantization/compressed_tensors/"
MOE = LAYERS + "fused_moe/"
PROOFS = (
    (
        "mlp",
        KDA + "model.py",
        242,
        307,
        "Dense/shared gate-up -> SiTU -> down; TP=1 excludes GEMM-RS/AR and SP",
    ),
    (
        "situ",
        LAYERS + "activation.py",
        184,
        201,
        "Native SiTU casts FP32 math back to input dtype; CUDA allocates output in input dtype",
    ),
    ("shared", KDA + "model.py", 451, 473, "Shared experts use KimiMLP on original hidden input"),
    (
        "latent",
        KDA + "model.py",
        480,
        507,
        "Latent down/up are ReplicatedLinear with quant_config, not forced unquantized",
    ),
    (
        "transform",
        KDA + "model.py",
        310,
        343,
        "Residual addmm_ only when residual is supplied; ordinary runner supplies none",
    ),
    (
        "construct",
        KDA + "model.py",
        794,
        814,
        "MoE uses block_sparse_moe prefix; dense uses mlp prefix",
    ),
    (
        "factory_call",
        KDA + "model.py",
        552,
        589,
        "Model passes shared module, latent transform and LatentMoERunner to factory",
    ),
    ("model_return", KDA + "model.py", 652, 688, "MoE ordinary return reshapes runner output"),
    ("mega_excluded", KDA + "model.py", 404, 412, "MegaMoE requires EP, excluded by baseline"),
    (
        "latent_tp",
        KDA + "latent_moe_runner.py",
        173,
        190,
        "Fused latent tail requires TP>1, excluded by baseline",
    ),
    (
        "latent_forward",
        KDA + "latent_moe_runner.py",
        299,
        313,
        "TP=1 delegates to base MoERunner.forward",
    ),
    (
        "runner_factory",
        MOE + "layer.py",
        452,
        475,
        "Factory constructs requested runner with routed transform and shared module",
    ),
    (
        "shared_output",
        MOE + "runner/shared_experts.py",
        139,
        193,
        "Sync/async shared output is the module result, not a dtype conversion",
    ),
    (
        "runner_transform",
        MOE + "runner/moe_runner.py",
        396,
        409,
        "Ordinary runner invokes routed_output_transform(fused_output), with no residual",
    ),
    (
        "runner_return",
        MOE + "runner/moe_runner.py",
        773,
        812,
        "Final ordinary combination is out-of-place shared_output + fused_output",
    ),
    ("factory_zero", MOE + "layer.py", 134, 143, "Zero expert defaults to None"),
    (
        "router_zero",
        MOE + "router/router_factory.py",
        134,
        160,
        "ZeroExpertRouter requires explicit zero_expert_type; not selected by Kimi call",
    ),
    (
        "scheme_ignore",
        CT + "compressed_tensors.py",
        998,
        1031,
        "Ignore checked before Linear target scheme selection",
    ),
    (
        "scheme_method",
        CT + "compressed_tensors.py",
        159,
        184,
        "Non-null scheme selects CompressedTensorsLinearMethod; otherwise unquantized",
    ),
    (
        "scheme_mxfp4",
        CT + "compressed_tensors.py",
        806,
        812,
        "MXFP4 weights with no input activation scheme select W4A4Mxfp4",
    ),
    (
        "scheme_params",
        CT + "schemes/compressed_tensors_w4a4_mxfp4.py",
        40,
        100,
        "MXFP4 creates packed U8 weight/scale and dispatches init_mxfp4_linear_kernel; "
        "not proof of BF16 output or successful load of plain BF16 weight",
    ),
    (
        "ignore_match",
        CT + "utils.py",
        59,
        81,
        "All fused shards must agree on ignore; mixed policies are rejected",
    ),
    (
        "target_match",
        CT + "utils.py",
        100,
        131,
        "Linear target matches ReplicatedLinear class name by substring",
    ),
    (
        "regex",
        LAYERS + "quantization/utils/config_utils.py",
        501,
        521,
        "re: patterns use re.match, not a substring interpretation of mlp",
    ),
    (
        "config",
        "vllm/transformers_utils/configs/kimi_k3.py",
        128,
        134,
        "Root K3 config propagates text_config.quantization_config when present",
    ),
)


def ignored(name: str, patterns: list[str]) -> bool:
    """Reviewed exact/regex subset for this fixed configuration, not vLLM emulation."""
    return any(bool(re.match(p[3:], name)) if p.startswith("re:") else p == name for p in patterns)


def header(checkpoint: Checkpoint, name: str, shape: tuple[int, ...]) -> dict[str, Any]:
    entry = checkpoint.entries.get(name)
    row: dict[str, Any] = {"name": name, "shape": list(shape), "dtype": None, "source": None}
    if entry is None:
        return row
    if entry.shape != shape or entry.dtype not in {"BF16", "F16", "F32"}:
        raise ValueError("C10 floating weight shape/format mismatch: " + name)
    if entry.header not in checkpoint.files:
        raise ValueError("C10 weight has no verified header")
    row.update(dtype=entry.dtype, source=checkpoint.files[entry.header].model_dump(mode="json"))
    return row


def layer_boundaries(
    config: dict[str, Any],
    checkpoint: Checkpoint,
    calls: list[dict[str, Any]],
    phase: str,
) -> list[dict[str, Any]]:
    kinds = _layer_kinds(config)
    quant = config["quantization_config"]
    groups = quant.get("config_groups", {})
    if (
        quant.get("quant_method") != "compressed-tensors"
        or quant.get("transform_config")
        or len(groups) != 1
    ):
        raise ValueError("C10 requires fixed checkpoint quantization policy")
    group = next(iter(groups.values()))
    weights = group.get("weights", {})
    if (
        group.get("targets") != ["Linear"]
        or group.get("format") != "mxfp4-pack-quantized"
        or group.get("input_activations") is not None
        or group.get("output_activations") is not None
        or any(
            weights.get(k) != v
            for k, v in {
                "num_bits": 4,
                "type": "float",
                "group_size": 32,
                "strategy": "group",
                "symmetric": True,
            }.items()
        )
    ):
        raise ValueError("C10 unsupported MXFP4 policy")
    patterns = quant.get("ignore")
    if not isinstance(patterns, list) or any(not isinstance(p, str) for p in patterns):
        raise ValueError("C10 invalid ignore policy")
    if (
        type(config.get("num_shared_experts")) is not int
        or config["num_shared_experts"] <= 0
        or config.get("routed_scaling_factor") != 1.0
    ):
        raise ValueError("C10 requires shared experts and unit routed scale")
    by_id = {c["node_id"]: c for c in calls}
    if len(by_id) != len(calls) or len(calls) != 2 * len(kinds) + 1:
        raise ValueError("C10 invalid AttnRes call inventory")
    rows = []
    h = config["hidden_size"]
    for i, (_, kind) in enumerate(kinds):
        node = f"{phase}.layer.{i:03d}"
        consumer_id = (
            f"{phase}.layer.{i + 1:03d}.pre_attention"
            if i + 1 < len(kinds)
            else phase + ".final_attnres"
        )
        consumer = by_id.get(consumer_id)
        producer = by_id.get(node + ".pre_ffn")
        if producer is None or consumer is None or consumer["delta_from"] != f"layer.{i:03d}.mlp":
            raise ValueError("C10 producer/consumer binding mismatch")
        input_dtype = producer["arguments"]["output"]["dtype"]
        prefix = f"language_model.model.layers.{i}."
        moe = kind == "MoE"
        mlp = prefix + ("block_sparse_moe.shared_experts." if moe else "mlp.")
        inner = (
            config["moe_intermediate_size"] * config["num_shared_experts"]
            if moe
            else config["intermediate_size"]
        )
        entries = [
            header(checkpoint, mlp + n + "_proj.weight", shape)
            for n, shape in [("gate", (inner, h)), ("up", (inner, h)), ("down", (h, inner))]
        ]
        ignore_names = [mlp + n + "_proj" for n in ("gate", "up", "gate_up", "down")]
        unquantized = all(ignored(n, patterns) for n in ignore_names)
        branch_dtype = (
            "BF16"
            if input_dtype == "BF16"
            and unquantized
            and all(e["dtype"] is not None for e in entries)
            else None
        )
        routed = []
        if moe:
            latent = config["routed_expert_hidden_size"]
            for n, shape in [("down", (latent, h)), ("up", (h, latent))]:
                name = prefix + "block_sparse_moe.routed_expert_" + n + "_proj"
                e = header(checkpoint, name + ".weight", shape)
                is_ignored = ignored(name, patterns)
                packed = name + ".weight_packed" in checkpoint.entries
                scale = name + ".weight_scale" in checkpoint.entries
                routed.append(
                    {
                        "runtime_prefix": name,
                        "checkpoint": e,
                        "ignored_by_recorded_config": is_ignored,
                        "scheme_under_unmodified_config": "unquantized" if is_ignored else "MXFP4",
                        "packed_present": packed,
                        "scale_present": scale,
                        "configuration_header_gap": (
                            not is_ignored and e["dtype"] is not None and not packed and not scale
                        ),
                        "runtime_output_dtype": None,
                    }
                )
        output = branch_dtype if not moe else None
        remaining = list(consumer["unresolved_dtype_arguments"])
        if output == "BF16" and "delta" in remaining:
            remaining.remove("delta")
        rows.append(
            {
                "layer_index": i,
                "kind": kind,
                "node_id": node + ".ffn",
                "input_dtype_under_conditions": input_dtype,
                "dense_or_shared_weights": entries,
                "unquantized_ignore_names": ignore_names,
                "all_dense_or_shared_projections_ignored": unquantized,
                "dense_output_dtype": branch_dtype if not moe else None,
                "shared_output_dtype": branch_dtype if moe else None,
                "routed_projections": routed,
                "output_dtype_under_conditions": output,
                "status": "conditional_verified" if output else "unresolved",
                "reason": (
                    "routed transform and expert output not closed; out-of-place add "
                    "cannot inherit shared BF16 without routed dtype evidence"
                )
                if moe
                else "covered unquantized linears and SiTU; subject to headers/input",
                "consumer": {
                    "node_id": consumer_id,
                    "delta_before": consumer["arguments"]["delta"]["dtype"],
                    "delta_under_c10_conditions": output,
                    "unresolved_dtype_arguments": remaining,
                },
            }
        )
    return rows


def audit_mlp(
    artifact: Artifact,
    *,
    sources_root: Path = Path("sources"),
    manifest_path: Path = DEFAULT_MANIFEST,
    profile_path: Path = DEFAULT_PROFILE,
    receipt_path: Path = RECEIPT,
) -> dict[str, Any]:
    base = audit_attnres(
        artifact, sources_root=sources_root, manifest_path=manifest_path, profile_path=profile_path
    )
    receipt = run(sources_root, receipt_path)
    c7 = verify(sources_root)
    sources = load_kimi3_sources(sources_root, manifest_path)
    if sources.checkpoint is None:
        raise ValueError("C10 requires checkpoint headers")
    _, original = _manifest_records(manifest_path)
    records = {r["path"]: r for r in [*c7["files"], *receipt["files"]]}
    evidence = dict(base["evidence"])
    for key, name, first, last, conclusion in PROOFS:
        record = records.get(name) or original["runtime/" + name]
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / name,
            record["sha256"],
            record["bytes"],
        )
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("invalid C10 evidence range: " + key)
        evidence["c10_" + key] = {
            "path": name,
            "url": record["url"],
            "sha256": record["sha256"],
            "lines": [first, last],
            "conclusion": conclusion,
        }
    rows = layer_boundaries(
        sources.text_config, sources.checkpoint, base["calls"], artifact.scenario.id + ".decode"
    )
    nodes = {n.id for n in artifact.ir.nodes}
    if any(r["node_id"] not in nodes for r in rows):
        raise ValueError("C10 FFN node missing")
    newly_closed = sum(
        r["output_dtype_under_conditions"] == "BF16"
        and r["consumer"]["delta_before"] is None
        and not r["consumer"]["unresolved_dtype_arguments"]
        for r in rows
    )
    return {
        "purpose": "developer_mlp_boundary_audit",
        "report_version": "m2c10-mlp-1",
        "case_status": "partial_conditional_proof_not_new_profile_selection",
        "profile": base["profile"],
        "profile_sha256": base["profile_sha256"],
        "input_snapshot": base["input_snapshot"],
        "c10_sources": receipt,
        "evidence": evidence,
        "conditions": [
            *base["conditions"],
            "No online/adapter/autocast/transform override of dense/shared FFN",
            "Covered CUDA unquantized linear implementations, ordinary SiTU contract",
            "Recorded config unchanged; no inferred extra ignore for routed projections",
        ],
        "layers": rows,
        "summary": {
            "layers": len(rows),
            "conditional_dense_outputs": sum(r["dense_output_dtype"] == "BF16" for r in rows),
            "conditional_shared_outputs": sum(r["shared_output_dtype"] == "BF16" for r in rows),
            "unresolved_mlp_outputs": sum(r["output_dtype_under_conditions"] is None for r in rows),
            "dense_shared_weight_headers": sum(len(r["dense_or_shared_weights"]) for r in rows),
            "routed_configuration_header_gaps": sum(
                p["configuration_header_gap"] for r in rows for p in r["routed_projections"]
            ),
            "attnres_conditional_dtype_calls": base["summary"]["conditional_dtype_calls"]
            + newly_closed,
            "attnres_unknown_delta_calls": sum(
                r["output_dtype_under_conditions"] is None for r in rows
            ),
        },
        "backend_selected": None,
        "runtime_execution_verified": False,
        "product_metrics_modified": False,
        "remaining": [
            "Recorded MXFP4 Linear dispatch versus plain floating routed projection headers "
            "requires config/load normalization investigation; not proof of a runtime crash",
            "Routed expert output and latent projection backend boundaries remain unverified",
            "No auto-add ignore patterns, upstream edits or product dtype/resource backfill",
            "Full AttnRes execution validity and convolution product integration remain open",
        ],
    }
