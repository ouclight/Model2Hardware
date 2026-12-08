"""C9 ordinary-forward AttnRes parameter contracts, not GPU execution validation."""

from pathlib import Path
from typing import Any

from model2hardware.activation_analysis import KDA, LAYERS, audit_activations
from model2hardware.attnres_sources import RECEIPT, run
from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import Artifact
from model2hardware.runtime_profile import DEFAULT_PROFILE
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_COMMIT,
    _manifest_records,
    _read_verified,
    load_kimi3_sources,
)

PROOFS = (
    (
        "norm_allocation",
        LAYERS + "layernorm.py",
        48,
        70,
        "RMSNorm defaults to torch default dtype; Parameter does not change storage dtype",
    ),
    (
        "linear_allocation",
        LAYERS + "linear.py",
        178,
        208,
        "Unquantized score projection allocates [1,H] in params_dtype",
    ),
    (
        "linear_default",
        LAYERS + "linear.py",
        283,
        301,
        "quant_config=None selects UnquantizedLinearMethod; params_dtype defaults to torch dtype",
    ),
    (
        "linear_load",
        LAYERS + "linear.py",
        407,
        416,
        "ReplicatedLinear checks loaded shape and copies into allocated parameter",
    ),
    (
        "norm_load",
        "vllm/model_executor/model_loader/weight_utils.py",
        1588,
        1606,
        "Default loader checks shape and delegates to copy_weight_",
    ),
    (
        "copy",
        "vllm/model_executor/utils.py",
        79,
        103,
        "copy_weight_ ends in dst.copy_(src); does not replace destination dtype",
    ),
    (
        "construct",
        KDA + "model.py",
        816,
        847,
        "Four RMSNorm and two unquantized ReplicatedLinear parameters per layer",
    ),
    (
        "calls",
        KDA + "model.py",
        873,
        921,
        "Pre-attention takes previous MLP delta; post takes attention except reset layers",
    ),
    (
        "final_weights",
        KDA + "model.py",
        1087,
        1100,
        "Final AttnRes owns score norm and unquantized score projection",
    ),
    (
        "loop",
        KDA + "model.py",
        1241,
        1262,
        "First pre delta=None; BF16 blocks allocation and sequential layer loop",
    ),
    (
        "final",
        KDA + "model.py",
        1292,
        1305,
        "Final delta is last MLP; output_norm_weight=None, num_blocks=ceil(N/B)",
    ),
    (
        "parameter_load",
        KDA + "model.py",
        1493,
        1500,
        "Model resolves parameter loader or default_weight_loader",
    ),
    (
        "native_dispatch",
        KDA + "ops/attn_res.py",
        185,
        214,
        "Shape/stride/block/SM100/op-existence guards do not validate every argument dtype",
    ),
    (
        "native_pointers",
        "csrc/kimi_k3/attn_res_kernel.cu",
        930,
        994,
        "Prefix/delta/blocks/output and all weight pointers interpreted as BF16, not cast",
    ),
    (
        "mla_allocation",
        KDA + "mla.py",
        526,
        559,
        "Q-LoRA attention output allocated in hidden_states.dtype",
    ),
    (
        "mla_gate",
        KDA + "mla.py",
        124,
        127,
        "Gate is attn_out * sigmoid(gate); BF16 operands preserve storage under ordinary contract",
    ),
    (
        "mla_output",
        KDA + "mla.py",
        623,
        639,
        "Gate then o_proj; TP=1 excludes GEMM-RS/AR; unquantized BF16 linear conditions apply",
    ),
    (
        "mlp_boundary",
        KDA + "model.py",
        291,
        307,
        "Dense MLP returns down_proj of activation output; quantized implementation "
        "not closed here",
    ),
    (
        "moe_boundary",
        KDA + "model.py",
        652,
        688,
        "MegaMoE and ordinary expert runner produce deltas via different paths; "
        "output dtype not inferred",
    ),
)


def call_schedule(layers: int, block_size: int) -> list[dict[str, Any]]:
    """Stock PP=1 forward, no auxiliary capture or specialized Decode."""
    if any(type(v) is not int or v <= 0 for v in (layers, block_size)):
        raise ValueError("invalid AttnRes schedule")
    calls = []
    for i in range(layers):
        reset = i % block_size == 0
        previous = (i + block_size - 1) // block_size
        calls.extend(
            [
                {
                    "layer_index": i,
                    "site": "pre_attention",
                    "num_blocks": previous,
                    "block_write_idx": i // block_size if reset else -1,
                    "delta_from": None if i == 0 else f"layer.{i - 1:03d}.mlp",
                },
                {
                    "layer_index": i,
                    "site": "pre_ffn",
                    "num_blocks": previous + int(reset),
                    "block_write_idx": -1,
                    "delta_from": None if reset else f"layer.{i:03d}.attention",
                },
            ]
        )
    calls.append(
        {
            "layer_index": None,
            "site": "final_attnres",
            "num_blocks": (layers + block_size - 1) // block_size,
            "block_write_idx": -1,
            "delta_from": f"layer.{layers - 1:03d}.mlp",
        }
    )
    return calls


def weight_contract(checkpoint: Checkpoint, name: str, shape: tuple[int, ...]) -> dict[str, Any]:
    entry = checkpoint.entries.get(name)
    result: dict[str, Any] = {
        "checkpoint_name": name,
        "checkpoint_shape": list(shape),
        "argument_shape": [shape[-1]],
        "checkpoint_dtype": None,
        "runtime_dtype_under_conditions": None,
        "header": None,
        "status": "missing_header",
        "conversion": "load-time copy, not per-token conversion",
    }
    if entry is None:
        return result
    if entry.shape != shape or entry.dtype not in {"BF16", "F16", "F32"}:
        raise ValueError("AttnRes weight shape/format mismatch: " + name)
    source = checkpoint.files.get(entry.header)
    if source is None:
        raise ValueError("AttnRes weight header has no verified source")
    result.update(
        checkpoint_dtype=entry.dtype,
        runtime_dtype_under_conditions="BF16",
        header=source.model_dump(mode="json"),
        status="conditional_verified",
    )
    return result


def parameter_calls(
    phase: str,
    config: dict[str, Any],
    checkpoint: Checkpoint,
    layers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    count, block, h = (
        config[k] for k in ("num_hidden_layers", "attn_res_block_size", "hidden_size")
    )
    schedule = call_schedule(count, block)
    if (
        type(h) is not int
        or h <= 0
        or len(layers) != count
        or [r["layer_index"] for r in layers] != list(range(count))
    ):
        raise ValueError("AttnRes layer evidence mismatch")
    model = "language_model.model."
    for call in schedule:
        i, site = call["layer_index"], call["site"]
        final = i is None
        if final:
            call["node_id"] = phase + ".final_attnres"
            prefix = model
            names = ["output_attn_res_norm.weight", "output_attn_res_proj.weight"]
            prefix_dtype = layers[-1]["prefix_after_dtype"]
        else:
            call["node_id"] = phase + f".layer.{i:03d}." + site
            prefix = model + f"layers.{i}."
            stem = "self_attention" if site == "pre_attention" else "mlp"
            names = [
                stem + "_res_norm.weight",
                stem + "_res_proj.weight",
                "input_layernorm.weight"
                if site == "pre_attention"
                else "post_attention_layernorm.weight",
            ]
            prefix_dtype = layers[i][
                "prefix_before_dtype" if site == "pre_attention" else "prefix_after_dtype"
            ]
        weights = {
            role: weight_contract(checkpoint, prefix + name, (1, h) if j == 1 else (h,))
            for j, (role, name) in enumerate(
                zip(["norm_weight", "qk_weight", "output_norm_weight"], names, strict=False)
            )
        }
        call["weights"] = weights
        call["output_norm_present"] = not final
        delta = None
        if call["delta_from"] is not None and not final and site == "pre_ffn":
            row = layers[i]
            # MLA extension is conditional on the SAME no-override BF16 linear family,
            # now covering its gate/o_proj too, not an inference from native consumption.
            delta = (
                row["attention_input_dtype"]
                if row["attention_kind"] == "MLA"
                else row["attention_output_dtype"]
            )
        call["arguments"] = {
            "prefix": {"shape": [1, h], "dtype": prefix_dtype},
            "delta": {
                "present": call["delta_from"] is not None,
                "shape": [1, h] if call["delta_from"] is not None else None,
                "dtype": delta,
            },
            "blocks": {
                "shape": [1, (count + block - 1) // block, h],
                "dtype": layers[0]["block_storage_dtype"],
            },
            "output": {"shape": [1, h], "dtype": prefix_dtype},
        }
        missing = [
            name
            for name, value in call["arguments"].items()
            if not (name == "delta" and not value["present"]) and value["dtype"] != "BF16"
        ]
        missing.extend(
            role for role, w in weights.items() if w["runtime_dtype_under_conditions"] != "BF16"
        )
        call["unresolved_dtype_arguments"] = missing
        call["dtype_contract_status"] = "unresolved" if missing else "conditional_verified"
        call["native_static_shape_eligible"] = (
            h == 7168
            and 0 <= call["num_blocks"] <= min(8, (count + block - 1) // block)
            and -1 <= call["block_write_idx"] < (count + block - 1) // block
        )
        call["native_selected"] = False
        call["layout_device_validity"] = (
            "not_measured; same CUDA device, unit last stride, "
            "dense prefix/delta/output rows, valid block strides/alignment required"
        )
    return schedule


def audit_attnres(
    artifact: Artifact,
    *,
    sources_root: Path = Path("sources"),
    manifest_path: Path = DEFAULT_MANIFEST,
    profile_path: Path = DEFAULT_PROFILE,
    receipt_path: Path = RECEIPT,
) -> dict[str, Any]:
    base = audit_activations(
        artifact, sources_root=sources_root, manifest_path=manifest_path, profile_path=profile_path
    )
    receipt = run(sources_root, receipt_path)
    sources = load_kimi3_sources(sources_root, manifest_path)
    if sources.checkpoint is None:
        raise ValueError("AttnRes requires header evidence")
    config = sources.text_config
    if config.get("dsa_config") or not config.get("q_lora_rank"):
        raise ValueError("C9 MLA proof covers the fixed non-DSA Q-LoRA path only")
    _, original = _manifest_records(manifest_path)
    records = {
        r["path"]: r
        for bundle in [base["c7_sources"], base["c8_sources"], receipt]
        for r in bundle["files"]
    }
    evidence = dict(base["evidence"])
    for key, name, first, last, conclusion in PROOFS:
        record = records.get(name) or original["runtime/" + name]
        raw = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / name,
            record["sha256"],
            record["bytes"],
        )
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("invalid C9 evidence range")
        evidence["c9_" + key] = {
            "path": name,
            "url": record["url"],
            "sha256": record["sha256"],
            "lines": [first, last],
            "conclusion": conclusion,
        }
    calls = parameter_calls(
        artifact.scenario.id + ".decode", config, sources.checkpoint, base["layers"]
    )
    nodes = {n.id for n in artifact.ir.nodes}
    if any(c["node_id"] not in nodes for c in calls):
        raise ValueError("AttnRes call node missing from Artifact")
    return {
        "purpose": "developer_attnres_parameter_audit",
        "report_version": "m2c9-attnres-1",
        "case_status": "conditional_proof_not_new_profile_selection",
        "profile": base["profile"],
        "profile_sha256": base["profile_sha256"],
        "input_snapshot": base["input_snapshot"],
        "c9_sources": receipt,
        "evidence": evidence,
        "conditions": [
            *base["conditions"],
            "Stock PP=1 model.forward only; no specialized Decode or auxiliary capture",
            "No online/autocast/adapter overrides of MLA gate/o_proj or AttnRes parameters",
            "Original parameter allocation/load/postprocess, not preprocessed replacement",
        ],
        "calls": calls,
        "summary": {
            "calls": len(calls),
            "weight_arguments": sum(len(c["weights"]) for c in calls),
            "conditional_dtype_calls": sum(
                c["dtype_contract_status"] == "conditional_verified" for c in calls
            ),
            "unknown_delta_calls": sum("delta" in c["unresolved_dtype_arguments"] for c in calls),
            "absent_delta_calls": sum(c["delta_from"] is None for c in calls),
            "all_weight_arguments_verified": all(
                w["status"] == "conditional_verified" for c in calls for w in c["weights"].values()
            ),
        },
        "native_dispatch": "SM100 family and compiled op must exist; shape/stride guards alone "
        "do not prove dtype, device or kernel execution correctness",
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
        "remaining": [
            "Dense MLP and MoE output producer storage contracts remain unverified; "
            "do not infer BF16 from native pointer casts",
            "Native kernel not selected; actual argument layout/device not measured",
            "No capacity/traffic estimates, no mutation of C5-C8; convolution integration "
            "requires reviewed conditions and unique-region replacement specification",
        ],
    }
