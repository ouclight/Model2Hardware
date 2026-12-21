"""F01 conditional producer evidence for a single unsharded K3 Decode step."""

from pathlib import Path
from typing import Any

from model2hardware import (
    expert_sources,
    prepare_finalize_sources,
    reduction_sources,
    remaining_expert_sources,
    router_sources,
)
from model2hardware.contracts import Artifact
from model2hardware.dispatch_analysis import norm_priority
from model2hardware.expert_analysis import audit_experts
from model2hardware.linear_path_analysis import audit_linear_path
from model2hardware.linear_path_sources import lowering_sources
from model2hardware.mlp_analysis import audit_mlp
from model2hardware.native_boundary_analysis import sum_contract
from model2hardware.norm_path_analysis import audit_norm_path, norm_envelope
from model2hardware.precision_chain import chain_case
from model2hardware.prepare_finalize_analysis import local_branch, pairing
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified, load_kimi3_sources

MOE = "vllm/model_executor/layers/fused_moe/"
PROOFS = {
    "pass_order": ("vllm/compilation/passes/pass_manager.py", [[114, 142]]),
    "lowering": ("vllm/compilation/passes/ir/lowering_pass.py", [[32, 67], [99, 128]]),
    "factory": (MOE + "oracle/mxfp4.py", [[294, 299], [2175, 2195], [2242, 2263]]),
    "w4a16": (MOE + "config.py", [[282, 285], [452, 454], [723, 742]]),
    "prepare": (MOE + "prepare_finalize/no_dp_ep.py", [[14, 104]]),
    "identity": (MOE + "utils.py", [[596, 670]]),
    "situ": (MOE + "activation.py", [[128, 160], [361, 379]]),
    "modular": (
        MOE + "modular_kernel.py",
        [
            [640, 778],
            [924, 931],
            [1183, 1209],
            [1268, 1280],
            [1410, 1474],
            [1509, 1550],
            [1596, 1658],
        ],
    ),
    "marlin": (
        MOE + "experts/marlin_moe.py",
        [[97, 193], [290, 299], [515, 582], [631, 666], [688, 743], [848, 859]],
    ),
}


def evidence(root: Path) -> dict[str, Any]:
    receipts = [
        lowering_sources(root),
        *(
            m.run(root)
            for m in (
                expert_sources,
                prepare_finalize_sources,
                reduction_sources,
                remaining_expert_sources,
                router_sources,
            )
        ),
    ]
    records = {f["path"]: f for receipt in receipts for f in receipt["files"]}
    result = {}
    for key, (path, ranges) in PROOFS.items():
        record = records[path]
        raw = _read_verified(
            root / "runtimes/vllm" / RUNTIME_COMMIT / path, record["sha256"], record["bytes"]
        )
        if not all(1 <= a <= b <= len(raw.splitlines()) for a, b in ranges):
            raise ValueError("Invalid F01 source range")
        result[key] = {**record, "lines": ranges}
    return result


def lowering_case(state: str, *, oink: bool) -> dict[str, Any]:
    """Only describe the replacement IR, never the final generated kernel."""
    if state not in {"matched", "prior_fusion", "unmatched"}:
        raise ValueError("Unknown IR state")
    priority = norm_priority(inductor=True, compile_enabled=True, oink=oink)
    return {
        "state": state,
        "cuda_default_priority": priority,
        "replacement_provider": "native" if state == "matched" and not oink else None,
        "replacement_storage_if_bf16": "BF16" if state == "matched" and not oink else None,
        "compiled_execution_dtype": None,
        "selected": False,
    }


# Fixed case. A missing premise cannot silently authorize a type proof.
PREMISES = (
    "cuda_sm100_family",
    "ordinary_eager_cuda_auto",
    "no_overrides_or_autocast",
    "no_batch_invariance",
    "local_standard_no_fi_nvl",
    "no_lora_or_hooks",
    "marlin_mxfp4_w4a16_situ",
    "valid_repacked_weights_scales_and_layout",
    "fp32_topk_weights_no_input_weighting",
    "no_deferred_finalize",
    "successful_calls_matching_gemm_destinations",
    "no_oink_or_custom_priority",
)


def producer_row(
    mlp: dict[str, Any], expert: dict[str, Any], premises: dict[str, bool | None]
) -> dict[str, Any]:
    if set(premises) != set(PREMISES) or any(
        v is not None and type(v) is not bool for v in premises.values()
    ):
        raise ValueError("Invalid F01 premises")
    i = mlp["layer_index"]
    if expert["node_id"] != mlp["node_id"] or i != expert["layer_index"] or mlp["kind"] != "MoE":
        raise ValueError("Mismatched layer binding")
    prefix = f"language_model.model.layers.{i}.block_sparse_moe.routed_expert_"
    weights = expert["latent_projection_loading"]
    norm = expert["latent_norm_checkpoint"]
    if [p["runtime_prefix"] for p in weights] != [prefix + "down_proj", prefix + "up_proj"] or norm[
        "name"
    ] != prefix + "norm.weight":
        raise ValueError("Mismatched latent parameters")
    blockers = [k for k, v in premises.items() if v is not True]
    for key, ok in {
        "input": mlp["input_dtype_under_conditions"] == "BF16",
        "shared": mlp["shared_output_dtype"] == "BF16",
        "latent_weights": all(p["parameter_dtype_under_conditions"] == "BF16" for p in weights),
        "norm_weight": norm["dtype"] == "BF16" and norm["source"] is not None,
    }.items():
        if not ok:
            blockers.append(key)
    # Require the complete compatible path before promoting any derived stage.
    seed = None if blockers else mlp["input_dtype_under_conditions"]
    outcomes = [
        chain_case(
            input_dtype=seed,
            shared_dtype=mlp["shared_output_dtype"],
            linear="torch214_native_2d_bf16",
            expert="MarlinExperts",
            norm=p,
        )
        for p in ("native", "vllm_c")
    ]
    dtype = (
        seed if all(c["merged_output_dtype_under_premises"] == "BF16" for c in outcomes) else None
    )
    norm_case = norm_envelope(
        input_dtype=dtype,
        priority=tuple(norm_priority(inductor=False, compile_enabled=False, oink=False)),
        c_supported=True,
        c_args=None,
        oink_supported=False,
        oink_args=None,
        eager_no_overrides=premises["ordinary_eager_cuda_auto"],
    )
    normalized = norm_case["common_output_storage_dtype_under_premises"]
    reduction = sum_contract(
        dtype, matching_output=premises["successful_calls_matching_gemm_destinations"]
    )
    stages = []
    for name, value in (
        ("pre_ffn", mlp["input_dtype_under_conditions"]),
        ("latent_down", dtype),
        ("prepare", dtype),
        ("expert_gemm1_destination", dtype),
        ("situ_destination", dtype),
        ("expert_gemm2_destination", dtype),
        ("moe_sum", reduction["written_scalar_dtype"]),
        ("finalize", dtype),
        ("latent_norm", normalized),
        ("latent_up", normalized),
        ("shared", mlp["shared_output_dtype"]),
        ("shared_routed_merge", normalized),
        ("attnres_delta", normalized),
    ):
        stages.append(
            {
                "stage": name,
                "storage_dtype": value,
                "compute_dtype": None,
                "accumulation_dtype": reduction["accumulation_dtype"]
                if name == "moe_sum"
                else None,
            }
        )
    consumer = mlp["consumer"]
    return {
        "layer_index": i,
        "node_id": mlp["node_id"],
        "consumer": consumer["node_id"],
        "stages": stages,
        "blockers": blockers,
        "conditional_delta_dtype": normalized,
        "conditional_argument_types_complete": normalized == "BF16"
        and consumer["unresolved_dtype_arguments"] == ["delta"],
        "baseline_delta_dtype": None,
        "selected": False,
    }


def audit_f01(artifact: Artifact, root: Path = Path("sources")) -> dict[str, Any]:
    proofs = evidence(root)
    norm = audit_norm_path(root)
    linear = audit_linear_path(root)
    chain = linear["inherited_evidence"]
    profile = chain["approved_profile"]
    config = load_kimi3_sources(root).text_config
    required = {
        "hidden_act": "situ",
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "num_experts_per_token": 16,
        "num_experts": 896,
        "routed_expert_hidden_size": 3584,
    }
    if any(config[k] != v for k, v in required.items()) or any(
        p["ordinary_cuda_branch"] != "F.linear" for p in linear["projections"]
    ):
        raise ValueError("Outside reviewed K3 projection/activation path")
    branch = local_branch(
        passthrough=False,
        all2all=False,
        allow_new=True,
        xpu_batched=False,
        dp_size=profile["settings"]["data_parallel_size"],
        monolithic=False,
    )
    pair = pairing("MarlinExperts", "Standard", batch_invariant=False)
    if branch["branch"] != "NoDPEPModular" or pair["admissible"] is False:
        raise ValueError("Incompatible local Marlin path")
    expert = audit_experts(artifact, sources_root=root)
    mlp = audit_mlp(artifact, sources_root=root)
    if not (
        expert["profile_sha256"] == mlp["profile_sha256"] == profile["sha256"]
        and mlp["input_snapshot"] == expert["input_snapshot"]
    ):
        raise ValueError("Inconsistent input evidence")
    layers = [m for m in mlp["layers"] if m["kind"] == "MoE"]
    if [m["layer_index"] for m in layers] != chain["layer_indices"] or chain[
        "layer_indices"
    ] != list(range(1, 93)):
        raise ValueError("Incomplete K3 layer coverage")
    premises: dict[str, bool | None] = dict.fromkeys(PREMISES, True)
    rows = [producer_row(m, e, premises) for m, e in zip(layers, expert["layers"], strict=True)]
    phase = artifact.scenario.id + ".decode"
    expected = [phase + f".layer.{i:03d}.pre_attention" for i in range(2, 93)] + [
        phase + ".final_attnres"
    ]
    if [r["consumer"] for r in rows] != expected:
        raise ValueError("Missing or duplicate AttnRes consumer")
    base = mlp["summary"]["attnres_conditional_dtype_calls"]
    covered = sum(r["conditional_argument_types_complete"] for r in rows)
    return {
        "purpose": "developer_f01_conditional_producer_table",
        "report_version": "m2-f01-table-1",
        "profile": profile,
        "input_snapshot": expert["input_snapshot"],
        "scenario": artifact.scenario.model_dump(mode="json"),
        "evidence": proofs,
        "producer_sources": expert["evidence"],
        "linear_and_expert_evidence": linear,
        "norm_evidence": norm,
        "conditions": expert["conditions"] + linear["conditions"],
        "additional_case_premises": premises,
        "fixed_config": required,
        "prepare": branch,
        "pairing": pair,
        "static_gate_basis": {
            "device": "CUDA SM100 family premise satisfies Marlin >= 7.5 and C9 family gate",
            "activation": "C20 unmasked SiTU with configured beta, gated MLP",
            "quantization": "Marlin oracle W4A16, MXFP4 static weight, no activation quantization",
            "parallel": "NoDPEP Standard, no two-sided FI NVLink, no LoRA or batch invariance",
            "routing": "Modular inherits permissive route, logits and shape predicates",
            "layout": "K=3584 requires contiguous packed w1.size(1)=224, w2.size(2)//2=3584, "
            "both scales and contiguous BF16 input. Actual repack remains F05.",
            "execution": "Conditional only. Auto selection and installed kernels unknown",
        },
        "lowering_cases": [
            lowering_case(s, oink=o)
            for s in ("matched", "prior_fusion", "unmatched")
            for o in (False, True)
        ],
        "lowering_scope": "Default Inductor without user priorities. Surviving IR dispatch uses "
        "fake arguments, traces the selected function, warns on unmatched nodes. "
        "No inference for fused-away nodes or generated code.",
        "layers": rows,
        "summary": {
            "moe_layers": len(rows),
            "conditional_bf16_deltas": sum(r["conditional_delta_dtype"] == "BF16" for r in rows),
            "prior_conditional_argument_calls": base,
            "combined_conditional_argument_calls": base + covered,
            "total_calls": 2 * len(mlp["layers"]) + 1,
            "baseline_unknown_moe_outputs": len(rows),
        },
        "uncovered": [
            "Actual compiler transformations and OINK/plugin output",
            "Other experts, deferred finalize, non-local parallelism and device availability",
            "Internal GEMM arithmetic, repacked weight validation and runtime execution",
        ],
        "integration_rule": "Require reviewed identical premises and complete row evidence. "
        "Absent conditions retain unknown. No product selection.",
        "backend_selected": None,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
