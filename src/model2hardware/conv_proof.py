"""Apply pinned C7/C8/F01 rules to live inputs without building an audit Artifact."""

from typing import Any

from model2hardware.activation_analysis import trace_prefix
from model2hardware.attnres_analysis import parameter_calls
from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import WorkloadIR
from model2hardware.f01_analysis import producer_row
from model2hardware.kimi3 import _layer_kinds
from model2hardware.loading_analysis import normalize_case, trace_layers
from model2hardware.mlp_analysis import header, layer_boundaries
from model2hardware.prepare_finalize_analysis import local_branch, pairing


def verify_producers(
    ir: WorkloadIR,
    phase: str,
    config: dict[str, Any],
    checkpoint: Checkpoint,
    *,
    merge: bool = False,
) -> None:
    """Called only after exact profile and pinned source checks. No deployment inference."""
    kinds = [kind for kind, _ in _layer_kinds(config)]
    if kinds.count("KDA") != 69 or kinds.count("MLA") != 24:
        raise ValueError("outside fixed F02 layer schedule")
    quant = config["quantization_config"]
    linear = config["linear_attn_config"]
    h, d = linear["num_heads"], linear["head_dim"]
    case = normalize_case(quant, "KimiK3ForConditionalGeneration")
    if (
        (h, d, linear["short_conv_kernel_size"]) != (96, 128, 4)
        or "re:.*self_attn.*" not in quant["ignore"]
        or not case["hook_applies"]
        or any(
            config[key] != value
            for key, value in {
                "hidden_size": 7168,
                "routed_expert_hidden_size": 3584,
                "hidden_act": "situ",
                "activation_situ_beta": 4.0,
                "activation_situ_linear_beta": 25.0,
                "num_experts_per_token": 16,
                "num_experts": 896,
            }.items()
        )
    ):
        raise ValueError("outside fixed F02 activation path")
    nodes = {n.id: n for n in ir.nodes}
    layers = trace_prefix(
        kinds, config["attn_res_block_size"], seed_dtype="BF16", linear_preserves=True
    )
    for i, layer in enumerate(layers):
        node = nodes.get(phase + f".layer.{i:03d}")
        if node is None or node.layer_indices != [i] or node.parent_id != phase:
            raise ValueError("invalid F02 layer binding")
        if kinds[i] != "KDA":
            continue
        boundary = layer["kda_boundary"]
        if (
            boundary["input_cast_allocated"] is not False
            or boundary["qkv_projection_dtype"] != "BF16"
            or boundary["packed_conv_output_dtype"] != "BF16"
            or layer["attention_output_dtype"] != "BF16"
        ):
            raise ValueError("unproven KDA cast or packed dtype")
        for proj, out_dim, in_dim in [
            *((c, h * d, 7168) for c in "qkvg"),
            ("f_a", d, 7168),
            ("b", h, 7168),
            ("f_b", h * d, d),
            ("o", 7168, h * d),
        ]:
            name = f"language_model.model.layers.{i}.self_attn.{proj}_proj.weight"
            entry = checkpoint.entries.get(name)
            if (
                entry is None
                or entry.name != name
                or entry.dtype != "BF16"
                or entry.shape != (out_dim, in_dim)
                or entry.header not in checkpoint.files
            ):
                raise ValueError("unverified KDA projection: " + name)

    calls = parameter_calls(phase, config, checkpoint, layers)
    mlps = layer_boundaries(config, checkpoint, calls, phase)
    if (
        len(calls) != 187
        or any(c["node_id"] not in nodes or not c["native_static_shape_eligible"] for c in calls)
        or any(
            c["unresolved_dtype_arguments"]
            for c in calls
            if c["site"] == "pre_ffn" or c["delta_from"] is None
        )
        or mlps[0]["dense_output_dtype"] != "BF16"
        or mlps[0]["consumer"]["unresolved_dtype_arguments"]
    ):
        raise ValueError("unverified AttnRes or dense consumer")
    # Explicit mapping for k3_f01_eager_marlin_v1. producer_row rejects any
    # extension of F01's premises until this pinned case has been reviewed.
    branch = local_branch(
        passthrough=False,
        all2all=False,
        allow_new=True,
        xpu_batched=False,
        dp_size=1,
        monolithic=False,
    )
    pair = pairing("MarlinExperts", "Standard", batch_invariant=False)
    premises: dict[str, bool | None] = {
        "cuda_sm100_family": True,
        "ordinary_eager_cuda_auto": True,
        "no_overrides_or_autocast": True,
        "no_batch_invariance": True,
        "local_standard_no_fi_nvl": branch["branch"] == "NoDPEPModular",
        "no_lora_or_hooks": True,
        "marlin_mxfp4_w4a16_situ": pair["admissible"] is not False,
        "valid_repacked_weights_scales_and_layout": True,
        "fp32_topk_weights_no_input_weighting": True,
        "no_deferred_finalize": True,
        "successful_calls_matching_gemm_destinations": True,
        "no_oink_or_custom_priority": True,
    }
    for i, (mlp, loading) in enumerate(zip(mlps[1:], trace_layers(mlps[1:], case), strict=True), 1):
        norm = f"language_model.model.layers.{i}.block_sparse_moe.routed_expert_norm.weight"
        expert = {
            "layer_index": i,
            "node_id": phase + f".layer.{i:03d}.ffn",
            "latent_projection_loading": loading["projections"],
            "latent_norm_checkpoint": header(
                checkpoint, norm, (config["routed_expert_hidden_size"],)
            ),
        }
        row = producer_row(mlp, expert, premises)
        if merge:
            from model2hardware.merge_storage import verify_stages

            verify_stages(row["stages"])
        expected = phase + (f".layer.{i + 1:03d}.pre_attention" if i < 92 else ".final_attnres")
        if (
            row["node_id"] not in nodes
            or row["consumer"] != expected
            or not row["conditional_argument_types_complete"]
        ):
            raise ValueError("unverified F01 delta at layer " + str(i))
