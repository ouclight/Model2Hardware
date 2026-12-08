"""C8 conditional storage-dtype proof, not runtime execution or product mutation."""

from pathlib import Path
from typing import Any

from model2hardware.activation_sources import RECEIPT, run
from model2hardware.contracts import Artifact
from model2hardware.kda_convolution import audit_kimi3_convolution
from model2hardware.kda_producer_sources import verify
from model2hardware.kimi3 import _layer_kinds
from model2hardware.runtime_profile import DEFAULT_PROFILE
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_COMMIT,
    _manifest_records,
    _read_verified,
    load_kimi3_sources,
)

KDA = "vllm/models/kimi_k3/nvidia/"
LAYERS = "vllm/model_executor/layers/"
# File hashes are verified before using these manually reviewed rules.
PROOFS = (
    (
        "loader",
        "vllm/model_executor/model_loader/base_loader.py",
        75,
        102,
        "普通 loader 在 model_config.dtype 的默认 dtype 上下文内创建模型和加载权重",
    ),
    (
        "dtype_context",
        "vllm/utils/torch_utils.py",
        183,
        197,
        "默认 torch dtype 设置与 finally 恢复，不是运行中 autocast",
    ),
    (
        "embedding_ctor",
        KDA + "model.py",
        1010,
        1020,
        "文本 embed_tokens 没有传 quant_config 或 params_dtype",
    ),
    (
        "embedding_allocation",
        LAYERS + "vocab_parallel_embedding.py",
        42,
        93,
        "未量化 embedding 按 params_dtype 分配，F.embedding 查询权重；非计算累加精度",
    ),
    (
        "embedding_default",
        LAYERS + "vocab_parallel_embedding.py",
        315,
        375,
        "未指定量化方法使用 UnquantizedEmbeddingMethod；params_dtype 取默认 dtype",
    ),
    (
        "embedding_tp1",
        LAYERS + "vocab_parallel_embedding.py",
        527,
        535,
        "TP=1 直接 embedding，不进入多分片融合/归约路径",
    ),
    (
        "seed_and_loop",
        KDA + "model.py",
        1203,
        1268,
        "token ID 路径初始化 prefix 和同 dtype block_residual，再逐层传递；inputs_embeds 是旁路",
    ),
    (
        "prefix_rules",
        KDA + "model.py",
        855,
        951,
        "pre AttnRes 返回 prefix dtype；每 block 首层 post AttnRes 将 prefix 替换为 Attention 输出",
    ),
    (
        "triton_attnres",
        KDA + "ops/attn_res.py",
        69,
        99,
        "delta 加法以 FP32 计算，再写回 prefix/blocks 指针的存储类型",
    ),
    (
        "attnres_dispatch",
        KDA + "ops/attn_res.py",
        189,
        215,
        "SM100 family/布局/算子存在等条件选择 native，否则 output=prefix.new_empty",
    ),
    (
        "native_wrapper",
        "vllm/_custom_ops.py",
        2949,
        2975,
        "native 包装器 output=torch.empty_like(prefix)，分配类型同 prefix",
    ),
    (
        "native_contract",
        "csrc/kimi_k3/attn_res_kernel.cu",
        930,
        1010,
        "原生 kernel 使用 BF16 指针，不可把指针强转当作对任意 delta dtype 的自动转换",
    ),
    (
        "kda_output",
        KDA + "kda.py",
        975,
        995,
        "core_attn_out 按 hidden_states.dtype 预分配，reshape 后 o_proj；"
        "不是用 FP32 state 决定输出",
    ),
    (
        "linear_dtype",
        LAYERS + "linear.py",
        159,
        244,
        "未量化权重 params_dtype，CUDA 后处理保留权重存储类型；apply 选择 batch-invariant 或 GEMM",
    ),
    (
        "linear_resolver",
        LAYERS + "linear.py",
        282,
        301,
        "quant_config 存在时经过 resolve_quant_method，而非直接套 checkpoint ignore",
    ),
    (
        "online_override",
        LAYERS + "quantization/base_config.py",
        311,
        398,
        "无 online_config 保留 checkpoint 方法；在线 target 可覆盖未量化层，含激活覆盖",
    ),
    (
        "backend_default",
        "vllm/config/kernel.py",
        379,
        412,
        "linear_backend 默认 auto 不是具体 kernel；另有 per-quant 配置，不能据此反推 GPU",
    ),
    (
        "dispatch",
        LAYERS + "utils.py",
        861,
        893,
        "CUDA auto 或不匹配 FlashInfer backend 走 cuda_unquantized_gemm；不支持时回退",
    ),
    (
        "auto_path",
        LAYERS + "utils.py",
        566,
        639,
        "skinny 计划/shape/dtype/布局命中走 CuTe；否则 F.linear；未选具体设备",
    ),
    (
        "flashinfer_guard",
        LAYERS + "utils.py",
        104,
        190,
        "SM100 family、BF16、连续性/对齐/shape 等准入，失败回退 F.linear",
    ),
    (
        "flashinfer_dtype",
        "vllm/utils/flashinfer.py",
        39,
        55,
        "mm_bf16 显式 out_dtype=torch.bfloat16",
    ),
    (
        "batch_dtype",
        "vllm/model_executor/determinism/batch_invariant.py",
        284,
        303,
        "CUDA batch-invariant matmul 检查输入/权重 dtype 相同，默认按 a.dtype 分配输出",
    ),
    (
        "batch_entry",
        "vllm/model_executor/determinism/batch_invariant.py",
        1147,
        1153,
        "linear_batch_invariant 经 mm_batch_invariant，无 out_dtype 覆盖",
    ),
    (
        "skinny_dtype",
        "vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py",
        219,
        260,
        "检查 BF16/FP16 与输入权重同类型，输出沿用 a.dtype",
    ),
    (
        "low_latency_dtype",
        KDA + "low_latency_gemm.py",
        712,
        760,
        "低时延 runtime 准入要求 BF16，CuTe/DSV3 输出保留 BF16",
    ),
    (
        "low_latency_fallback",
        KDA + "low_latency_gemm.py",
        957,
        973,
        "低时延方法在 bias/batch-invariant/runtime 条件不满足或计划无结果时回退父方法",
    ),
    (
        "low_latency_install",
        KDA + "low_latency_gemm.py",
        1042,
        1093,
        "仅 BF16 model、指定设备 shape 表、exact UnquantizedLinearMethod 可替换",
    ),
    (
        "gemm_ar_excluded",
        "vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py",
        1120,
        1155,
        "GEMM-RS/AR 准入 TP=2..16，TP=1 即使 flag 开启也不能激活",
    ),
)

BACKENDS = (
    (
        "auto_cuda",
        "未量化 CUDA 分派；skinny 计划/布局命中则 CuTe，否则 F.linear",
        ["dispatch", "auto_path", "skinny_dtype"],
    ),
    (
        "flashinfer_cutedsl",
        "显式后端且支持环境；运行准入不满足回退 F.linear",
        ["flashinfer_guard", "flashinfer_dtype"],
    ),
    (
        "batch_invariant",
        "VLLM_BATCH_INVARIANT 且 CUDA，优先于普通 GEMM 分派",
        ["linear_dtype", "batch_entry", "batch_dtype"],
    ),
    (
        "kimi_low_latency",
        "BF16、设备/shape 表命中且原方法恰为未量化；未命中回退父方法",
        ["low_latency_install", "low_latency_dtype", "low_latency_fallback"],
    ),
)


def trace_prefix(
    kinds: list[str],
    block_size: int,
    *,
    seed_dtype: str | None,
    linear_preserves: bool | None,
) -> list[dict[str, Any]]:
    """Storage transfer rules only. An unknown reset must poison subsequent prefix proofs."""
    if (
        type(block_size) is not int
        or block_size <= 0
        or not kinds
        or any(k not in {"KDA", "MLA"} for k in kinds)
        or seed_dtype not in {None, "BF16"}
        or (linear_preserves is not None and type(linear_preserves) is not bool)
    ):
        raise ValueError("unsupported precision proof inputs")
    prefix = seed_dtype
    rows = []
    for i, kind in enumerate(kinds):
        incoming = prefix
        attention_out = prefix if kind == "KDA" and linear_preserves is True else None
        reset = i % block_size == 0
        if reset:
            prefix = attention_out
        rows.append(
            {
                "layer_index": i,
                "attention_kind": kind,
                "prefix_reset": reset,
                "prefix_before_dtype": incoming,
                "attention_input_dtype": incoming,
                "attention_output_dtype": attention_out,
                "kda_boundary": {
                    "qkv_projection_dtype": incoming if linear_preserves is True else None,
                    "gate_and_beta_projection_dtype": incoming
                    if linear_preserves is True
                    else None,
                    "core_output_storage_dtype": incoming,
                    "packed_conv_output_dtype": incoming if linear_preserves is True else None,
                    "input_cast_allocated": False
                    if incoming == "BF16" and linear_preserves is True
                    else None,
                }
                if kind == "KDA"
                else None,
                "prefix_after_dtype": prefix,
                "mlp_input_dtype": prefix,
                "mlp_output_dtype": None,
                "block_storage_dtype": seed_dtype,
                "rule": "reset_from_attention" if reset else "in_place_prefix_storage_preserved",
                "scope": "conditional storage-type proof, not all activation/accumulator types",
            }
        )
    return rows


def audit_activations(
    artifact: Artifact,
    *,
    sources_root: Path = Path("sources"),
    manifest_path: Path = DEFAULT_MANIFEST,
    profile_path: Path = DEFAULT_PROFILE,
    receipt_path: Path = RECEIPT,
) -> dict[str, Any]:
    c8 = run(sources_root, receipt_path)
    c7 = verify(sources_root)
    base = audit_kimi3_convolution(
        artifact, sources_root=sources_root, manifest_path=manifest_path, profile_path=profile_path
    )
    sources = load_kimi3_sources(sources_root, manifest_path)
    config = sources.text_config
    _, original = _manifest_records(manifest_path)
    records = {r["path"]: r for r in [*c7["files"], *c8["files"]]}
    evidence = {}
    for key, name, first, last, conclusion in PROOFS:
        row = records.get(name) or original["runtime/" + name]
        data = _read_verified(
            sources_root / "runtimes/vllm" / RUNTIME_COMMIT / name, row["sha256"], row["bytes"]
        )
        if not 1 <= first <= last <= len(data.splitlines()):
            raise ValueError("invalid source location: " + key)
        evidence[key] = {
            "path": name,
            "url": row["url"],
            "sha256": row["sha256"],
            "lines": [first, last],
            "conclusion": conclusion,
        }
    quant = config["quantization_config"]
    if (
        quant["quant_method"] != "compressed-tensors"
        or "re:.*self_attn.*" not in quant["ignore"]
        or quant.get("transform_config")
    ):
        raise ValueError("unsupported checkpoint quantization policy")
    kinds = [attention for attention, _ in _layer_kinds(config)]
    rows = trace_prefix(
        kinds, config["attn_res_block_size"], seed_dtype="BF16", linear_preserves=True
    )
    layer_nodes = {n.id: n for n in artifact.ir.nodes if n.kind == "layer_group"}
    if len(layer_nodes) != len(rows):
        raise ValueError("cross-layer audit requires every configured layer group")
    for row in rows:
        row["node_id"] = f"{artifact.scenario.id}.decode.layer.{row['layer_index']:03d}"
        node = layer_nodes.get(row["node_id"])
        if (
            node is None
            or node.layer_indices != [row["layer_index"]]
            or node.parent_id != artifact.scenario.id + ".decode"
        ):
            raise ValueError("cross-layer audit layer binding mismatch")
        row["evidence_keys"] = [
            "seed_and_loop",
            "prefix_rules",
            "triton_attnres",
            "native_wrapper",
            "kda_output",
            "linear_dtype",
        ]
    resets = [r["layer_index"] for r in rows if r["prefix_reset"]]
    kda_rows = [r for r in rows if r["attention_kind"] == "KDA"]
    proof_closed = all(r["attention_output_dtype"] == "BF16" for r in kda_rows)
    return {
        "purpose": "developer_cross_layer_activation_audit",
        "report_version": "m2c8-activation-audit-1",
        "profile": base["profile"],
        "profile_sha256": base["profile_sha256"],
        "input_snapshot": base["input_snapshot"],
        "product_metrics_modified": False,
        "selected_backend": None,
        "runtime_execution_verified": False,
        "all_activation_dtypes_verified": False,
        "case_status": "conditional_proof_not_new_profile_selection",
        "conditions": [
            "NVIDIA ordinary Decode; original loader with model_dtype=BF16; TP/PP/SP baseline",
            "token IDs through original embedding, not external inputs_embeds or patched weights",
            "checkpoint quantization, no online target/activation/transform override "
            "of KDA linears",
            "no external autocast, model rewrite, adapter or custom-op dtype replacement",
            "covered CUDA linear implementations; ordinary successful operator contracts",
        ],
        "evidence": evidence,
        "c7_sources": c7,
        "c8_sources": c8,
        "layers": rows,
        "linear_backends": [
            {
                "backend_family": name,
                "conditions": condition,
                "bf16_output_if_bf16_input_and_weight": True,
                "selected": False,
                "evidence_keys": keys,
            }
            for name, condition, keys in BACKENDS
        ],
        "backend_selection_notes": {
            "auto_is_not_a_kernel": True,
            "flashinfer_guard": "CUDA SM100 family, BF16 input and weight, same device, "
            "contiguous tensors, nonempty M/K/N, K multiple of 128, 32-byte pointer alignment; "
            "bias absent here. Failed guard falls back to F.linear.",
            "skinny_guard": "Bias-free, CUDA 2-D input; BF16 weight/input, known shape/token "
            "plan, contiguous weight and supported row stride. Otherwise F.linear.",
            "gemm_rs_ar": "Excluded by TP=1, even if feature flag is enabled; no "
            "collective selected by this audit.",
            "projection_overlap": "TP=8-only optimization is excluded by TP=1 (C7).",
            "unselected": [
                "GPU model",
                "linear_backend",
                "VLLM_BATCH_INVARIANT",
                "online quantization targets",
                "external autocast",
            ],
        },
        "summary": {
            "layers": len(rows),
            "prefix_reset_layers": resets,
            "all_reset_layers_are_kda": all(kinds[i] == "KDA" for i in resets),
            "conditional_kda_bf16_inputs": sum(
                r["attention_kind"] == "KDA" and r["attention_input_dtype"] == "BF16" for r in rows
            ),
            "conditional_kda_bf16_outputs": sum(
                r["attention_kind"] == "KDA" and r["attention_output_dtype"] == "BF16" for r in rows
            ),
            "kda_storage_proof_closed_under_conditions": proof_closed,
            "kda_conv_cast": "under proven case: BF16 -> BF16, no dtype-conversion copy"
            if proof_closed
            else None,
            "packed_conv_output": "under proven case: empty_like(BF16 projection) is BF16"
            if proof_closed
            else None,
            "product_dtype_changed": False,
        },
        "remaining": {
            "native_attnres_input_validity": "native kernel uses BF16 pointers without dtype "
            "conversion; MLA/MoE delta and all weight arguments need separate validity proof. "
            "Output allocation proof does not prove this kernel computes correct values.",
            "linear_overrides": "online_config/target can override checkpoint method. Existing "
            "profile does not encode this choice; conditional result is not selected globally.",
            "other_activations": "MLA/MoE internals, MLP outputs and all accumulator types remain "
            "unverified; only prefix, block storage and covered KDA boundaries are traced.",
            "memory": "no new capacity, access, temporary peak or HBM estimates; no product "
            "integration, no addition of C5/C6/C7 subtotals",
        },
    }
