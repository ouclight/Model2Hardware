"""Immutable, explicitly selected R01–R13 input; no graph or audit dependencies."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model2hardware.checkpoint import unique_json
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

PROFILE_ID = "kimi3.decode.unsharded.bf16_kda_fp32.v1"
DEFAULT_PROFILE = Path("evals/m2/kimi3_runtime_baseline.json")
KDA_ANALYSIS_PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_baseline_v1"
CONV_PROFILE_ID = "kimi3.decode.unsharded.kda_conv.v2"
CONV_PROFILE = Path("evals/m2/kimi3_runtime_conv.json")
CONV_PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_v2"
MLA_PROFILE_ID = "kimi3.decode.unsharded.kda_conv_mla.v3"
MLA_PROFILE = Path("evals/m2/kimi3_runtime_mla.json")
MLA_PROFILE_SHA256 = "c06ec27e9f596f67edfbcaad864733da9f379effc4dd2eca73eb5c3da266c000"
MLA_PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_v3"
SEMANTICS_PROFILE_ID = "kimi3.decode.unsharded.kda_conv_mla_semantics.v4"
SEMANTICS_PROFILE = Path("evals/m2/kimi3_runtime_semantics.json")
SEMANTICS_PROFILE_SHA256 = "59ff8ffd21677c40dbb0aacb483c61ff9c5e8a93ff1af8bac50bef97fe34e473"
SEMANTICS_PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_semantics_v4"
HYBRID_PROFILE_ID = "kimi3.decode.unsharded.kda_conv_mla_semantics_weights_hybrid.v6"
HYBRID_PROFILE = Path("evals/m2/kimi3_runtime_hybrid.json")
HYBRID_PROFILE_SHA256 = "ffacfa590a3ee04e9abc287bc5fb6c1df9c48260c637a61e4d3408d6d20cc074"
HYBRID_PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_semantics_weights_hybrid_v6"
HYBRID_SPEC = "docs/M2_F06_INTEGRATION_SPEC.md"
HYBRID_SCOPE = (
    "F06-I04 已计请求块余量、有效行生产读写及 MLA 页号和长度读取。整池容量和完整流量未知。"
)
WEIGHTS_PROFILE_ID = "kimi3.decode.unsharded.kda_conv_mla_semantics_weights.v5"
WEIGHTS_PROFILE = Path("evals/m2/kimi3_runtime_weights.json")
WEIGHTS_PROFILE_SHA256 = "37091518a7be956bb925aeb111bfdf0cf9b93fe296d60d51c7bf45482a5223e1"
WEIGHTS_PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_semantics_weights_v5"
WEIGHTS_SPEC = "docs/M2_F05_INTEGRATION_SPEC.md"
WEIGHTS_SCOPE = "F05-I04 已计基础容量和每步必要权重读取。额外副本、峰值和完整访存未知。"
SEMANTICS_SPEC = "docs/M2_F04_INTEGRATION_SPEC.md"
SEMANTICS_SCOPE = (
    "F04-I04 沿用门控 Norm 和融合单组路由，接入最终 Norm、BF16 输出头和两级 greedy。"
    "权重读取、专家侧索引转换和采样元数据仍有未知项。"
)
MLA_SPEC = "docs/M2_F03C_INTEGRATION_SPEC.md"
MLA_SCOPE = (
    "F03-C3 接入有效 KV、Triton MLA 调用边界、共享 kv_b 与吸收投影；"
    "页表元数据、完整池和工作区仍未知。"
)
CONV_SPEC = "docs/M2_F02_CONVOLUTION_SPEC.md"
CONV_SCOPE = (
    "F02-B 在 eager Marlin 跨层条件与 INT32 decode_conv_indices 假设下核算卷积及递推边界。"
    "raw_g、raw_beta、递推输出、完整池、临时峰值及总流量未知。"
)
INTEGRATION_SPEC = "docs/M2_RUNTIME_INTEGRATION_SPEC.md"
KDA_INTEGRATION_SCOPE = (
    "RI 已接入 KDA 状态有效容量小计、指定条件零副本及 packed recurrence 融合边界逻辑访问；"
    "完整状态池、激活/index 宽度及区域外物化仍未知。"
    "不是 KDA 全部容量/流量、HBM 流量或完整模型分析。"
)
APPROVED_SETTINGS: dict[str, str | int | bool | None] = {
    "tensor_parallel_size": 1,
    "pipeline_parallel_size": 1,
    "data_parallel_size": 1,
    "decode_context_parallel_size": 1,
    "prefill_context_parallel_size": 1,
    "enable_expert_parallel": False,
    "enable_sequence_parallel": False,
    "decode_backend": "auto",
    "model_dtype": "bfloat16",
    "expert_quantization": "compressed-tensors/mxfp4-pack-quantized",
    "expert_weight_bits": 4,
    "expert_group_size": 32,
    "expert_scale_bits": 8,
    "kda_decode_backend": "triton",
    "speculative_config": None,
    "num_spec": 0,
    "kda_spec_decode_backend": "native",
    "kda_prefill_backend": "triton",
    "mamba_cache_dtype": "bfloat16",
    "mamba_ssm_cache_dtype": "float32",
    "VLLM_SSM_CONV_STATE_LAYOUT": "SD",
    "cache_dtype": "bfloat16",
    "special_parameter_dtype_policy": "source_explicit_fp32",
    "compute_dtype_policy": "per_operator_evidence",
    "accumulation_dtype_policy": "per_operator_evidence",
    "enable_prefix_caching": False,
    "mamba_cache_mode": "none",
    "use_kda_recoverssm": False,
    "use_replayssm": False,
    "weight_residency": "one_unsharded_text_copy_all_experts",
    "weight_offload": "none",
    "state_capacity_scope": "active_request_payload_only",
    "logical_access_policy": "once_per_verified_fused_boundary",
    "mla_attention_backend": None,
    "moe_backend": None,
    "cache_block_size": None,
    "state_pool_slots": None,
    "state_index_dtype": None,
}
CONV_SETTINGS = {
    **APPROVED_SETTINGS,
    "moe_backend": "marlin",
    "state_index_dtype": "int32",
    "activation_case": "k3_f01_eager_marlin_v1",
    "index_case": "v1_gpu_non_align_decode_v1",
}


MLA_SETTINGS = {
    **CONV_SETTINGS,
    "mla_attention_backend": "TRITON_MLA",
    "mla_case": "k3_dense_triton_bf16_cold_v1",
}


SEMANTICS_CASES = {
    "gated_norm_case": "k3_fla_triton_contiguous_v1",
    "routing_case": "k3_cuda_fused_single_group_v1",
    "output_case": "k3_bf16_greedy_fp32_v1",
}
SEMANTICS_SETTINGS = {**MLA_SETTINGS, **SEMANTICS_CASES}


WEIGHTS_CASES = {
    "weight_layout_case": "k3_unsharded_marlin_cold_v1",
    "weight_read_case": "k3_unique_decode_slices_v1",
}
WEIGHTS_SETTINGS = {**SEMANTICS_SETTINGS, **WEIGHTS_CASES}


HYBRID_CASES = {
    "hybrid_pool_case": "k3_equal_pages_single_rank_v1",
    "request_block_overhead": "kda_padding_unused_layers_mla_tail",
    "addressing_case": "v1_gpu_single_row_pure_decode_v1",
}
HYBRID_SETTINGS = {**WEIGHTS_SETTINGS, **HYBRID_CASES}


ACTIVATION_SPEC = "docs/M2_F07_INTEGRATION_SPEC.md"
ACTIVATION_ACCESS_CASE = "k3_single_row_split_mla_direct_marlin_v1"
ACTIVATION_SCOPE = "F07-I04 已计跨层、首尾、MoE 和 Attention 条件激活访问。完整访问与临时峰值未知。"


@dataclass(frozen=True)
class ActivationProfile:
    mode: str
    digest: str

    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.activation_{self.mode}.v7"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.activation_{self.mode}_v7"


ACTIVATION_PROFILES = {
    p.profile_id: p
    for p in (
        ActivationProfile(
            "fused", "a43ada97908d60c70955ae082df4076f1ff3febb3ca2a75a89aa43f534547c93"
        ),
        ActivationProfile(
            "materialized", "749252592954d095993efe80bf056ffdc2184ff5873136c1a831f6a0ccac1d46"
        ),
    )
}


COUNTS_SPEC = "docs/M2_F08_INTEGRATION_SPEC.md"
COUNTS_CASE = "k3_decode_counts_v1"
COUNTS_SCOPE = (
    "F08-I04 已计专家组缩放、解码请求及单组 Top-K 条件比较，MLA 同型透传。缓存读取与寻址部分核算。"
)


@dataclass(frozen=True)
class CountsProfile(ActivationProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.counts_{self.mode}.v8"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.counts_{self.mode}_v8"


COUNTS_PROFILES = {
    p.profile_id: p
    for p in (
        CountsProfile("fused", "af596ebafbdeacec496583ff0c0c746b38c0e1e070317778e45582bd3a1811a2"),
        CountsProfile(
            "materialized", "b11b758eef5886c77cd0241d36947147d3e971305787267d77ead22fc88825cb"
        ),
    )
}


ADDRESS_SPEC = "docs/M2_F09_ADDRESSING_REVIEW.md"
ADDRESS_CASE = "k3_active_addresses_v1"


@dataclass(frozen=True)
class AddressProfile(CountsProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.address_{self.mode}.v9"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.address_{self.mode}_v9"


ADDRESS_PROFILES = {
    p.profile_id: p
    for p in (
        AddressProfile("fused", "1bd54ad59336ced591948a023216b1dd7aa8e1c97bec0155eddec8b6bce0c66d"),
        AddressProfile(
            "materialized", "3b2cd6b583b61be6133781c7b1b45bd5cfbd1f4e28cf43c1cb06a78d4ddf1571"
        ),
    )
}
MERGE_SPEC = "docs/M2_F09_MERGE_REVIEW.md"
MERGE_CASE = "k3_eager_bf16_merge_v1"


@dataclass(frozen=True)
class MergeProfile(AddressProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.merge_{self.mode}.v10"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.merge_{self.mode}_v10"


MERGE_PROFILES = {
    p.profile_id: p
    for p in (
        MergeProfile("fused", "4ec17833b606e3b3177c7d8aea0ddab7b7efc6fbd545930fda419efe682b4465"),
        MergeProfile(
            "materialized", "a1d091712fd0dcf2d00c7803bda0c4487a11e0b66207e87706658776f2aaeac2"
        ),
    )
}

PROJECTION_SPEC = "docs/M2_F09_CONTRACTIONS_REVIEW.md"
PROJECTION_CASE = "k3_eager_bf16_linear_v1"


@dataclass(frozen=True)
class ProjectionProfile(MergeProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.projection_{self.mode}.v11"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.projection_{self.mode}_v11"


PROJECTION_PROFILES = {
    p.profile_id: p
    for p in (
        ProjectionProfile(
            "fused", "33eec783786a08d21e99aba6bf07e1913fca237cbba4fa8bb4c4ba2c08bd8cab"
        ),
        ProjectionProfile(
            "materialized", "07d6645e8536adf316bb152d32ffa54ea449189146d6507e9440f3e2a12a3eae"
        ),
    )
}
FFN_SPEC = "docs/M2_F09_FFN_REVIEW.md"
FFN_CASE = "k3_eager_bf16_situ_v1"


@dataclass(frozen=True)
class FFNProfile(ProjectionProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.ffn_{self.mode}.v12"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.ffn_{self.mode}_v12"


FFN_PROFILES = {
    p.profile_id: p
    for p in (
        FFNProfile("fused", "892217b91038fbdc727e6eaca9e8a0810e4eeedebd4cb8d9979cc9eb9bce1a0c"),
        FFNProfile(
            "materialized", "d90d66fff314f6a0477652bffab2400141a52a5ee94bb84db6d356fae6fdca21"
        ),
    )
}
KDA_PROJECTION_SPEC = "docs/M2_F09_REMAINING_REVIEW.md"
KDA_PROJECTION_CASE = "k3_eager_bf16_qkvgfab_v1"


@dataclass(frozen=True)
class KDAProjectionProfile(FFNProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.kda_projection_{self.mode}.v13"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.kda_projection_{self.mode}_v13"


KDA_PROJECTION_PROFILES = {
    p.profile_id: p
    for p in (
        KDAProjectionProfile(
            "fused", "09f65b896b31894d6feccf317dcbe861fdc5b545e2092111072790365d39a11b"
        ),
        KDAProjectionProfile(
            "materialized", "1973f23df5e3a60965a38dcf5d67d025c95d342bf371e59cd5870fc87afb6968"
        ),
    )
}
EXPERT_WORKSPACE_SPEC = "docs/M2_F09_EXPERT_WORKSPACE_REVIEW.md"
EXPERT_WORKSPACE_CASE = "k3_marlin_bf16_strided_v1"


@dataclass(frozen=True)
class ExpertWorkspaceProfile(KDAProjectionProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.expert_workspace_{self.mode}.v14"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.expert_workspace_{self.mode}_v14"


EXPERT_WORKSPACE_PROFILES = {
    p.profile_id: p
    for p in (
        ExpertWorkspaceProfile(
            "fused", "95f1654a81545e4f963348dd28f1295dd5f5d3c2d4d6551593046f94c4ba74a5"
        ),
        ExpertWorkspaceProfile(
            "materialized", "4917bb84f30289505a24ba5edf7969850a86fd7ade0b253035cb9ae50c0a4c25"
        ),
    )
}
MLA_LINEAR_SPEC = "docs/M2_F09_MLA_LINEAR_REVIEW.md"
MLA_LINEAR_CASE = "k3_split_mla_bf16_v1"


@dataclass(frozen=True)
class MLALinearProfile(ExpertWorkspaceProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.mla_linear_{self.mode}.v15"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.mla_linear_{self.mode}_v15"


MLA_LINEAR_PROFILES = {
    p.profile_id: p
    for p in (
        MLALinearProfile(
            "fused", "5f560816b0ba15b5032d29dd892eb19561fb2df8cb8d92f1cef363a78876e8fd"
        ),
        MLALinearProfile(
            "materialized", "6480c29e19301166d8177da1e12479055f99553f03fddfb43a615a76f89e280a"
        ),
    )
}
MLA_BMM_SPEC = "docs/M2_F09_MLA_BMM_REVIEW.md"
MLA_BMM_CASE = "k3_cold_mla_bmm_bf16_v1"


@dataclass(frozen=True)
class MLABMMProfile(MLALinearProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.mla_bmm_{self.mode}.v16"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.mla_bmm_{self.mode}_v16"


MLA_BMM_PROFILES = {
    p.profile_id: p
    for p in (
        MLABMMProfile("fused", "668c88a7d6c1991959fcd63c4db9b9a5ebc2c46acc3af49afce3af3b5ea24274"),
        MLABMMProfile(
            "materialized", "1c1993ea3c9d8a45d5499930fb3ff8c20b08ad7394bb934d9a7f9d2948ace0ef"
        ),
    )
}
MLA_ATTENTION_SPEC = "docs/M2_F09_MLA_ATTENTION_REVIEW.md"
MLA_ATTENTION_CASE = "k3_grouped_triton_mla_bf16_v1"


@dataclass(frozen=True)
class MLAAttentionProfile(MLABMMProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.mla_attention_{self.mode}.v17"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.mla_attention_{self.mode}_v17"


MLA_ATTENTION_PROFILES = {
    p.profile_id: p
    for p in (
        MLAAttentionProfile(
            "fused", "342477590e90e82d8a2b864dfc41c6629767cca6fe3f71f5f77f202b04247724"
        ),
        MLAAttentionProfile(
            "materialized", "bbd6b353a464d97c1af38f06d22dfa67e147eac8d534a14f3d39d73e250bbc4a"
        ),
    )
}
KDA_RECURRENCE_SPEC = "docs/M2_F09_KDA_RECURRENCE_REVIEW.md"
KDA_RECURRENCE_CASE = "k3_packed_kda_internal_v1"


@dataclass(frozen=True)
class KDARecurrenceProfile(MLAAttentionProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.kda_recurrence_{self.mode}.v18"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.kda_recurrence_{self.mode}_v18"


KDA_RECURRENCE_PROFILES = {
    p.profile_id: p
    for p in (
        KDARecurrenceProfile(
            "fused", "5b4a3b7d7301c794ccb60a9aeeaa9f1ff3d0758834708f324c5d0a3cc3e32391"
        ),
        KDARecurrenceProfile(
            "materialized", "741bbbbdc739266746df22bcf5da4d91bb36b0b0c9da7e99920bf5b77e6b02cc"
        ),
    )
}
EXPERT_DOWN_SPEC = "docs/M2_F09_EXPERT_DOWN_REVIEW.md"
EXPERT_DOWN_CASE = "k3_marlin_weighted_direct_v1"


@dataclass(frozen=True)
class ExpertDownProfile(KDARecurrenceProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.expert_down_{self.mode}.v19"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.expert_down_{self.mode}_v19"


EXPERT_DOWN_PROFILES = {
    p.profile_id: p
    for p in (
        ExpertDownProfile(
            "fused", "dd87c2e805cb252995c3682efc1176e032b2ba8e297c213bd42f70a6ffd23c01"
        ),
        ExpertDownProfile(
            "materialized", "96901dc396855c7f806c2227929aad56153ef5b3c4cb01e03fbdb5e269e3bcc8"
        ),
    )
}
FUSION_SPEC = "docs/M2_F09_FUSION_REVIEW.md"
FUSION_CASE = "k3_attnres_situ_boundary_v1"


@dataclass(frozen=True)
class FusionProfile(ExpertDownProfile):
    @property
    def profile_id(self) -> str:
        return f"kimi3.decode.unsharded.fusion_{self.mode}.v20"

    @property
    def plan(self) -> str:
        return f"kimi3.decode.vllm_0_34_0.latent_mla.fusion_{self.mode}_v20"


FUSION_PROFILES = {
    p.profile_id: p
    for p in (
        FusionProfile("fused", "f0474cd32ad81ac7c7106da1fea7ebc441125b9b33e84790daeb6d311ece4ffe"),
        FusionProfile(
            "materialized", "76fbbb2e0908a39cabdfcbf8068f24fa7a249713475993eb25ce903eab669d3b"
        ),
    )
}
ALL_ACTIVATIONS = {
    **FUSION_PROFILES,
    **EXPERT_DOWN_PROFILES,
    **KDA_RECURRENCE_PROFILES,
    **MLA_ATTENTION_PROFILES,
    **MLA_BMM_PROFILES,
    **MLA_LINEAR_PROFILES,
    **EXPERT_WORKSPACE_PROFILES,
    **KDA_PROJECTION_PROFILES,
    **FFN_PROFILES,
    **ACTIVATION_PROFILES,
    **COUNTS_PROFILES,
    **ADDRESS_PROFILES,
    **MERGE_PROFILES,
    **PROJECTION_PROFILES,
}


def _validate_settings(profile_id: str, settings: Any) -> None:
    activation = ALL_ACTIVATIONS.get(profile_id)
    if activation is not None:
        expected = {
            **HYBRID_SETTINGS,
            "activation_access_case": ACTIVATION_ACCESS_CASE,
            "mla_sigmoid_case": activation.mode,
        }
        if isinstance(activation, CountsProfile):
            expected["operator_count_case"] = COUNTS_CASE
        if isinstance(activation, AddressProfile):
            expected["address_count_case"] = ADDRESS_CASE
        if isinstance(activation, MergeProfile):
            expected["merge_storage_case"] = MERGE_CASE
        if isinstance(activation, ProjectionProfile):
            expected["projection_storage_case"] = PROJECTION_CASE
        if isinstance(activation, FFNProfile):
            expected["ffn_storage_case"] = FFN_CASE
        if isinstance(activation, KDAProjectionProfile):
            expected["kda_projection_case"] = KDA_PROJECTION_CASE
        if isinstance(activation, ExpertWorkspaceProfile):
            expected["expert_workspace_case"] = EXPERT_WORKSPACE_CASE
        if isinstance(activation, MLALinearProfile):
            expected["mla_linear_case"] = MLA_LINEAR_CASE
        if isinstance(activation, MLABMMProfile):
            expected["mla_bmm_case"] = MLA_BMM_CASE
        if isinstance(activation, MLAAttentionProfile):
            expected["mla_attention_case"] = MLA_ATTENTION_CASE
        if isinstance(activation, KDARecurrenceProfile):
            expected["kda_recurrence_case"] = KDA_RECURRENCE_CASE
        if isinstance(activation, ExpertDownProfile):
            expected["expert_down_case"] = EXPERT_DOWN_CASE
        if isinstance(activation, FusionProfile):
            expected["fusion_case"] = FUSION_CASE
    elif profile_id == HYBRID_PROFILE_ID:
        expected = HYBRID_SETTINGS
    elif profile_id == WEIGHTS_PROFILE_ID:
        expected = WEIGHTS_SETTINGS
    elif profile_id == SEMANTICS_PROFILE_ID:
        expected = SEMANTICS_SETTINGS
    elif profile_id == MLA_PROFILE_ID:
        expected = MLA_SETTINGS
    elif profile_id == CONV_PROFILE_ID:
        expected = CONV_SETTINGS
    elif profile_id == PROFILE_ID:
        expected = APPROVED_SETTINGS
    else:
        raise ValueError("runtime baseline identity is not approved")
    if not isinstance(settings, dict) or set(settings) != set(expected):
        raise ValueError("runtime baseline requires exactly the approved settings")
    for name, value in expected.items():
        if type(settings[name]) is not type(value) or settings[name] != value:
            raise ValueError(f"runtime baseline setting differs from approved value: {name}")


@dataclass(frozen=True)
class RuntimeBaseline:
    """Internal immutable configuration. No permissive defaults or backend fallback."""

    sha256: str
    settings: tuple[tuple[str, str | int | bool | None], ...]
    profile_id: str = PROFILE_ID

    @property
    def is_conv(self) -> bool:
        return self.profile_id == CONV_PROFILE_ID or self.is_mla

    @property
    def is_mla(self) -> bool:
        return self.profile_id == MLA_PROFILE_ID or self.is_semantics

    @property
    def is_semantics(self) -> bool:
        return self.profile_id == SEMANTICS_PROFILE_ID or self.is_weights

    @property
    def is_weights(self) -> bool:
        return self.profile_id == WEIGHTS_PROFILE_ID or self.is_hybrid

    @property
    def is_hybrid(self) -> bool:
        return self.profile_id == HYBRID_PROFILE_ID or self.activation is not None

    @property
    def activation(self) -> ActivationProfile | None:
        if not isinstance(self.profile_id, str):
            raise ValueError("invalid profile ID")
        return ALL_ACTIVATIONS.get(self.profile_id)

    def validate(self) -> None:
        if self.activation is not None and self.sha256 != self.activation.digest:
            version = self.activation.profile_id.rsplit(".", 1)[1]
            raise ValueError(f"unexpected {version} profile digest")
        if self.profile_id == HYBRID_PROFILE_ID and self.sha256 != HYBRID_PROFILE_SHA256:
            raise ValueError("unexpected v6 profile digest")
        if self.profile_id == WEIGHTS_PROFILE_ID and self.sha256 != WEIGHTS_PROFILE_SHA256:
            raise ValueError("unexpected v5 profile digest")
        if self.profile_id == SEMANTICS_PROFILE_ID and self.sha256 != SEMANTICS_PROFILE_SHA256:
            raise ValueError("unexpected v4 profile digest")
        if self.profile_id == MLA_PROFILE_ID and self.sha256 != MLA_PROFILE_SHA256:
            raise ValueError("unexpected v3 profile digest")
        settings = dict(self.settings)
        if len(settings) != len(self.settings):
            raise ValueError("duplicate settings in approved profile")
        _validate_settings(self.profile_id, settings)

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "model_commit": MODEL_COMMIT,
            "runtime_commit": RUNTIME_COMMIT,
            "settings": dict(self.settings),
        }


def load_runtime_baseline(path: Path = DEFAULT_PROFILE) -> RuntimeBaseline:
    """Validate and hash the same bounded bytes exactly once, without file caching."""
    with path.open("rb") as stream:
        raw = stream.read(16 * 1024 + 1)
    if len(raw) > 16 * 1024:
        raise ValueError("runtime baseline exceeds input limit")
    supplied = unique_json(raw)
    if not isinstance(supplied, dict) or set(supplied) != {
        "profile_id",
        "model_commit",
        "runtime_commit",
        "settings",
    }:
        raise ValueError("invalid runtime baseline fields")
    for name, expected in (
        ("model_commit", MODEL_COMMIT),
        ("runtime_commit", RUNTIME_COMMIT),
    ):
        if supplied[name] != expected:
            raise ValueError("runtime baseline identity is not approved")
    settings = supplied["settings"]
    if not isinstance(settings, dict):
        raise ValueError("invalid runtime settings")
    profile = RuntimeBaseline(
        hashlib.sha256(raw).hexdigest(), tuple(sorted(settings.items())), supplied["profile_id"]
    )
    profile.validate()
    return profile
