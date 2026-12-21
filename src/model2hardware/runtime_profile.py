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


def _validate_settings(profile_id: str, settings: Any) -> None:
    if profile_id not in (PROFILE_ID, CONV_PROFILE_ID):
        raise ValueError("runtime baseline identity is not approved")
    expected = CONV_SETTINGS if profile_id == CONV_PROFILE_ID else APPROVED_SETTINGS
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
        return self.profile_id == CONV_PROFILE_ID

    def validate(self) -> None:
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
    _validate_settings(supplied["profile_id"], settings)
    return RuntimeBaseline(
        hashlib.sha256(raw).hexdigest(), tuple(sorted(settings.items())), supplied["profile_id"]
    )
