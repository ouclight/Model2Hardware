"""Accepted M1 KIMI 3 scenario choices, not a model adapter or analysis result."""

import hashlib
import json
from pathlib import Path

from model2hardware.activation_conditions import (
    ACTIVATION_MANIFEST_SHA256,
    verify_activation_conditions,
)
from model2hardware.contracts import Evidence, KnownText, Scenario
from model2hardware.conv_conditions import CASES, CASES_SHA256, case_definitions
from model2hardware.counts_conditions import COUNTS_MANIFEST_SHA256, verify_counts_conditions
from model2hardware.hybrid_conditions import HYBRID_MANIFEST_SHA256, verify_hybrid_conditions
from model2hardware.mla_conditions import MLA_CASES, MLA_CASES_SHA256, verify_mla_conditions
from model2hardware.runtime_profile import (
    ACTIVATION_SCOPE,
    ACTIVATION_SPEC,
    ADDRESS_SPEC,
    CONV_PLAN,
    CONV_SCOPE,
    CONV_SPEC,
    COUNTS_PROFILES,
    COUNTS_SCOPE,
    COUNTS_SPEC,
    HYBRID_PLAN,
    HYBRID_SCOPE,
    HYBRID_SPEC,
    INTEGRATION_SPEC,
    KDA_ANALYSIS_PLAN,
    KDA_INTEGRATION_SCOPE,
    MLA_PLAN,
    MLA_SCOPE,
    MLA_SPEC,
    SEMANTICS_PLAN,
    SEMANTICS_SCOPE,
    SEMANTICS_SPEC,
    WEIGHTS_PLAN,
    WEIGHTS_SCOPE,
    WEIGHTS_SPEC,
    AddressProfile,
    CountsProfile,
    ExpertDownProfile,
    ExpertWorkspaceProfile,
    FFNProfile,
    FusionProfile,
    KDAProjectionProfile,
    KDARecurrenceProfile,
    MergeProfile,
    MLAAttentionProfile,
    MLABMMProfile,
    MLALinearProfile,
    ProjectionProfile,
    RuntimeBaseline,
    load_runtime_baseline,
)
from model2hardware.semantics_conditions import (
    SEMANTICS_MANIFEST,
    SEMANTICS_MANIFEST_SHA256,
    verify_semantics_conditions,
)
from model2hardware.source_ids import MODEL_COMMIT as MODEL_COMMIT
from model2hardware.source_ids import MODEL_REPOSITORY as MODEL_REPOSITORY
from model2hardware.source_ids import RUNTIME_COMMIT
from model2hardware.weight_conditions import (
    WEIGHTS_MANIFEST,
    WEIGHTS_MANIFEST_SHA256,
    verify_weight_conditions,
)

CONFIG_SHA256 = "9710e121a58d03ac92c8d6da287a19541994319afbbe6d6202af001ffd379213"
ANALYSIS_PLAN = "kimi3.decode.vllm_0_34_0.latent_mla"
DEFAULT_HISTORY_TOKENS = 4096
CONFIG_RELATIVE_PATH = Path("models") / MODEL_REPOSITORY / MODEL_COMMIT / "config.json"
CONFIG_URL = f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_COMMIT}/config.json"


def _read_fixed_text_limit(sources_root: Path) -> int:
    # Only read the pinned public config, never import upstream Python or load weights.
    with (sources_root / CONFIG_RELATIVE_PATH).open("rb") as stream:
        content = stream.read(64 * 1024 + 1)
    if hashlib.sha256(content).hexdigest() != CONFIG_SHA256:
        raise ValueError("KIMI 3 config does not match the approved snapshot hash")
    config: object = json.loads(content)
    if not isinstance(config, dict) or not isinstance(config.get("text_config"), dict):
        raise ValueError("KIMI 3 text_config is missing")
    limit: object = config["text_config"].get("max_position_embeddings")
    if type(limit) is not int or limit <= 0:
        raise ValueError("KIMI 3 text length limit must be a positive integer")
    return limit


def make_kimi3_decode_scenario(
    *,
    sources_root: Path,
    target_tokens_per_second: float,
    history_tokens: int = DEFAULT_HISTORY_TOKENS,
    runtime_profile_path: Path | None = None,
) -> Scenario:
    """Build the selected scenario; rate is required and unresolved formats stay unknown."""
    profile = (
        load_runtime_baseline(runtime_profile_path) if runtime_profile_path is not None else None
    )
    return _make_kimi3_decode_scenario(
        sources_root=sources_root,
        target_tokens_per_second=target_tokens_per_second,
        history_tokens=history_tokens,
        runtime_profile=profile,
    )


def _make_kimi3_decode_scenario(
    *,
    sources_root: Path,
    target_tokens_per_second: float,
    history_tokens: int = DEFAULT_HISTORY_TOKENS,
    runtime_profile: RuntimeBaseline | None = None,
) -> Scenario:
    """Internal path sharing one already verified profile with the builder."""
    max_sequence_tokens = _read_fixed_text_limit(sources_root)
    unknown_formats = {
        name: KnownText(value=None, reason=reason)
        for name, reason in {
            "mla_cache_dtype": "待 M2 按选定 vLLM 路径核验，不从 checkpoint dtype 推定。",
            "kda_state_dtype": "尚未指定状态格式；auto 与显式 BF16 不可视为同一配置。",
            "compute_dtype": "需逐算子核验，不能以模型全局 dtype 代替。",
            "accumulation_dtype": "需逐算子核验，不统一假定 FP32 或 BF16。",
            "quantization_materialization": "待核验量化展开、布局及物化条件。",
            "parallelism": "尚未指定运行时并行参数，不给出确定 collective。",
        }.items()
    }
    scenario = Scenario(
        id="kimi3.decode.baseline",
        phase="decode",
        batch_size=1,
        history_tokens=history_tokens,
        current_tokens=1,
        max_sequence_tokens=max_sequence_tokens,
        target_tokens_per_second=target_tokens_per_second,
        token_rate_scope="single_request_all_generated_tokens",
        output_boundary="greedy_argmax",
        analysis_plan=ANALYSIS_PLAN,
        formats_and_conditions={
            "mla_cache_representation": KnownText(value="latent_kv", reason=None),
            **unknown_formats,
        },
        evidence=[
            Evidence(
                status="fact",
                reference=CONFIG_URL,
                explanation=(
                    "max_sequence_tokens 读取 text_config.max_position_embeddings；"
                    f"本次读取已核对配置 SHA-256={CONFIG_SHA256}。"
                ),
                assumptions=[],
            ),
            Evidence(
                status="conditional",
                reference="docs/M1_ANALYSIS_SPEC.md#2-已采纳的设计决策",
                explanation="用户已采纳 M1-D01～D06；本对象只配置场景，不表示已执行模型。",
                assumptions=[
                    "单请求、每步一个 token；历史长度不含当前 token。",
                    "采用 vLLM v0.34.0 的潜在空间 MLA 计算与缓存表示，二者配套。",
                    "输出边界包含 logits、greedy/argmax 和更新后的状态。",
                    "无投机解码，不包括分词、文本解码、网络服务和排队。",
                ],
            ),
        ],
    )
    if runtime_profile is not None:
        _apply_profile(scenario, runtime_profile)
        if runtime_profile.is_mla:
            cases = verify_mla_conditions(sources_root)
            scenario.analysis_plan = MLA_PLAN
            for key, value in {
                "mla_case_manifest_sha256": MLA_CASES_SHA256,
                "mla_slot_dtype": cases["mla_slot_dtype"],
            }.items():
                scenario.formats_and_conditions[key] = KnownText(value=value, reason=None)
            scenario.evidence.append(
                Evidence(
                    status="conditional",
                    reference=MLA_SPEC,
                    explanation=(
                        "F03-C3 有效 KV、Triton MLA 调用边界、共享 kv_b 与吸收投影。寻址见 F06。"
                        if runtime_profile.is_hybrid
                        else MLA_SCOPE
                    ),
                    assumptions=[
                        f"{MLA_CASES} SHA-256={MLA_CASES_SHA256}",
                        *cases["conditions"],
                    ],
                )
            )
        if runtime_profile.is_semantics:
            semantics = verify_semantics_conditions(sources_root)
            scenario.analysis_plan = SEMANTICS_PLAN
            scenario.formats_and_conditions["semantics_manifest_sha256"] = KnownText(
                value=SEMANTICS_MANIFEST_SHA256, reason=None
            )
            scenario.evidence.append(
                Evidence(
                    status="conditional",
                    reference=SEMANTICS_SPEC,
                    explanation=SEMANTICS_SCOPE,
                    assumptions=[
                        f"{SEMANTICS_MANIFEST} SHA-256={SEMANTICS_MANIFEST_SHA256}",
                        f"Triton reference commit={semantics['triton_reference_commit']}",
                        *semantics["conditions"],
                    ],
                )
            )
        if runtime_profile.is_weights:
            weights = verify_weight_conditions(sources_root)
            scenario.analysis_plan = WEIGHTS_PLAN
            scenario.formats_and_conditions["weight_manifest_sha256"] = KnownText(
                value=WEIGHTS_MANIFEST_SHA256, reason=None
            )
            scenario.evidence.append(
                Evidence(
                    status="conditional",
                    reference=WEIGHTS_SPEC,
                    explanation=WEIGHTS_SCOPE,
                    assumptions=[
                        f"{WEIGHTS_MANIFEST} SHA-256={WEIGHTS_MANIFEST_SHA256}",
                        *weights["conditions"],
                    ],
                )
            )
        if runtime_profile.is_hybrid:
            assumptions = verify_hybrid_conditions(sources_root)
            scenario.analysis_plan = HYBRID_PLAN
            scenario.formats_and_conditions["hybrid_manifest_sha256"] = KnownText(
                value=HYBRID_MANIFEST_SHA256, reason=None
            )
            scenario.evidence.append(
                Evidence(
                    status="conditional",
                    reference=HYBRID_SPEC,
                    explanation=HYBRID_SCOPE,
                    assumptions=assumptions,
                )
            )
        activation = runtime_profile.activation
        if activation is not None:
            scenario.analysis_plan = activation.plan
            scenario.formats_and_conditions["activation_access_manifest_sha256"] = KnownText(
                value=ACTIVATION_MANIFEST_SHA256, reason=None
            )
            scenario.evidence.append(
                Evidence(
                    status="conditional",
                    reference=ACTIVATION_SPEC,
                    explanation=ACTIVATION_SCOPE,
                    assumptions=[
                        f"MLA sigmoid = {activation.mode}",
                        *verify_activation_conditions(sources_root),
                    ],
                )
            )
            if isinstance(activation, CountsProfile):
                parent = activation
                if isinstance(activation, AddressProfile):
                    parent = COUNTS_PROFILES[f"kimi3.decode.unsharded.counts_{activation.mode}.v8"]
                    path = Path(f"evals/m2/kimi3_runtime_counts_{activation.mode}.json")
                    if load_runtime_baseline(path).activation != parent:
                        raise ValueError("unexpected v8 parent")
                scenario.formats_and_conditions["counts_manifest_sha256"] = KnownText(
                    value=COUNTS_MANIFEST_SHA256, reason=None
                )
                scenario.evidence.append(
                    Evidence(
                        status="conditional",
                        reference=COUNTS_SPEC,
                        explanation=COUNTS_SCOPE
                        if parent == activation
                        else "沿用 F08 专家格式、Top-K 和 MLA 同型透传计数。",
                        assumptions=verify_counts_conditions(sources_root, parent),
                    )
                )
                if isinstance(activation, AddressProfile):
                    scenario.evidence.append(
                        Evidence(
                            status="conditional",
                            reference=ADDRESS_SPEC,
                            explanation="有效槽位与分页 KV 逻辑寻址，完整访存及峰值未知。",
                            assumptions=[
                                f"{parent.profile_id} SHA-256={parent.digest}",
                                "单真实行 CP=1，有效槽位，无滑窗、共享、拆块或投机。",
                            ],
                        )
                    )

                if isinstance(activation, MergeProfile):
                    from model2hardware.merge_storage import merge_evidence

                    scenario.evidence.append(merge_evidence(sources_root, activation))
                if isinstance(activation, ProjectionProfile):
                    from model2hardware.projection_storage import projection_evidence

                    scenario.evidence.append(projection_evidence(sources_root, activation))
                if isinstance(activation, FFNProfile):
                    from model2hardware.ffn_storage import ffn_evidence

                    scenario.evidence.append(ffn_evidence(sources_root, activation))
                if isinstance(activation, KDAProjectionProfile):
                    from model2hardware.kda_projection_storage import kda_projection_evidence

                    scenario.evidence.append(kda_projection_evidence(activation))
                if isinstance(activation, ExpertWorkspaceProfile):
                    from model2hardware.expert_workspace import expert_workspace_evidence

                    scenario.evidence.append(expert_workspace_evidence(sources_root, activation))
                if isinstance(activation, MLALinearProfile):
                    from model2hardware.mla_linear_storage import mla_linear_evidence

                    scenario.evidence.append(mla_linear_evidence(sources_root, activation))
                if isinstance(activation, MLABMMProfile):
                    from model2hardware.mla_bmm_storage import mla_bmm_evidence

                    scenario.evidence.append(mla_bmm_evidence(sources_root, activation))
                if isinstance(activation, MLAAttentionProfile):
                    from model2hardware.mla_attention_storage import mla_attention_evidence

                    scenario.evidence.append(mla_attention_evidence(sources_root, activation))
                if isinstance(activation, KDARecurrenceProfile):
                    from model2hardware.kda_recurrence_storage import kda_recurrence_evidence

                    scenario.evidence.append(kda_recurrence_evidence(sources_root, activation))
                if isinstance(activation, ExpertDownProfile):
                    from model2hardware.expert_down_storage import expert_down_evidence

                    scenario.evidence.append(expert_down_evidence(sources_root, activation))
                if isinstance(activation, FusionProfile):
                    from model2hardware.fusion_storage import fusion_evidence

                    scenario.evidence.append(fusion_evidence(sources_root, activation))

    return scenario


def _apply_profile(scenario: Scenario, profile: RuntimeBaseline) -> None:
    """Normalize only selected conditions, never infer tensor/storage precision."""
    profile.validate()
    renames = {
        "mamba_cache_dtype": "kda_conv_state_dtype",
        "mamba_ssm_cache_dtype": "kda_recurrent_state_dtype",
        "VLLM_SSM_CONV_STATE_LAYOUT": "kda_conv_state_layout",
        "cache_dtype": "mla_cache_dtype",
    }
    unknowns = {
        "mla_attention_backend": "Q01: MLA backend 的适用路径尚未核验。",
        "moe_backend": "Q02: MoE backend 的适用路径尚未核验。",
        "cache_block_size": "Q03: cache block size 尚未核验。",
        "state_pool_slots": "Q03: 完整状态池槽数尚未核验。",
        "state_index_dtype": "Q03: 状态索引的存储格式尚未核验。",
    }
    for name, value in profile.settings:
        key = renames.get(name, name)
        if name == "speculative_config":
            normalized = KnownText(value="disabled", reason=None)
        elif value is None:
            normalized = KnownText(value=None, reason=unknowns[name])
        else:
            text = str(value).lower() if isinstance(value, bool) else str(value)
            normalized = KnownText(value=text, reason=None)
        scenario.formats_and_conditions[key] = normalized
    for name, value in {
        "runtime_profile": profile.profile_id,
        "runtime_profile_sha256": profile.sha256,
        "runtime_profile_model_commit": MODEL_COMMIT,
        "runtime_profile_runtime_commit": RUNTIME_COMMIT,
        "kda_state_slot_policy": "valid_positive_active_slot",
        "parallelism": "TP=PP=DP=DCP=PCP=1;EP=SP=false",
    }.items():
        scenario.formats_and_conditions[name] = KnownText(value=value, reason=None)
    scenario.formats_and_conditions["kda_state_dtype"] = KnownText(
        value=None,
        reason=(
            "卷积状态与递推状态采用不同格式；"
            "分别查看 kda_conv_state_dtype 和 kda_recurrent_state_dtype。"
        ),
    )
    if profile.is_conv:
        cases = case_definitions()
        scenario.analysis_plan = CONV_PLAN
        scenario.formats_and_conditions["case_manifest_sha256"] = KnownText(
            value=CASES_SHA256, reason=None
        )
        scenario.evidence.append(
            Evidence(
                status="conditional",
                reference=CONV_SPEC,
                explanation=f"{CONV_SCOPE} profile={profile.profile_id} SHA-256={profile.sha256}",
                assumptions=[
                    f"{CASES} SHA-256={CASES_SHA256}",
                    f"PyTorch {cases['torch_version']} commit={cases['torch_commit']}",
                    *cases["activation_conditions"],
                    *cases["index_conditions"],
                ],
            )
        )
        return
    scenario.analysis_plan = KDA_ANALYSIS_PLAN
    scenario.evidence.append(
        Evidence(
            status="conditional",
            reference=INTEGRATION_SPEC + "#profile-输入与场景条件",
            explanation=f"显式采纳 R01～R13；profile={profile.profile_id}；"
            f"SHA-256={profile.sha256}。",
            assumptions=[
                f"固定模型 commit={MODEL_COMMIT}；vLLM v0.34.0 commit={RUNTIME_COMMIT}。",
                "单请求单步非投机 Decode、TP=1、有效正状态槽；不是完整部署配置。",
                KDA_INTEGRATION_SCOPE,
            ],
        )
    )
