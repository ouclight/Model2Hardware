"""Accepted M1 KIMI 3 scenario choices, not a model adapter or analysis result."""

import hashlib
import json
from pathlib import Path

from model2hardware.contracts import Evidence, KnownText, Scenario

MODEL_REPOSITORY = "moonshotai/Kimi-K3"
MODEL_COMMIT = "c7945ea0e737dcaddd22c68ddb7639b1407c081c"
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
) -> Scenario:
    """Build the selected scenario; rate is required and unresolved formats stay unknown."""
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
    return Scenario(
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
