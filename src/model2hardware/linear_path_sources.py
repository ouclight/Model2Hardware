"""Pinned F01/F03/F04/F05/F06 implementation evidence. Never execute upstream code."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from model2hardware.cli import json_text, write_output
from model2hardware.kda_producer_sources import TREE_SHA256, inventory
from model2hardware.snapshots import RUNTIME_COMMIT, _checked_path, _read_verified

RECEIPT = Path("evals/m2/linear_path_sources.json")
FILES = (
    "LICENSE",
    "requirements/cuda.txt",
    "requirements/common.txt",
    "vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py",
)


def run(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    return _verify(root, FILES, RECEIPT, "2026-12-14", fetch)


def lowering_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    files = (
        "LICENSE",
        "vllm/compilation/passes/ir/lowering_pass.py",
        "vllm/compilation/passes/pass_manager.py",
    )
    return _verify(root, files, Path("evals/m2/lowering_sources.json"), "2026-12-21", fetch)


def mla_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    """F03-A: pinned selector, dense candidates and absorbed-weight helper."""
    files = (
        "LICENSE",
        "vllm/v1/attention/selector.py",
        "vllm/v1/attention/backend.py",
        "vllm/v1/attention/backends/registry.py",
        "vllm/v1/attention/backends/mla/flashinfer_mla.py",
        "vllm/v1/attention/backends/mla/triton_mla.py",
        "vllm/model_executor/layers/attention/mla_attention.py",
    )
    return _verify(root, files, Path("evals/m2/mla_sources.json"), "2026-12-22", fetch, stage="f03")


def mla_memory_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    """F03-B pinned cache, split-KV, workspace and parameter implementations."""
    files = (
        "LICENSE",
        "csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu",
        "vllm/model_executor/layers/quantization/utils/quant_utils.py",
        "vllm/v1/attention/ops/triton_decode_attention.py",
        "vllm/v1/kv_cache_interface.py",
        "vllm/v1/worker/workspace.py",
        "vllm/v1/core/kv_cache_utils.py",
    )
    return _verify(
        root, files, Path("evals/m2/mla_memory_sources.json"), "2026-12-22", fetch, stage="f03"
    )


# These pinned blobs have no per-file SPDX. Retain the repository LICENSE.
MARLIN_NATIVE = (
    "csrc/quantization/marlin/gptq_marlin_repack.cu",
    "csrc/quantization/marlin/marlin.cuh",
)


def expert_layout_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    layers = "vllm/model_executor/layers/"
    files = (
        "LICENSE",
        layers + "quantization/utils/marlin_utils_fp4.py",
        layers + "quantization/utils/marlin_utils.py",
        layers + "fused_moe/routed_experts.py",
    )
    return _verify(
        root, files, Path("evals/m2/expert_layout_sources.json"), "2026-12-23", fetch, stage="f05"
    )


def ordinary_layout_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    files = ("LICENSE", "vllm/model_executor/layers/fused_moe/router/gate_linear.py")
    return _verify(
        root, files, Path("evals/m2/ordinary_layout_sources.json"), "2026-12-23", fetch, stage="f05"
    )


def expert_padding_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    moe = "vllm/model_executor/layers/fused_moe/"
    return _verify(
        root,
        ("LICENSE", moe + "fused_moe_method_base.py", moe + "all2all_utils.py"),
        Path("evals/m2/expert_padding_sources.json"),
        "2026-12-23",
        fetch,
        stage="f05",
    )


def marlin_native_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    return _verify(
        root,
        ("LICENSE", *MARLIN_NATIVE),
        Path("evals/m2/marlin_native_sources.json"),
        "2026-12-23",
        fetch,
        stage="f05_native",
    )


def gated_norm_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    fla = "vllm/third_party/flash_linear_attention/"
    return _verify(
        root,
        ("LICENSE", fla + "LICENSE", fla + "ops/kda.py"),
        Path("evals/m2/gated_norm_sources.json"),
        "2026-12-23",
        fetch,
        stage="f04",
    )


def routing_kernel_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    moe = "vllm/model_executor/layers/fused_moe/"
    files = (
        "LICENSE",
        "vllm/envs.py",
        "vllm/models/kimi_k3/nvidia/model.py",
        moe + "layer.py",
        moe + "runner/moe_runner.py",
        moe + "router/router_factory.py",
        moe + "router/base_router.py",
        moe + "router/grouped_topk_router.py",
        "vllm/_custom_ops.py",
        "csrc/moe/grouped_topk_kernels.cu",
        "csrc/moe/moeTopKFuncs.cuh",
    )
    return _verify(
        root, files, Path("evals/m2/routing_kernel_sources.json"), "2026-12-23", fetch, stage="f04b"
    )


def output_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    files = (
        "LICENSE",
        "vllm/model_executor/layers/logits_processor.py",
        "vllm/v1/worker/gpu/sample/sampler.py",
        "vllm/v1/worker/gpu/sample/gumbel.py",
        "vllm/v1/worker/gpu/sample/states.py",
        "vllm/v1/worker/gpu/model_states/interface.py",
        "vllm/v1/sample/ops/topk_topp_sampler.py",
        "vllm/sampling_params.py",
        "vllm/models/kimi_k3/nvidia/model.py",
        "vllm/models/kimi_k3/nvidia/model_state.py",
        "vllm/models/kimi_k3/nvidia/low_latency_gemm.py",
        "vllm/v1/worker/gpu/model_runner.py",
        "vllm/v1/worker/gpu/model_states/__init__.py",
        "vllm/v1/worker/gpu/model_states/default.py",
        "vllm/v1/worker/gpu/model_states/mamba_hybrid.py",
        "vllm/model_executor/layers/vocab_parallel_embedding.py",
        "vllm/config/model.py",
        "vllm/model_executor/layers/layernorm.py",
        "vllm/ir/ops/layernorm.py",
        "vllm/model_executor/layers/quantization/mxfp4.py",
    )
    return _verify(
        root, files, Path("evals/m2/output_sources.json"), "2026-12-23", fetch, stage="f04c"
    )


def output_dependencies(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    """The receipt pins the allowed URLs, paths and sizes before any network access."""
    receipt = json.loads(
        _read_verified(
            Path("evals/m2/output_dependencies.json"),
            "3d74d7562475532d9b1ac6df18f0c8e76f89c290630ae41b0cccb995fd0d352c",
            8192,
        )
    )
    for row in receipt["files"]:
        path = _checked_path(root / row["path"])
        size = row["bytes"]
        if fetch and not path.exists():
            with urlopen(row["url"], timeout=30) as response:
                data = response.read(size + 1)
            if len(data) != size or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Unexpected output dependency")
            write_output(path, data.decode())
        _read_verified(path, row["sha256"], size)
    return dict(receipt)


def hybrid_pool_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    """F06-B: platform alignment, KDA/MLA specs, grouping and device pool."""
    files = (
        "LICENSE",
        "vllm/model_executor/layers/mamba/gdn/base.py",
        "vllm/model_executor/layers/mamba/abstract.py",
        "vllm/v1/core/block_pool.py",
        "vllm/v1/core/kv_cache_config_builder.py",
        "vllm/v1/core/kv_cache_planning.py",
        "vllm/v1/kv_cache_layout.py",
        "vllm/v1/core/kv_cache_coordinator.py",
        "vllm/v1/core/single_type_kv_cache_manager.py",
        "vllm/config/vllm.py",
        "vllm/config/model.py",
        "vllm/model_executor/models/config.py",
        "vllm/platforms/interface.py",
        "vllm/models/kimi_k3/nvidia/model.py",
        "vllm/models/kimi_k3/nvidia/kda.py",
        "vllm/model_executor/layers/mamba/mamba_utils.py",
        "vllm/model_executor/layers/attention/mla_attention.py",
        "vllm/v1/kv_cache_interface.py",
        "vllm/v1/core/kv_cache_utils.py",
        "vllm/v1/attention/backends/mla/triton_mla.py",
        "vllm/v1/attention/backend.py",
    )
    return _verify(
        root, files, Path("evals/m2/hybrid_pool_sources.json"), "2026-12-23", fetch, stage="f06"
    )


def addressing_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    """F06-C: active-row metadata producers and KDA/MLA consumers."""
    files = (
        "LICENSE",
        "vllm/v1/worker/gpu/input_batch.py",
        "vllm/v1/worker/utils.py",
        "vllm/v1/attention/backends/utils.py",
        "vllm/v1/worker/gpu/states.py",
        "vllm/v1/worker/gpu/attn_utils.py",
        "vllm/v1/worker/gpu/model_runner.py",
        "vllm/v1/worker/gpu/block_table.py",
        "vllm/v1/worker/gpu/model_states/mamba_hybrid.py",
        "vllm/v1/worker/gpu/model_states/__init__.py",
        "vllm/v1/worker/gpu/buffer_utils.py",
        "vllm/v1/attention/backends/gdn_attn.py",
        "vllm/v1/attention/ops/triton_decode_attention.py",
        "vllm/model_executor/layers/mamba/ops/causal_conv1d.py",
        "vllm/models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py",
        "csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu",
    )
    return _verify(
        root, files, Path("evals/m2/addressing_sources.json"), "2026-12-23", fetch, stage="f06"
    )


def mla_activation_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    ops = "vllm/models/common/ops/"
    files = ("LICENSE", ops + "__init__.py", ops + "fused_qk_rmsnorm.py")
    return _verify(
        root, files, Path("evals/m2/mla_activation_sources.json"), "2026-12-24", fetch, stage="f07"
    )


EXPERT_COMPUTE = (
    "CMakeLists.txt",
    "csrc/moe/marlin_moe_wna16/kernel.h",
    "csrc/moe/marlin_moe_wna16/marlin_template.h",
    "csrc/moe/marlin_moe_wna16/ops.cu",
    "csrc/quantization/marlin/dequant.h",
    "csrc/quantization/marlin/generate_kernels.py",
    "csrc/quantization/marlin/marlin_dtypes.cuh",
    "csrc/quantization/marlin/marlin_mma.h",
)


def expert_compute_sources(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    return _verify(
        root,
        ("LICENSE", *EXPERT_COMPUTE),
        Path("evals/m2/expert_compute_sources.json"),
        "2026-12-24",
        fetch,
        stage="f08_native",
    )


def _verify(
    root: Path, files: tuple[str, ...], receipt: Path, date: str, fetch: bool, *, stage: str = "f01"
) -> dict[str, Any]:
    runtime, tree = inventory(root)
    records = []
    for name in files:
        row = tree[name]
        if row["mode"] != "100644" or not 0 < row["size"] < 512 * 1024:
            raise ValueError("Invalid bounded source")
        path = _checked_path(runtime / name)
        url = f"https://raw.githubusercontent.com/vllm-project/vllm/{RUNTIME_COMMIT}/{name}"
        if path.exists():
            with path.open("rb") as stream:
                raw = stream.read(row["size"] + 1)
        elif fetch:
            with urlopen(url, timeout=30) as response:
                raw = response.read(row["size"] + 1)
        else:
            raise FileNotFoundError(path)
        blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
        if len(raw) != row["size"] or hashlib.sha1(blob).hexdigest() != row["sha"]:
            raise ValueError("Source does not match pinned blob")
        if (
            name.endswith((".py", ".cu", ".cuh"))
            and b"SPDX-License-Identifier: Apache-2.0" not in raw
            and not (
                stage == "f05_native"
                and files == ("LICENSE", *MARLIN_NATIVE)
                and name in MARLIN_NATIVE
            )
            and not (
                stage == "f08_native"
                and files == ("LICENSE", *EXPERT_COMPUTE)
                and name
                in (
                    "csrc/moe/marlin_moe_wna16/ops.cu",
                    "csrc/quantization/marlin/marlin_dtypes.cuh",
                )
            )
        ):
            raise ValueError("Missing source license")
        digest = hashlib.sha256(raw).hexdigest()
        records.append(
            {
                "path": name,
                "url": url,
                "bytes": len(raw),
                "sha256": digest,
                "git_blob_sha1": row["sha"],
            }
        )
        if not path.exists():
            write_output(path, raw.decode("utf-8"))
        _read_verified(path, digest, len(raw))
    result = {
        "collected_on": date,
        "purpose": f"{stage}_{receipt.stem}",
        "commit": RUNTIME_COMMIT,
        "tree_sha256": TREE_SHA256,
        "license": (
            "Apache-2.0 with bundled flash-linear-attention MIT notice"
            if stage == "f04"
            else "Apache-2.0"
            if stage in ("f04b", "f04c", "f05", "f05_native", "f06", "f07", "f08_native")
            else "Apache-2.0; repository LICENSE covers dependency declarations"
        ),
        "files": records,
    }
    _checked_path(receipt)
    if receipt.exists():
        if json.loads(receipt.read_text()) != result:
            raise ValueError("Receipt differs from pinned sources")
    elif fetch:
        write_output(receipt, json_text(result))
    else:
        raise FileNotFoundError(receipt)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--lowering", action="store_true")
    group.add_argument("--mla", action="store_true")
    group.add_argument("--expert-compute", action="store_true")
    group.add_argument("--mla-activation", action="store_true")
    group.add_argument("--mla-memory", action="store_true")
    group.add_argument("--gated-norm", action="store_true")
    group.add_argument("--routing-kernel", action="store_true")
    group.add_argument("--output-chain", action="store_true")
    group.add_argument("--expert-layout", action="store_true")
    group.add_argument("--ordinary-layout", action="store_true")
    group.add_argument("--hybrid-pool", action="store_true")
    group.add_argument("--addressing", action="store_true")
    args = parser.parse_args()
    verify = mla_sources if args.mla else lowering_sources if args.lowering else run
    if args.addressing:
        verify = addressing_sources
    if args.hybrid_pool:
        verify = hybrid_pool_sources
    if args.ordinary_layout:
        verify = ordinary_layout_sources
    if args.expert_layout:
        verify = expert_layout_sources
        marlin_native_sources(fetch=args.fetch)
        expert_padding_sources(fetch=args.fetch)
    if args.expert_compute:
        verify = expert_compute_sources
    if args.mla_activation:
        verify = mla_activation_sources
    if args.mla_memory:
        verify = mla_memory_sources
    if args.gated_norm:
        verify = gated_norm_sources
    if args.routing_kernel:
        verify = routing_kernel_sources
    if args.output_chain:
        verify = output_sources
        output_dependencies(fetch=args.fetch)
    print(json_text(verify(fetch=args.fetch)))


if __name__ == "__main__":
    main()
