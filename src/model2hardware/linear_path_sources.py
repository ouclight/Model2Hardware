"""Pinned F01/F03 implementation evidence. Never execute upstream code."""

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
        if name.endswith((".py", ".cu")) and b"SPDX-License-Identifier: Apache-2.0" not in raw:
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
        "license": "Apache-2.0; repository LICENSE covers dependency declarations",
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
    group.add_argument("--mla-memory", action="store_true")
    args = parser.parse_args()
    verify = mla_sources if args.mla else lowering_sources if args.lowering else run
    if args.mla_memory:
        verify = mla_memory_sources
    print(json_text(verify(fetch=args.fetch)))


if __name__ == "__main__":
    main()
