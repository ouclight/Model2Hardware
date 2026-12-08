"""Development-only C8 source acquisition/verification; never import upstream code."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from model2hardware.cli import _unique_object, json_text, write_output
from model2hardware.kda_producer_sources import TREE_SHA256, check_blob, inventory
from model2hardware.snapshots import RUNTIME_COMMIT, _checked_path, _read_verified

RECEIPT = Path("evals/m2/activation_sources.json")
FILES = (
    "LICENSE",
    "csrc/kimi_k3/attn_res_kernel.cu",
    "vllm/model_executor/layers/vocab_parallel_embedding.py",
    "vllm/model_executor/model_loader/base_loader.py",
    "vllm/model_executor/model_loader/utils.py",
    "vllm/model_executor/layers/quantization/base_config.py",
    "vllm/config/kernel.py",
    "vllm/_custom_ops.py",
    "vllm/utils/torch_utils.py",
    "vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py",
    "vllm/model_executor/kernels/linear/cute_dsl/gemm_rs_ar.py",
)


def run(root: Path, receipt: Path = RECEIPT, *, fetch: bool = False) -> dict[str, Any]:
    runtime, tree = inventory(root)
    _checked_path(receipt)
    previous: dict[str, Any] | None = None
    if receipt.exists():
        with receipt.open("rb") as stream:
            raw = stream.read(128 * 1024 + 1)
        if len(raw) > 128 * 1024:
            raise ValueError("C8 receipt exceeds limit")
        previous = json.loads(raw, object_pairs_hook=_unique_object)
        if (
            not isinstance(previous, dict)
            or previous.get("purpose") != "c8_activation_sources"
            or previous.get("commit") != RUNTIME_COMMIT
            or previous.get("tree_sha256") != TREE_SHA256
            or not isinstance(previous.get("files"), list)
            or any(not isinstance(r, dict) for r in previous["files"])
            or [r.get("path") for r in previous["files"]] != list(FILES)
        ):
            raise ValueError("C8 source receipt identity mismatch")
    elif not fetch:
        raise FileNotFoundError(receipt)
    rows = []
    for i, name in enumerate(FILES):
        row = tree[name]
        if row["mode"] != "100644" or not 0 < row["size"] <= 512 * 1024:
            raise ValueError("C8 source must be a bounded regular Git blob")
        path = _checked_path(runtime / name)
        url = f"https://raw.githubusercontent.com/vllm-project/vllm/{RUNTIME_COMMIT}/{name}"
        if path.exists():
            with path.open("rb") as stream:
                content = stream.read(row["size"] + 1)
        elif fetch:
            request = Request(url, headers={"Accept-Encoding": "identity"})
            with urlopen(request, timeout=30) as response:
                content = response.read(row["size"] + 1)
        else:
            raise FileNotFoundError(path)
        # This pinned CUDA file carries NVIDIA copyright, not an SPDX header.
        # Retain it verbatim; record repository-license basis separately.
        native = name == "csrc/kimi_k3/attn_res_kernel.cu"
        if native and not content.startswith(
            b"/*\n * Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.\n */"
        ):
            raise ValueError("native AttnRes attribution changed; review required")
        digest = check_blob(content, row, "LICENSE" if native else name)
        record = {
            "path": name,
            "url": url,
            "bytes": len(content),
            "sha256": digest,
            "git_blob_sha1": row["sha"],
        }
        if previous is not None:
            recorded = previous["files"][i]
            if type(recorded.get("bytes")) is not int or recorded != record:
                raise ValueError("C8 source receipt hash/metadata mismatch")
        if not path.exists():
            write_output(path, content.decode("utf-8"))
        _read_verified(path, digest, len(content))
        rows.append(record)
    if previous is not None:
        return previous
    report = {
        "purpose": "c8_activation_sources",
        "commit": RUNTIME_COMMIT,
        "tree_sha256": TREE_SHA256,
        "collected_at": datetime.now(UTC).isoformat(),
        "license": "Repository Apache-2.0 LICENSE retained; Python SPDX retained; "
        "attn_res_kernel.cu has NVIDIA copyright and no SPDX, "
        "repository license basis, original attribution retained",
        "scope": "static evidence only; no upstream execution or weight payload",
        "files": rows,
    }
    write_output(receipt, json_text(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-root", type=Path, default=Path("sources"))
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    report = run(args.sources_root, args.receipt, fetch=args.fetch)
    print(f"Verified {len(report['files'])} C8 source files")


if __name__ == "__main__":
    main()
