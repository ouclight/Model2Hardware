"""Pinned F01 CUDA plan and dependency declarations; no upstream execution."""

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


def _verify(
    root: Path, files: tuple[str, ...], receipt: Path, date: str, fetch: bool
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
        if name.endswith(".py") and b"SPDX-License-Identifier: Apache-2.0" not in raw:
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
        "purpose": "f01_" + receipt.stem,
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
    parser.add_argument("--lowering", action="store_true")
    args = parser.parse_args()
    print(json_text((lowering_sources if args.lowering else run)(fetch=args.fetch)))


if __name__ == "__main__":
    main()
