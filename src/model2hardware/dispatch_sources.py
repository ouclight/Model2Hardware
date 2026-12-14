"""C14 fixed supplemental sources; static evidence only, never execute upstream."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from model2hardware.cli import _unique_object, json_text, write_output
from model2hardware.kda_producer_sources import TREE_SHA256, check_blob, inventory
from model2hardware.snapshots import RUNTIME_COMMIT, _checked_path, _read_verified

RECEIPT = Path("evals/m2/dispatch_sources.json")
FILES = (
    "LICENSE",
    "vllm/platforms/cuda.py",
    "vllm/kernels/__init__.py",
    "vllm/model_executor/hw_agnostic/layers/layernorm.py",
    "vllm/kernels/vllm_c.py",
    "vllm/kernels/oink_ops.py",
    "vllm/v1/worker/gpu_worker.py",
    "vllm/config/__init__.py",
    "vllm/config/vllm.py",
    "vllm/model_executor/layers/fused_moe/oracle/base.py",
    "vllm/v1/worker/worker_base.py",
    "vllm/platforms/interface.py",
)


def run(root: Path, receipt: Path = RECEIPT, *, fetch: bool = False) -> dict[str, Any]:
    runtime, tree = inventory(root)
    _checked_path(receipt)
    previous: dict[str, Any] | None = None
    if receipt.exists():
        with receipt.open("rb") as stream:
            raw = stream.read(128 * 1024 + 1)
        if len(raw) > 128 * 1024:
            raise ValueError("C14 receipt exceeds limit")
        previous = json.loads(raw, object_pairs_hook=_unique_object)
        if (
            not isinstance(previous, dict)
            or previous.get("purpose") != "c14_dispatch_sources"
            or previous.get("commit") != RUNTIME_COMMIT
            or previous.get("tree_sha256") != TREE_SHA256
            or not isinstance(previous.get("files"), list)
            or any(not isinstance(r, dict) for r in previous["files"])
            or [r.get("path") for r in previous["files"]] != list(FILES)
        ):
            raise ValueError("C14 receipt identity mismatch")
    elif not fetch:
        raise FileNotFoundError(receipt)
    rows = []
    for i, name in enumerate(FILES):
        row = tree[name]
        if row["mode"] != "100644" or not 0 < row["size"] <= 512 * 1024:
            raise ValueError("C14 source must be a bounded regular Git blob")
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
        record = {
            "path": name,
            "url": url,
            "bytes": len(content),
            "sha256": check_blob(content, row, name),
            "git_blob_sha1": row["sha"],
        }
        if previous is not None:
            old = previous["files"][i]
            if type(old.get("bytes")) is not int or old != record:
                raise ValueError("C14 receipt hash/metadata mismatch")
        if not path.exists():
            write_output(path, content.decode("utf-8"))
        _read_verified(path, record["sha256"], len(content))
        rows.append(record)
    if previous is not None:
        return previous
    result = {
        "purpose": "c14_dispatch_sources",
        "commit": RUNTIME_COMMIT,
        "tree_sha256": TREE_SHA256,
        "collected_at": datetime.now(UTC).isoformat(),
        "license": "Apache-2.0; original SPDX and LICENSE retained",
        "scope": "static evidence only; no upstream execution or weight payload",
        "files": rows,
    }
    write_output(receipt, json_text(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-root", type=Path, default=Path("sources"))
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    result = run(args.sources_root, args.receipt, fetch=args.fetch)
    print(f"Verified {len(result['files'])} C14 source files")


if __name__ == "__main__":
    main()
