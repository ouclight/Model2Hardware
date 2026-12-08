"""Development-only supplemental vLLM evidence inventory; never execute upstream code."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from model2hardware.cli import _unique_object, json_text, write_output
from model2hardware.snapshots import RUNTIME_COMMIT, _checked_path, _read_verified

TREE_SHA256 = "385d4d7a55e83fc13be277dcb8e9716d44814cb6a8313e4bf4c29d60aa9de9ad"
RECEIPT = Path("evals/m2/kda_producer_sources.json")
FILES = (
    "LICENSE",
    "vllm/model_executor/layers/linear.py",
    "vllm/model_executor/layers/utils.py",
    "vllm/model_executor/layers/quantization/__init__.py",
    "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py",
    "vllm/model_executor/layers/quantization/compressed_tensors/utils.py",
    "vllm/v1/attention/backends/gdn_attn.py",
    "vllm/v1/worker/gpu/block_table.py",
    "vllm/v1/worker/gpu/buffer_utils.py",
    "vllm/v1/worker/gpu/attn_utils.py",
    "vllm/v1/worker/gpu/model_runner.py",
    "vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py",
    "vllm/model_executor/layers/quantization/utils/config_utils.py",
    "vllm/model_executor/layers/quantization/compressed_tensors/transform/linear.py",
    "vllm/model_executor/determinism/batch_invariant.py",
    "vllm/utils/flashinfer.py",
    "vllm/v1/worker/gpu/model_states/__init__.py",
    "vllm/v1/worker/gpu/model_states/default.py",
    "vllm/v1/worker/gpu/model_states/mamba_hybrid.py",
)


def inventory(sources_root: Path) -> tuple[Path, dict[str, Any]]:
    root = sources_root / "runtimes" / "vllm" / RUNTIME_COMMIT
    tree = json.loads(_read_verified(root / "metadata/git-tree.json", TREE_SHA256, 4 * 1024**2))
    if tree["sha"] != RUNTIME_COMMIT or tree["truncated"]:
        raise ValueError("producer inventory requires the complete pinned Git tree")
    records = {r["path"]: r for r in tree["tree"] if r["type"] == "blob"}
    for name in FILES:
        row = records.get(name)
        if row is None or row["mode"] != "100644" or not 0 < row["size"] <= 512 * 1024:
            raise ValueError("producer source is not a bounded ordinary file in pinned tree")
    return root, records


def check_blob(raw: bytes, row: dict[str, Any], name: str) -> str:
    blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
    if len(raw) != row["size"] or hashlib.sha1(blob).hexdigest() != row["sha"]:
        raise ValueError("producer source differs from pinned Git blob: " + name)
    if name != "LICENSE" and b"SPDX-License-Identifier: Apache-2.0" not in raw[:256]:
        raise ValueError("producer source requires separate license review: " + name)
    return hashlib.sha256(raw).hexdigest()


def collect(sources_root: Path, receipt: Path) -> dict[str, Any]:
    """Only the allowlist may be fetched; existing different bytes are never replaced."""
    _checked_path(receipt)
    root, tree = inventory(sources_root)
    previous = read_receipt(receipt, tree) if receipt.exists() else None
    records = []
    for name in FILES:
        path = _checked_path(root / name)
        row = tree[name]
        url = f"https://raw.githubusercontent.com/vllm-project/vllm/{RUNTIME_COMMIT}/{name}"
        if path.exists():
            with path.open("rb") as stream:
                raw = stream.read(row["size"] + 1)
        else:
            req = Request(
                url, headers={"User-Agent": "Model2Hardware-C7/1", "Accept-Encoding": "identity"}
            )
            with urlopen(req, timeout=30) as response:
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != row["size"]:
                    raise ValueError("unexpected producer source response size")
                raw = response.read(row["size"] + 1)
        digest = check_blob(raw, row, name)
        # write_output checks equality and refuses symlinks; UTF-8 roundtrip preserves raw bytes.
        text = raw.decode("utf-8")
        if text.encode("utf-8") != raw:
            raise ValueError("producer source is not roundtrip UTF-8")
        write_output(path, text)
        records.append(
            {
                "path": name,
                "url": url,
                "bytes": len(raw),
                "sha256": digest,
                "git_blob_sha1": row["sha"],
            }
        )
        print("Verified " + name, flush=True)
    report = {
        "purpose": "supplemental_kda_producer_sources",
        "runtime_commit": RUNTIME_COMMIT,
        "tree_sha256": TREE_SHA256,
        "verified_at": datetime.now(UTC).isoformat(),
        "license": "Apache-2.0; original SPDX and LICENSE retained",
        "scope": "static source only; no weights, installation or execution; M0 receipt unchanged",
        "files": records,
    }
    if previous is None:
        write_output(receipt, json_text(report))
    return verify(sources_root, receipt)


def read_receipt(receipt: Path, tree: dict[str, Any]) -> dict[str, Any]:
    with _checked_path(receipt).open("rb") as stream:
        raw = stream.read(128 * 1024 + 1)
    if len(raw) > 128 * 1024:
        raise ValueError("producer source receipt exceeds limit")
    report = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(report, dict) or not isinstance(report.get("files"), list):
        raise ValueError("invalid producer source receipt")
    if (
        report.get("purpose") != "supplemental_kda_producer_sources"
        or report.get("runtime_commit") != RUNTIME_COMMIT
        or report.get("tree_sha256") != TREE_SHA256
        or any(not isinstance(r, dict) for r in report["files"])
        or [r.get("path") for r in report["files"]] != list(FILES)
    ):
        raise ValueError("producer source receipt identity/inventory mismatch")
    for row in report["files"]:
        name = row["path"]
        if (
            row.get("git_blob_sha1") != tree[name]["sha"]
            or type(row.get("bytes")) is not int
            or row["bytes"] != tree[name]["size"]
            or not isinstance(row.get("sha256"), str)
            or len(row["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in row["sha256"])
            or row.get("url")
            != f"https://raw.githubusercontent.com/vllm-project/vllm/{RUNTIME_COMMIT}/{name}"
        ):
            raise ValueError("producer source receipt metadata mismatch")
    return report


def verify(sources_root: Path, receipt: Path = RECEIPT) -> dict[str, Any]:
    root, tree = inventory(sources_root)
    report = read_receipt(receipt, tree)
    for row in report["files"]:
        name = row["path"]
        raw = _read_verified(root / name, row["sha256"], tree[name]["size"])
        check_blob(raw, tree[name], name)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-root", type=Path, default=Path("sources"))
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    parser.add_argument(
        "--fetch", action="store_true", help="Explicitly permit allowlisted downloads"
    )
    args = parser.parse_args()
    report = (collect if args.fetch else verify)(args.sources_root, args.receipt)
    print(f"Verified {len(report['files'])} supplemental files; fixed commit {RUNTIME_COMMIT}")


if __name__ == "__main__":
    main()
