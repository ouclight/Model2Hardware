"""Minimal pinned PyTorch 2.14.0 linear evidence, never installed or imported."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from model2hardware.cli import json_text, write_output
from model2hardware.snapshots import _checked_path, _read_verified

COMMIT = "2b3ec34829036a65cd9d1398ea72a0167dc37470"
RECEIPT = Path("evals/m2/torch_linear_sources.json")
FILES = (
    "LICENSE",
    "torch/nn/functional.py",
    "aten/src/ATen/native/Linear.cpp",
    "aten/src/ATen/native/LinearAlgebra.cpp",
)


def run(root: Path = Path("sources"), *, fetch: bool = False) -> dict[str, Any]:
    _checked_path(RECEIPT)
    previous = json.loads(RECEIPT.read_text()) if RECEIPT.exists() else None
    if previous is None and not fetch:
        raise FileNotFoundError(RECEIPT)
    if previous is not None and (
        previous.get("commit") != COMMIT
        or previous.get("version") != "2.14.0"
        or [r["path"] for r in previous["files"]] != list(FILES)
    ):
        raise ValueError("PyTorch receipt identity mismatch")
    rows = []
    for i, name in enumerate(FILES):
        url = f"https://raw.githubusercontent.com/pytorch/pytorch/{COMMIT}/{name}"
        path = _checked_path(root / "runtimes/pytorch" / COMMIT / name)
        if previous is None:
            api = f"https://api.github.com/repos/pytorch/pytorch/contents/{name}?ref={COMMIT}"
            with urlopen(api, timeout=30) as response:
                metadata = json.loads(response.read(2 * 1024 * 1024))
            size, blob = metadata["size"], metadata["sha"]
            if metadata["type"] != "file":
                raise ValueError("Not a regular source")
        else:
            size, blob = previous["files"][i]["bytes"], previous["files"][i]["git_blob_sha1"]
        if type(size) is not int or not 0 < size < 1024 * 1024:
            raise ValueError("Source exceeds limit")
        if path.exists():
            with path.open("rb") as stream:
                raw = stream.read(size + 1)
        elif fetch:
            with urlopen(url, timeout=30) as response:
                raw = response.read(size + 1)
        else:
            raise FileNotFoundError(path)
        header = b"blob " + str(len(raw)).encode() + b"\0"
        if len(raw) != size or hashlib.sha1(header + raw).hexdigest() != blob:
            raise ValueError("Pinned PyTorch blob mismatch")
        record = {
            "path": name,
            "url": url,
            "bytes": size,
            "git_blob_sha1": blob,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        if previous is not None and previous["files"][i] != record:
            raise ValueError("PyTorch receipt hash mismatch")
        if not path.exists():
            write_output(path, raw.decode("utf-8"))
        _read_verified(path, record["sha256"], size)
        rows.append(record)
    result = {
        "collected_on": "2026-12-14",
        "purpose": "f01_torch_linear_sources",
        "version": "2.14.0",
        "commit": COMMIT,
        "license": "PyTorch repository LICENSE retained",
        "tag_url": "https://api.github.com/repos/pytorch/pytorch/git/ref/tags/v2.14.0",
        "files": rows,
    }
    if previous is not None and previous != result:
        raise ValueError("PyTorch receipt metadata mismatch")
    if previous is None:
        write_output(RECEIPT, json_text(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    print(json_text(run(fetch=args.fetch)))


if __name__ == "__main__":
    main()
