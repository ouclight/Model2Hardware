"""Copy verified public M0 evidence into sources/; keep the original intact.

This is an offline staging utility, not a product snapshot API. Only files listed
in the receipt are copied. Audit outputs and unrelated temporary files stay out.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

from collect_kimi3 import verify
from evidence_layout import Evidence, checked_path, source_path


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_existing(source: Path, target: Path):
    if target.exists() and (not target.is_file() or digest(source) != digest(target)):
        raise ValueError(f"Refusing to overwrite different evidence: {target}")


def stage(directory: Path, sources_root: Path, receipt_directory: Path):
    evidence = Evidence(directory)
    manifest = evidence.manifest
    if manifest.get("failures") or manifest.get("weight_payload_downloaded") is not False:
        raise ValueError("Stage only complete public metadata receipts without weight payloads")
    paths = [record["path"] for record in manifest["files"]]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate receipt paths")
    verify(str(directory))
    copies = [(evidence.path(path), source_path(sources_root, manifest, path)) for path in paths]
    copies.append((evidence.manifest_path, checked_path(receipt_directory, "manifest.json")))
    if len({target for _, target in copies}) != len(copies):
        raise ValueError("Evidence paths collide in destination layout")
    # Preflight every target before any writes. The receipt is copied last.
    for source, target in copies:
        check_existing(source, target)
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with source.open("rb") as reader, target.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
        except FileExistsError:
            check_existing(source, target)
    verify(str(receipt_directory), sources_root)
    print(f"Staged {len(paths)} public source records; original directory retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, help="Collector's original evidence directory")
    parser.add_argument("--sources-root", required=True)
    parser.add_argument("--receipt-directory", required=True)
    args = parser.parse_args()
    stage(Path(args.directory), Path(args.sources_root), Path(args.receipt_directory))
