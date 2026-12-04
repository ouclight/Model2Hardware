"""Offline, receipt-allowlisted source backup. Never imports downloaded model code."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RECEIPT = "evals/m0/baselines/kimi3-c7945ea0/manifest.json"
LICENSE_RECEIPT = "repro/licenses/provenance.json"
DEFAULT_BUNDLE = REPO / "repro/kimi3-c7945ea0"
MAX_TOTAL = 256 * 1024 * 1024
MAX_FILE = 128 * 1024 * 1024
MAX_ARCHIVE = 50 * 1024 * 1024
FORMAT = "source-backup-1"


@dataclass(frozen=True)
class Entry:
    path: str
    size: int
    sha256: str
    source: Path


def safe_path(root: Path, name: str) -> Path:
    path = PurePosixPath(name)
    if (
        not name
        or name == "."
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or path.as_posix() != name
    ):
        raise ValueError("Noncanonical or unsafe path")
    target = root.absolute() / name
    if any(p.is_symlink() for p in (target, *target.parents)):
        raise ValueError("Symlinks are not allowed")
    return target


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_limited(path: Path, limit: int) -> bytes:
    safe_path(path.parent, path.name)
    if not path.is_file():
        raise ValueError("Expected a regular file")
    with path.open("rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Expected a regular file")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File exceeds backup limit")
    return data


def check_data(data: bytes, size: int, digest: str) -> None:
    if len(data) != size or sha256(data) != digest:
        raise ValueError("Size or SHA-256 mismatch")


def source_relative(manifest: dict[str, Any], logical: str) -> str:
    """Same layout as M0 evidence_layout; regression-tested against that resolver."""
    safe_path(Path("."), logical)
    model = manifest["model"]
    if not isinstance(model, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", model):
        raise ValueError("Invalid model identity")
    for key in ("model_commit", "runtime_commit"):
        if not isinstance(manifest[key], str) or not re.fullmatch(r"[a-f0-9]{40}", manifest[key]):
            raise ValueError("Immutable source commit required")
    model_base = f"models/{model}/{manifest['model_commit']}"
    runtime_base = f"runtimes/vllm/{manifest['runtime_commit']}"
    if logical.startswith("model/"):
        return f"{model_base}/{logical[6:]}"
    if logical.startswith("headers/"):
        return f"{model_base}/{logical}"
    if logical in {"discovery.json", "model_metadata.json"}:
        return f"{model_base}/metadata/{logical}"
    if logical == "runtime/tree.json":
        return f"{runtime_base}/metadata/git-tree.json"
    if logical.startswith("runtime/"):
        return f"{runtime_base}/{logical[8:]}"
    raise ValueError("Unrecognized evidence category")


def load_entries(repo: Path, sources: Path) -> tuple[dict[str, Entry], dict[str, str]]:
    receipt = read_limited(safe_path(repo, RECEIPT), 1024 * 1024)
    licenses = read_limited(safe_path(repo, LICENSE_RECEIPT), 1024 * 1024)
    manifest = json.loads(receipt)
    license_manifest = json.loads(licenses)
    if manifest["weight_payload_downloaded"] is not False or manifest["failures"]:
        raise ValueError("Only complete metadata-only receipts may be packed")
    if license_manifest["runtime_commit"] != manifest["runtime_commit"]:
        raise ValueError("License revision differs from source revision")
    entries = {}
    for row in manifest["files"]:
        name = source_relative(manifest, row["path"])
        entry = Entry(name, row["bytes"], row["sha256"], safe_path(sources, name))
        if name in entries:
            raise ValueError("Duplicate receipt path")
        entries[name] = entry
    for row in license_manifest["files"]:
        name = source_relative(manifest, "runtime/" + row["path"])
        if name in entries:
            raise ValueError("License path conflicts with original receipt")
        entries[name] = Entry(name, row["bytes"], row["sha256"], safe_path(repo, row["local_path"]))
    for entry in entries.values():
        if (
            type(entry.size) is not int
            or not 0 <= entry.size <= MAX_FILE
            or not re.fullmatch(r"[a-f0-9]{64}", entry.sha256)
        ):
            raise ValueError("Invalid receipt size or digest")
    if not entries or len(entries) > 1024 or sum(e.size for e in entries.values()) > MAX_TOTAL:
        raise ValueError("Receipt exceeds backup limits")
    return entries, {"receipt_sha256": sha256(receipt), "licenses_sha256": sha256(licenses)}


def write_new(path: Path, data: bytes) -> None:
    """Publish a complete file without replacing any existing file."""
    safe_path(path.parent, path.name)
    if path.exists():
        check_data(read_limited(path, MAX_FILE), len(data), sha256(data))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".source-backup-") as temp:
        temp.write(data)
        temp.flush()
        os.fsync(temp.fileno())
        os.chmod(temp.name, 0o644)
        # link fails if another process created the destination; no overwrite race.
        os.link(temp.name, path)


def pack(entries: dict[str, Entry], bundle: Path, identity: dict[str, str]) -> dict[str, Any]:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, entry in sorted(entries.items()):
            data = read_limited(entry.source, MAX_FILE)
            check_data(data, entry.size, entry.sha256)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    data = stream.getvalue()
    if len(data) > MAX_ARCHIVE:
        raise ValueError("Backup exceeds 50 MiB; review storage before committing")
    record = {
        "format": FORMAT,
        **identity,
        "archive": "sources.zip",
        "bytes": len(data),
        "sha256": sha256(data),
        "file_count": len(entries),
        "uncompressed_bytes": sum(e.size for e in entries.values()),
    }
    metadata = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    # Check both conflicts before publishing either file.
    for name, content in (("sources.zip", data), ("bundle.json", metadata)):
        path = safe_path(bundle, name)
        if path.exists():
            check_data(read_limited(path, MAX_FILE), len(content), sha256(content))
    write_new(safe_path(bundle, "sources.zip"), data)
    write_new(safe_path(bundle, "bundle.json"), metadata)
    return record


def verify_archive(archive: zipfile.ZipFile, entries: dict[str, Entry]) -> None:
    infos = archive.infolist()
    if len(infos) != len(entries) or {i.filename for i in infos} != set(entries):
        raise ValueError("Archive contains missing, duplicate or unexpected paths")
    for info in infos:
        entry = entries[info.filename]
        safe_path(Path("."), info.filename)
        if (
            info.is_dir()
            or stat.S_IFMT(info.external_attr >> 16) != stat.S_IFREG
            or info.file_size != entry.size
            or info.compress_type != zipfile.ZIP_DEFLATED
            or info.flag_bits & 1
        ):
            raise ValueError("Archive entry type, size or encoding is invalid")
        with archive.open(info) as stream:
            check_data(stream.read(entry.size + 1), entry.size, entry.sha256)


def restore(
    entries: dict[str, Entry], bundle: Path, identity: dict[str, str], destination: Path | None
) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(read_limited(safe_path(bundle, "bundle.json"), 65536))
    if (
        record.get("format") != FORMAT
        or record.get("archive") != "sources.zip"
        or record.get("file_count") != len(entries)
        or record.get("uncompressed_bytes") != sum(e.size for e in entries.values())
        or any(record.get(key) != value for key, value in identity.items())
    ):
        raise ValueError("Backup identity does not match checked-in receipts")
    data = read_limited(safe_path(bundle, "sources.zip"), MAX_ARCHIVE)
    check_data(data, record["bytes"], record["sha256"])
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        verify_archive(archive, entries)
        if destination is not None:
            # Validate all preexisting files before writing the first new file.
            for name, entry in entries.items():
                target = safe_path(destination, name)
                if target.exists():
                    check_data(read_limited(target, MAX_FILE), entry.size, entry.sha256)
                if any(p.exists() and not p.is_dir() for p in target.parents):
                    raise ValueError("Destination parent is not a directory")
            for name in sorted(entries):
                write_new(safe_path(destination, name), archive.read(name))
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "verify", "restore"])
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--sources-root", type=Path, default=REPO / "sources")
    args = parser.parse_args()
    try:
        entries, identity = load_entries(REPO, args.sources_root)
        if args.action == "pack":
            record = pack(entries, args.bundle_dir, identity)
        else:
            target = args.sources_root if args.action == "restore" else None
            record = restore(entries, args.bundle_dir, identity, target)
    except (ValueError, KeyError, TypeError, zipfile.BadZipFile, OSError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({"status": "ok", "action": args.action, **record}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
