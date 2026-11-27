"""M0 public-evidence collector; not a product snapshot API or schema.

Only downloads metadata and source text. Never imports remote Python or reads
weight payloads. Run against a fresh directory outside AI-ignored paths.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import struct
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from evidence_layout import Evidence


MODEL = "moonshotai/Kimi-K3"
VLLM = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
MIB = 1024 * 1024


def valid_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ValueError("Unsafe repository path")
    return value


def request_bytes(url: str, limit: int, byte_range: tuple[int, int] | None = None):
    headers = {"User-Agent": "Model2Hardware-M0/1", "Accept-Encoding": "identity"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        if byte_range is not None:
            start, end = byte_range
            value = response.headers.get("Content-Range", "")
            if response.status != 206 or not re.fullmatch(
                rf"bytes {start}-{end}/[0-9]+", value
            ):
                raise ValueError("Server did not honor exact Range; body not read")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) > limit:
            raise ValueError("Response exceeds metadata size limit; body not read")
        body = response.read(limit + 1)
        if len(body) > limit:
            raise ValueError("Response exceeds metadata size limit")
        if byte_range is not None and len(body) != end - start + 1:
            raise ValueError("Truncated Range response")
        return body, response.headers.get("X-Repo-Commit")


def json_bytes(data: object) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


class Collector:
    def __init__(self, root: Path):
        self.root = root
        self.records: list[dict] = []
        self.failures: list[dict] = []

    def save(self, path: str, data: bytes, url: str, **extra):
        target = self.root / valid_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite different evidence: {path}")
        target.write_bytes(data)
        return {
            "path": path, "url": url, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), **extra,
        }

    def get(self, path: str, url: str, limit: int = 8 * MIB, commit: str | None = None):
        data, response_commit = request_bytes(url, limit)
        if response_commit is not None and commit is not None and response_commit != commit:
            raise ValueError("Response commit does not match requested snapshot")
        self.records.append(self.save(path, data, url, response_commit=response_commit))
        return data

    def failure(self, path: str, error: Exception):
        # Do not persist temporary signed redirect URLs or query credentials.
        message = f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__
        self.failures.append({"path": path, "error": message})
        print(f"UNRESOLVED {path}: {message}", flush=True)


def collect_header(collector: Collector, revision: str, shard: str):
    valid_path(shard)
    url = f"https://huggingface.co/{MODEL}/resolve/{revision}/{quote(shard)}"
    first, _ = request_bytes(url, 8, (0, 7))
    size = struct.unpack("<Q", first)[0]
    if not 2 <= size <= 16 * MIB:
        raise ValueError("Invalid or oversized safetensors header")
    header, _ = request_bytes(url, size, (8, size + 7))
    parsed = json.loads(header)
    if not isinstance(parsed, dict):
        raise ValueError("Invalid safetensors header object")
    return collector.save(
        f"headers/{shard}.header", first + header, url,
        range=[0, size + 7], scope="header_only_not_weight_payload",
    )


def collect(args):
    root = Path(args.directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        raise ValueError("Use a fresh directory, or --verify for existing evidence")
    collector = Collector(root)
    discovery_url = f"https://huggingface.co/api/models/{MODEL}/revision/{args.revision}"
    info = json.loads(collector.get("discovery.json", discovery_url))
    revision = info["sha"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("No immutable model SHA returned")
    print(f"MODEL {MODEL}@{revision}", flush=True)
    files = ["config.json", "configuration_kimi_k3.py", "modeling_kimi_k3.py",
             "modeling_kimi_linear.py", "generation_config.json", "README.md",
             "LICENSE", "model.safetensors.index.json"]
    for name in files:
        try:
            collector.get(f"model/{name}",
                          f"https://huggingface.co/{MODEL}/resolve/{revision}/{name}",
                          limit=128 * MIB if name.endswith("index.json") else 8 * MIB,
                          commit=revision)
            print(f"FETCHED {name}", flush=True)
        except Exception as error:
            collector.failure(f"model/{name}", error)

    tree_url = f"https://api.github.com/repos/vllm-project/vllm/git/trees/{VLLM}?recursive=1"
    try:
        tree = json.loads(collector.get("runtime/tree.json", tree_url, 16 * MIB))
        if tree.get("truncated"):
            raise ValueError("Truncated vLLM tree")
        paths = [item["path"] for item in tree["tree"] if item["type"] == "blob" and (
            item["path"].startswith("vllm/models/kimi_k3/")
            or item["path"] in {
                "vllm/model_executor/models/registry.py", "requirements/common.txt",
                "vllm/transformers_utils/configs/kimi_k3.py",
            })]
        for name in sorted(paths):
            valid_path(name)
            try:
                collector.get(f"runtime/{name}",
                              f"https://raw.githubusercontent.com/vllm-project/vllm/{VLLM}/{name}")
            except Exception as error:
                collector.failure(f"runtime/{name}", error)
        print(f"RUNTIME attempted {len(paths)} source files", flush=True)
    except Exception as error:
        collector.failure("runtime/tree.json", error)

    index_path = root / "model/model.safetensors.index.json"
    if args.headers != "none" and index_path.exists():
        index = json.loads(index_path.read_bytes())
        shards = sorted(set(index["weight_map"].values()))
        if args.headers == "representative":
            shards = sorted({shards[0], shards[len(shards) // 2], shards[-1]})
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(collect_header, collector, revision, shard): shard
                       for shard in shards}
            for future in as_completed(futures):
                shard = futures[future]
                try:
                    collector.records.append(future.result())
                    print(f"HEADER {shard}", flush=True)
                except Exception as error:
                    collector.failure(f"headers/{shard}.header", error)

    manifest = {
        "purpose": "M0 evidence receipt; not a frozen product schema",
        "model": MODEL, "requested_revision": args.revision, "model_commit": revision,
        "runtime": "vLLM v0.34.0", "runtime_commit": VLLM,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "header_selection": args.headers, "weight_payload_downloaded": False,
        "files": sorted(collector.records, key=lambda item: item["path"]),
        "failures": sorted(collector.failures, key=lambda item: item["path"]),
    }
    (root / "manifest.json").write_bytes(json_bytes(manifest))
    print(f"RECEIPT {root / 'manifest.json'}: {len(collector.records)} files, "
          f"{len(collector.failures)} unresolved", flush=True)


def verify(directory: str, sources_root: Path | None = None):
    evidence = Evidence(Path(directory), sources_root)
    manifest = evidence.manifest
    for record in manifest["files"]:
        data = evidence.path(record["path"]).read_bytes()
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"Evidence mismatch: {record['path']}")
    print(f"Verified {len(manifest['files'])} file hashes offline; "
          f"{len(manifest['failures'])} acquisition gaps remain")


def supplement(directory: str, paths: list[str]):
    """Append fixed-runtime sources discovered during review to the receipt."""
    root = Path(directory).resolve()
    verify(directory)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest["runtime_commit"] != VLLM:
        raise ValueError("Runtime SHA mismatch")
    tree = json.loads((root / "runtime/tree.json").read_bytes())
    allowed = {item["path"] for item in tree["tree"] if item["type"] == "blob"}
    collector = Collector(root)
    metadata_path = root / "model_metadata.json"
    if not metadata_path.exists():
        revision = manifest["model_commit"]
        metadata = collector.get(
            "model_metadata.json",
            f"https://huggingface.co/api/models/{MODEL}/revision/{revision}?blobs=true",
        )
        if json.loads(metadata)["sha"] != revision:
            raise ValueError("Pinned model metadata SHA mismatch")
    for name in paths:
        if name not in allowed:
            raise ValueError("Supplement is not a file in the pinned runtime tree")
        collector.get(f"runtime/{valid_path(name)}",
                      f"https://raw.githubusercontent.com/vllm-project/vllm/{VLLM}/{name}")
    merged = {record["path"]: record for record in manifest["files"]}
    merged.update({record["path"]: record for record in collector.records})
    manifest["files"] = [merged[path] for path in sorted(merged)]
    manifest["supplemented_at"] = datetime.now(timezone.utc).isoformat()
    (root / "manifest.json").write_bytes(json_bytes(manifest))
    print(f"Added {len(collector.records)} runtime source receipts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--headers", choices=["none", "representative", "all"], default="none")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--sources-root", type=Path, help="Split public-source cache; --verify only")
    parser.add_argument("--supplement-runtime", nargs="+")
    options = parser.parse_args()
    if options.sources_root is not None and (not options.verify or options.supplement_runtime):
        parser.error("--sources-root is supported only with --verify")
    if options.supplement_runtime:
        supplement(options.directory, options.supplement_runtime)
    elif options.verify:
        verify(options.directory, options.sources_root)
    else:
        collect(options)
