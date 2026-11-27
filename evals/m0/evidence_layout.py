"""Resolve M0 receipt paths without changing the original receipt bytes."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import re


def checked_path(root: Path, relative: str) -> Path:
    """Reject traversal and symlinks, including symlinked parent directories."""
    path = PurePosixPath(relative)
    if (not relative or path.is_absolute() or ".." in path.parts
            or "\\" in relative or path.as_posix() != relative or relative == "."):
        raise ValueError("Unsafe evidence path")
    target = root.absolute() / relative
    if any(part.is_symlink() for part in (target, *target.parents)):
        raise ValueError("Symlink in evidence path")
    return target


def source_path(root: Path, manifest: dict, logical: str) -> Path:
    """Map the collector's logical paths to separate immutable source caches."""
    checked_path(Path("."), logical)
    model = manifest["model"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", model):
        raise ValueError("Invalid model repository ID")
    model_commit, runtime_commit = manifest["model_commit"], manifest["runtime_commit"]
    if not all(re.fullmatch(r"[a-f0-9]{40}", value)
               for value in (model_commit, runtime_commit)):
        raise ValueError("Source directories require immutable commit SHAs")
    model_base = f"models/{model}/{model_commit}"
    runtime_base = f"runtimes/vllm/{runtime_commit}"
    if logical.startswith("model/"):
        relative = f"{model_base}/{logical.removeprefix('model/')}"
    elif logical.startswith("headers/"):
        relative = f"{model_base}/{logical}"
    elif logical in {"discovery.json", "model_metadata.json"}:
        relative = f"{model_base}/metadata/{logical}"
    elif logical == "runtime/tree.json":
        relative = f"{runtime_base}/metadata/git-tree.json"
    elif logical.startswith("runtime/"):
        relative = f"{runtime_base}/{logical.removeprefix('runtime/')}"
    else:
        raise ValueError(f"Unrecognized evidence category: {logical}")
    return checked_path(root, relative)


class Evidence:
    def __init__(self, directory: Path, sources_root: Path | None = None):
        self.directory = directory
        self.sources_root = sources_root
        self.manifest_path = checked_path(directory, "manifest.json")
        self.manifest = json.loads(self.manifest_path.read_bytes())

    def path(self, logical: str) -> Path:
        if self.sources_root is None:
            return checked_path(self.directory, logical)
        return source_path(self.sources_root, self.manifest, logical)
