"""Read a small, pinned subset of public M0 evidence; never execute upstream code."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from model2hardware.checkpoint import (
    INDEX,
    Checkpoint,
    assemble_checkpoint,
    parse_header,
    parse_index,
)
from model2hardware.contracts import ModelSnapshot, SourceFile, SourceSnapshot
from model2hardware.source_ids import MODEL_COMMIT, MODEL_REPOSITORY
from model2hardware.source_ids import RUNTIME_COMMIT as RUNTIME_COMMIT

MANIFEST_SHA256 = "e4bc86eaac34372e0488a4b92b032a6fd779e254b0413dc5ff65028c2fcb9b36"
DEFAULT_MANIFEST = Path("evals/m0/baselines/kimi3-c7945ea0/manifest.json")
MODEL_FILES = (
    "config.json",
    "configuration_kimi_k3.py",
    "modeling_kimi_linear.py",
    "modeling_kimi_k3.py",
)
RUNTIME_MODEL = "vllm/models/kimi_k3/nvidia/model.py"
RUNTIME_MLA = "vllm/models/kimi_k3/nvidia/mla.py"
RUNTIME_KDA = "vllm/models/kimi_k3/nvidia/kda.py"
RUNTIME_STATES = "vllm/model_executor/layers/mamba/mamba_utils.py"
RUNTIME_RECURRENCE = "vllm/models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py"
RUNTIME_ATTNRES = "vllm/models/kimi_k3/nvidia/ops/attn_res.py"
RUNTIME_ACTIVATION = "vllm/model_executor/layers/activation.py"
RUNTIME_CONV = "vllm/model_executor/layers/mamba/ops/causal_conv1d.py"
RUNTIME_CACHE_CONFIG = "vllm/config/cache.py"
RUNTIME_DECODE_ENTRY = "vllm/models/kimi_k3/nvidia/specialized_decode/runtime/__init__.py"
RUNTIME_MLA_INSERT = "vllm/models/kimi_k3/nvidia/ops/fused_mla_key_concat_kv_cache.py"
# Kept separate: legacy model artifacts must retain their original source inventory.
BASELINE_RUNTIME_FILES = (RUNTIME_CACHE_CONFIG, RUNTIME_DECODE_ENTRY, RUNTIME_MLA_INSERT)
MODEL_LINEAR = "modeling_kimi_linear.py"
RUNTIME_FILES = (
    RUNTIME_MODEL,
    RUNTIME_MLA,
    RUNTIME_KDA,
    RUNTIME_STATES,
    RUNTIME_RECURRENCE,
    RUNTIME_ATTNRES,
    RUNTIME_ACTIVATION,
    RUNTIME_CONV,
)


def _checked_path(path: Path) -> Path:
    absolute = path.absolute()
    if ".." in path.parts or any(part.is_symlink() for part in (absolute, *absolute.parents)):
        raise ValueError("source path must not contain traversal or symbolic links")
    return absolute


def _read_verified(path: Path, expected_sha256: str, limit: int) -> bytes:
    with _checked_path(path).open("rb") as stream:
        content = stream.read(limit + 1)
    if len(content) > limit or hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("source does not match the pinned evidence hash/size")
    return content


@dataclass(frozen=True)
class Kimi3Sources:
    """Internal loader result, not an additional serialized product contract."""

    snapshot: ModelSnapshot
    text_config: dict[str, Any]
    checkpoint: Checkpoint | None = None


def _manifest_records(manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    receipt = json.loads(_read_verified(manifest_path, MANIFEST_SHA256, 1024 * 1024))
    if (
        receipt["model"] != MODEL_REPOSITORY
        or receipt["model_commit"] != MODEL_COMMIT
        or receipt["runtime_commit"] != RUNTIME_COMMIT
        or receipt["runtime"] != "vLLM v0.34.0"
    ):
        raise ValueError("unsupported evidence snapshot")
    records = {item["path"]: item for item in receipt["files"]}
    if len(records) != len(receipt["files"]):
        raise ValueError("duplicate evidence path")
    return receipt, records


def load_kimi3_runtime_baseline_evidence(
    sources_root: Path, manifest_path: Path = DEFAULT_MANIFEST
) -> list[SourceFile]:
    """Verify the additional, pinned audit evidence without changing old snapshots."""
    receipt, records = _manifest_records(manifest_path)
    result: list[SourceFile] = []
    for name in BASELINE_RUNTIME_FILES:
        record = records.get("runtime/" + name)
        if record is None:
            raise ValueError("required baseline evidence is absent from the receipt")
        source = SourceFile(
            path=name,
            url=record["url"],
            sha256=record["sha256"],
            size_bytes=record["bytes"],
            collected_at=record.get("collected_at", receipt["collected_at"]),
        )
        if source.size_bytes > 1024 * 1024:
            raise ValueError("baseline evidence exceeds bounded input limit")
        content = _read_verified(
            sources_root / "runtimes" / "vllm" / RUNTIME_COMMIT / name,
            source.sha256,
            source.size_bytes,
        )
        if len(content) != source.size_bytes:
            raise ValueError("baseline evidence length differs from receipt")
        result.append(source)
    return result


def load_kimi3_sources(sources_root: Path, manifest_path: Path = DEFAULT_MANIFEST) -> Kimi3Sources:
    receipt, records = _manifest_records(manifest_path)
    model_files: list[SourceFile] = []
    runtime_files: list[SourceFile] = []
    text_config: dict[str, Any] = {}
    for category, files, base, destination in (
        ("model", MODEL_FILES, f"models/{MODEL_REPOSITORY}/{MODEL_COMMIT}", model_files),
        ("runtime", RUNTIME_FILES, f"runtimes/vllm/{RUNTIME_COMMIT}", runtime_files),
    ):
        for name in files:
            # Names are the explicitly reviewed allowlist, not arbitrary receipt paths.
            record = records.get(f"{category}/{name}")
            if record is None:
                raise ValueError("required evidence is absent from the receipt")
            source = SourceFile(
                path=PurePosixPath(name).as_posix(),
                url=record["url"],
                sha256=record["sha256"],
                size_bytes=record["bytes"],
                collected_at=record.get("collected_at", receipt["collected_at"]),
            )
            content = _read_verified(sources_root / base / name, source.sha256, source.size_bytes)
            if len(content) != source.size_bytes:
                raise ValueError("evidence length differs from receipt")
            destination.append(source)
            if category == "model" and name == "config.json":
                text_config = json.loads(content)["text_config"]

    model_base = sources_root / f"models/{MODEL_REPOSITORY}/{MODEL_COMMIT}"
    checkpoint_files: dict[str, SourceFile] = {}

    def metadata_file(logical: str, name: str, limit: int) -> bytes:
        record = records.get(logical)
        if record is None:
            raise ValueError("required checkpoint evidence is absent from the receipt")
        if (
            logical.startswith("headers/")
            and record.get("scope") != "header_only_not_weight_payload"
        ):
            raise ValueError("checkpoint evidence must be header-only")
        source = SourceFile(
            path=name,
            url=record["url"],
            sha256=record["sha256"],
            size_bytes=record["bytes"],
            collected_at=record.get("collected_at", receipt["collected_at"]),
        )
        if source.size_bytes > limit:
            raise ValueError("checkpoint metadata exceeds bounded input limit")
        raw = _read_verified(model_base / name, source.sha256, source.size_bytes)
        if len(raw) != source.size_bytes:
            raise ValueError("checkpoint evidence length differs from receipt")
        checkpoint_files[name] = source
        model_files.append(source)
        return raw

    mapping, total = parse_index(metadata_file("model/" + INDEX, INDEX, 128 * 1024 * 1024))
    if len(set(mapping.values())) > 1024:
        raise ValueError("too many checkpoint shards")
    headers = {}
    for shard in sorted(set(mapping.values())):
        name = "headers/" + shard + ".header"
        headers[shard] = parse_header(metadata_file(name, name, 16 * 1024 * 1024), name)
    checkpoint = assemble_checkpoint(mapping, total, headers, checkpoint_files)
    return Kimi3Sources(
        snapshot=ModelSnapshot(
            provider="huggingface",
            repository=MODEL_REPOSITORY,
            requested_revision=receipt["requested_revision"],
            commit=MODEL_COMMIT,
            files=model_files,
            code_sources=[
                SourceSnapshot(
                    provider="github",
                    repository="vllm-project/vllm",
                    requested_revision="v0.34.0",
                    commit=RUNTIME_COMMIT,
                    files=runtime_files,
                )
            ],
        ),
        text_config=text_config,
        checkpoint=checkpoint,
    )
