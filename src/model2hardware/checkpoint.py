"""Internal header-only checkpoint inventory. Never import code or read payloads."""

import json
import math
import re
import struct
from dataclasses import dataclass
from typing import Any

from model2hardware.contracts import SourceFile

INDEX = "model.safetensors.index.json"
SHARD = re.compile(r"model-[0-9]{5}-of-[0-9]{6}\.safetensors")
WIDTHS = {
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "U8": 1,
    "I8": 1,
    "I32": 4,
    "I64": 8,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
}


def unique_json(raw: bytes) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key in checkpoint evidence")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=pairs)


@dataclass(frozen=True, slots=True)
class WeightEntry:
    name: str
    shape: tuple[int, ...]
    dtype: str
    start: int
    end: int
    header: str

    @property
    def nbytes(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Checkpoint:
    entries: dict[str, WeightEntry]
    files: dict[str, SourceFile]
    total_bytes: int


def parse_index(raw: bytes) -> tuple[dict[str, str], int]:
    index = unique_json(raw)
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        raise ValueError("invalid checkpoint weight index")
    mapping = index["weight_map"]
    metadata = index.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("invalid checkpoint index metadata")
    total = metadata.get("total_size")
    if type(total) is not int or total < 0:
        raise ValueError("invalid checkpoint total size")
    for name, shard in mapping.items():
        if not name or not isinstance(shard, str) or SHARD.fullmatch(shard) is None:
            raise ValueError("unsafe or unsupported checkpoint shard name")
    return mapping, total


def parse_header(raw: bytes, header_path: str) -> dict[str, WeightEntry]:
    if len(raw) < 8 or struct.unpack("<Q", raw[:8])[0] != len(raw) - 8:
        raise ValueError("invalid safetensors header length")
    header = unique_json(raw[8:])
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header object")
    entries: dict[str, WeightEntry] = {}
    for name, value in header.items():
        if name == "__metadata__":
            if not isinstance(value, dict) or any(not isinstance(v, str) for v in value.values()):
                raise ValueError("invalid safetensors metadata")
            continue
        if not name or not isinstance(value, dict):
            raise ValueError("invalid checkpoint tensor")
        shape, dtype, offsets = value.get("shape"), value.get("dtype"), value.get("data_offsets")
        if (
            not isinstance(shape, list)
            or any(type(d) is not int or d < 0 for d in shape)
            or not isinstance(dtype, str)
            or dtype not in WIDTHS
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(d) is not int or d < 0 for d in offsets)
        ):
            raise ValueError("invalid checkpoint shape/dtype/offsets")
        start, end = offsets
        if end < start or end - start != math.prod(shape) * WIDTHS[dtype]:
            raise ValueError("checkpoint shape and byte offsets disagree")
        entries[name] = WeightEntry(name, tuple(shape), dtype, start, end, header_path)
    position = 0
    for entry in sorted(entries.values(), key=lambda item: (item.start, item.end, item.name)):
        if entry.start != position:
            raise ValueError("checkpoint offsets overlap or contain gaps")
        position = entry.end
    return entries


def assemble_checkpoint(
    mapping: dict[str, str],
    total: int,
    headers: dict[str, dict[str, WeightEntry]],
    files: dict[str, SourceFile],
) -> Checkpoint:
    if set(headers) != set(mapping.values()):
        raise ValueError("checkpoint shard inventory disagrees with index")
    entries: dict[str, WeightEntry] = {}
    for shard in sorted(headers):
        for name, entry in headers[shard].items():
            if name in entries or mapping.get(name) != shard:
                raise ValueError("checkpoint duplicate name or shard mismatch")
            if entry.header not in files:
                raise ValueError("checkpoint header has no verified source")
            entries[name] = entry
    if set(entries) != set(mapping) or sum(e.nbytes for e in entries.values()) != total:
        raise ValueError("checkpoint names/total bytes disagree with index")
    return Checkpoint(entries, files, total)
