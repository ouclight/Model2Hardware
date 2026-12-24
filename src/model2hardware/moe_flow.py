"""Shared static KIMI MoE access boundaries and graph checks."""

from collections import defaultdict
from typing import Any

from model2hardware.contracts import WorkloadIR

Row = dict[str, Any]
EX = "selected_experts."


def access_plan(alias: bool) -> list[Row]:
    """Activation-only logical boundaries. Metadata and existing charges are separate."""
    if type(alias) is not bool:
        raise ValueError("explicit output identity required")
    h, k, n, shared = 7168 * 2, 3584 * 2, 3072 * 2 * 16, 6144 * 2
    entries = [
        ("router.projection", h, 896 * 4),
        ("routed_down_proj", h, k),
        (EX + "gate_proj", k, 2 * n),
        (EX + "situ.cast_back", 2 * n, n),
        (EX + "down_proj", n, 16 * k),
        (EX + "combine", 16 * k, k),
        ("routed_norm.affine", k, k),
        ("routed_up_proj", k, h),
        ("shared.gate_proj", h, 2 * shared),
        ("shared.situ.cast_back", 2 * shared, shared),
        ("shared.down_proj", shared, h),
        ("merge", 2 * h, h),
    ]
    if not alias:
        entries.insert(6, (EX + "combine", k, k))
    return [
        dict(
            owner=owner,
            read_bytes=r,
            write_bytes=w,
            operation="finalize_copy" if not alias and i == 6 else owner,
        )
        for i, (owner, r, w) in enumerate(entries)
    ]


def trace_moe(ir: WorkloadIR, phase: str) -> dict[str, list[str]]:
    base = phase + ".layer."
    groups: dict[str, list[str]] = defaultdict(list)
    for node in ir.nodes:
        if node.kind == "operator" and node.id.startswith(base):
            idx, site, leaf = node.id.removeprefix(base).split(".", 2)
            if site == "ffn" and idx != "000":
                groups[idx].append(leaf)
    inputs: dict[str, set[str]] = defaultdict(set)
    shapes = {}
    for t in ir.tensors:
        if t.producer:
            shapes[t.producer] = t.shape.value
            for c in t.consumers:
                inputs[c].add(t.producer)
    checks = {
        "router.projection": [896],
        "routed_down_proj": [3584],
        EX + "dispatch": [16, 3584],
        EX + "gate_proj": [16, 3072],
        EX + "up_proj": [16, 3072],
        EX + "situ.cast_back": [16, 3072],
        EX + "down_proj": [16, 3584],
        EX + "weighted": [16, 3584],
        EX + "combine": [3584],
        "routed_norm.affine": [3584],
        "routed_up_proj": [7168],
        "shared.gate_proj": [6144],
        "shared.up_proj": [6144],
        "shared.situ.cast_back": [6144],
        "shared.down_proj": [7168],
        "merge": [7168],
    }
    rows = {}
    for i in range(1, 93):
        idx = f"{i:03d}"
        layer = base + idx + "."
        p = layer + "ffn."
        leaves = groups.pop(idx, [])
        if (
            len(leaves) != 59
            or len(set(leaves)) != 59
            or any(shapes.get(p + name) != [1, 1, *shape] for name, shape in checks.items())
        ):
            raise ValueError("unexpected MoE shape or membership")
        for name in ("router.projection", "routed_down_proj", "shared.gate_proj", "shared.up_proj"):
            if inputs[p + name] != {layer + "pre_ffn.cast_back"}:
                raise ValueError("shared and routed branches must use original input")
        for name, parents in {
            EX + "dispatch": ["routed_down_proj", "router.topk"],
            EX + "gate_proj": [EX + "dispatch", EX + "gate_format"],
            EX + "up_proj": [EX + "dispatch", EX + "up_format"],
            EX + "down_proj": [EX + "situ.cast_back", EX + "down_format"],
            "routed_norm.normalize": [EX + "combine", "routed_norm.rsqrt"],
            "routed_norm.affine": ["routed_norm.normalize"],
            EX + "weight_view": ["router.runtime_routing"],
            EX + "weighted": [EX + "down_proj", EX + "weight_view"],
            EX + "combine": [EX + "weighted", "router.topk"],
            "routed_norm.square": [EX + "combine"],
            "routed_up_proj": ["routed_norm.affine"],
            "shared.down_proj": ["shared.situ.cast_back"],
            "merge": ["shared.down_proj", "routed_up_proj"],
        }.items():
            if inputs[p + name] != {p + parent for parent in parents}:
                raise ValueError("unexpected MoE inputs: " + name)
        if inputs[layer + "residual.add"] != {
            p + "merge",
            layer + "attention_prefix." + ("reset" if i % 12 == 0 else "add"),
        }:
            raise ValueError("unexpected AttnRes consumer")
        rows[p] = leaves
    if groups:
        raise ValueError("unclaimed MoE layers")
    return rows
