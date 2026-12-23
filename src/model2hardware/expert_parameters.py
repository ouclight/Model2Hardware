"""Shared K3 MXFP4 header, Marlin layout and dynamic expert selection checks."""

from math import prod
from typing import Any

from model2hardware.checkpoint import WIDTHS, Checkpoint
from model2hardware.contracts import WorkloadIR
from model2hardware.weight_binding import Binding, _validate_entry

EXPERTS = 896
TOPK = 16
HIDDEN = 3584
INTER = 3072


def marlin_layout(n: int, k: int, experts: int, selected: int) -> list[dict[str, Any]]:
    """One already aligned bank, N output channels and K reduction channels."""
    if (
        any(type(x) is not int or x <= 0 for x in (n, k, experts, selected))
        or selected > experts
        or n % 64
        or k % 32
    ):
        raise ValueError("invalid Marlin MXFP4 bank dimensions")
    rows = []
    for part, divisor, shape, dtype, width in (
        ("weight", 2, [experts, k // 16, n * 2], "INT32", 4),
        ("weight_scale", 32, [experts, k // 32, n], "float8_e8m0fnu", 1),
    ):
        initial = [experts, n, k // divisor]
        payload = prod(shape) * width
        if prod(initial) != payload:
            raise ValueError("repack size mismatch")
        rows.append(
            dict(
                part=part,
                load_shape=initial,
                load_dtype="U8",
                shape=shape,
                dtype=dtype,
                bank_bytes=payload,
                selected_payload_bytes=prod(shape[1:]) * width * selected,
            )
        )
    return rows


def verify_config(config: dict[str, Any]) -> None:
    expected = dict(
        num_experts=EXPERTS,
        num_experts_per_token=TOPK,
        routed_expert_hidden_size=HIDDEN,
        moe_intermediate_size=INTER,
        hidden_act="situ",
        first_k_dense_replace=1,
        moe_layer_freq=1,
        num_hidden_layers=93,
    )
    if any(type(config.get(k)) is not type(v) or config[k] != v for k, v in expected.items()):
        raise ValueError("outside K3 gated expert case")
    quant = config["quantization_config"]
    groups = list(quant["config_groups"].values())
    if quant["format"] != "mxfp4-pack-quantized" or len(groups) != 1:
        raise ValueError("unexpected expert format")
    weights = groups[0]["weights"]
    for key, value in dict(
        num_bits=4,
        group_size=32,
        scale_dtype="torch.uint8",
        strategy="group",
        symmetric=True,
        type="float",
    ).items():
        if type(weights.get(key)) is not type(value) or weights[key] != value:
            raise ValueError("unexpected MXFP4 group")


def inventory(bindings: list[Binding], checkpoint: Checkpoint) -> list[dict[str, Any]]:
    seen: set[str] = set()
    rows = []
    for binding in bindings:
        for part in binding.parts:
            names = part.names()
            total = 0
            headers = set()
            formats = set()
            for name in names:
                entry = checkpoint.entries.get(name)
                if (
                    name in seen
                    or entry is None
                    or entry.name != name
                    or entry.header not in checkpoint.files
                    or entry.nbytes != prod(entry.shape) * WIDTHS[entry.dtype]
                ):
                    raise ValueError("invalid or duplicate weight: " + name)
                _validate_entry(entry, part)
                seen.add(name)
                total += entry.nbytes
                headers.add(entry.header)
                formats.add((entry.dtype, entry.shape))
            rows.append(
                dict(
                    tensor=binding.tensor,
                    source=part.name,
                    count=len(names),
                    logical_shape=list(binding.logical_shape),
                    formats=[dict(dtype=d, shape=list(shape)) for d, shape in sorted(formats)],
                    checkpoint_bytes=total,
                    headers=sorted(headers),
                    transform=binding.transform,
                )
            )
    if seen != {k for k in checkpoint.entries if k.startswith("language_model.")}:
        raise ValueError("checkpoint inventory mismatch")
    return rows


def banks(phase: str, parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expert_parts = [r for r in parts if ".block_sparse_moe.experts." in r["source"]]
    remaining = {r["source"]: r for r in expert_parts}
    if len(remaining) != len(expert_parts):
        raise ValueError("duplicate expert part")
    result = []
    for layer in range(1, 93):
        prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts.{{expert}}."
        ir = f"{phase}.layer.{layer:03d}.ffn.selected_experts."
        for bank, n, k, inputs in (
            ("w13", 2 * INTER, HIDDEN, (("w1", "gate"), ("w3", "up"))),
            ("w2", HIDDEN, INTER, (("w2", "down"),)),
        ):
            for row in marlin_layout(n, k, EXPERTS, TOPK):
                suffix = "weight_packed" if row["part"] == "weight" else "weight_scale"
                sources = []
                for name, role in inputs:
                    key = prefix + name + "." + suffix
                    item = remaining.pop(key, None)
                    if (
                        not item
                        or item["tensor"] != ir + role + "_bank"
                        or item["count"] != EXPERTS
                        or item["checkpoint_bytes"] != row["bank_bytes"] // len(inputs)
                    ):
                        raise ValueError("expert mapping mismatch: " + key)
                    sources.append(key)
                result.append(
                    dict(layer=layer, parameter=bank + "_" + row["part"], sources=sources, **row)
                )
    if remaining:
        raise ValueError("unclaimed expert parts")
    return result


def check_selection_ir(ir: WorkloadIR, phase: str) -> None:
    """Shared top-k IDs must reach all three logical matrices, without fixed expert IDs."""
    tensors = {t.id: t for t in ir.tensors}
    nodes = {n.id: n for n in ir.nodes}
    for i in range(1, 93):
        root = f"{phase}.layer.{i:03d}.ffn."
        ids = tensors[root + "router.topk.out"]
        if (
            ids.shape.value != [1, 1, TOPK]
            or ids.storage_dtype.value != "INT32"
            or ids.producer != root + "router.topk"
            or nodes[ids.producer].operator != "topk_indices"
        ):
            raise ValueError("invalid top-k boundary")
        for role in ("gate", "up", "down"):
            prefix = root + "selected_experts." + role
            bank = tensors[prefix + "_bank"]
            gather = prefix + "_gather"
            cols, rows = (INTER, HIDDEN) if role == "down" else (HIDDEN, INTER)
            if (
                bank.consumers != [gather]
                or gather not in ids.consumers
                or nodes[gather].operator != "gather_weights"
                or bank.shape.value != [EXPERTS, cols, rows]
                or tensors[gather + ".out"].shape.value != [TOPK, cols, rows]
                or tensors[gather + ".out"].consumers != [prefix + "_format"]
                or nodes[prefix + "_format"].support != "unsupported"
            ):
                raise ValueError("unexpected expert bank selection: " + prefix)
