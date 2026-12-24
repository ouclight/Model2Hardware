"""Shared KIMI AttnRes schedule and graph boundaries, independent of access plans."""

from collections import defaultdict
from typing import Any

from model2hardware.contracts import WorkloadIR

Row = dict[str, Any]
VECTOR = 7168 * 2
FAMILIES = {
    "pre_attention",
    "pre_ffn",
    "final_attnres",
    "residual",
    "attention_prefix",
    "block_write",
}


def call_schedule(layers: int, block_size: int) -> list[dict[str, Any]]:
    """Stock PP=1 forward, no auxiliary capture or specialized Decode."""
    if any(type(v) is not int or v <= 0 for v in (layers, block_size)):
        raise ValueError("invalid AttnRes schedule")
    calls = []
    for i in range(layers):
        reset = i % block_size == 0
        previous = (i + block_size - 1) // block_size
        calls.extend(
            [
                {
                    "layer_index": i,
                    "site": "pre_attention",
                    "num_blocks": previous,
                    "block_write_idx": i // block_size if reset else -1,
                    "delta_from": None if i == 0 else f"layer.{i - 1:03d}.mlp",
                },
                {
                    "layer_index": i,
                    "site": "pre_ffn",
                    "num_blocks": previous + int(reset),
                    "block_write_idx": -1,
                    "delta_from": None if reset else f"layer.{i:03d}.attention",
                },
            ]
        )
    calls.append(
        {
            "layer_index": None,
            "site": "final_attnres",
            "num_blocks": (layers + block_size - 1) // block_size,
            "block_write_idx": -1,
            "delta_from": f"layer.{layers - 1:03d}.mlp",
        }
    )
    return calls


def boundary(blocks: int, delta: bool, save: bool) -> dict[str, int]:
    """One valid BF16 row. Count external operands once, not Triton reloads."""
    if type(blocks) is not int or not 0 <= blocks <= 8 or (save and blocks == 8):
        raise ValueError("invalid block range")
    if type(delta) is not bool or type(save) is not bool:
        raise ValueError("expected delta/write flags")
    return dict(
        prefix_read=VECTOR,
        delta_read=VECTOR * delta,
        block_read=VECTOR * blocks,
        output_write=VECTOR,
        prefix_write=VECTOR * delta,
        block_write=VECTOR * save,
    )


def trace(ir: WorkloadIR, phase: str) -> list[Row]:
    """Resolve each logical leaf to one call before applying any traffic policy."""
    base = phase + "."
    groups: dict[str, list[str]] = defaultdict(list)
    for node in ir.nodes:
        if node.kind != "operator":
            continue
        parts = node.id.removeprefix(base).split(".")
        depth = 3 if parts[0] == "layer" else 1
        if parts[depth - 1] in FAMILIES:
            groups[base + ".".join(parts[:depth])].append(node.id)
    inputs: dict[str, set[str]] = defaultdict(set)
    shapes = {}
    for t in ir.tensors:
        if t.producer:
            shapes[t.producer] = t.shape.value
            for c in t.consumers:
                inputs[c].add(t.producer)
    blocks: list[str] = []
    prefix = base + "embedding.lookup"
    backing = prefix
    calls = []
    for step, call in enumerate(call_schedule(93, 12)):
        i, site = call["layer_index"], call["site"]
        parent = base if i is None else base + f"layer.{i:03d}."
        module = parent + site
        members = groups.pop(module, [])
        save = call["block_write_idx"] >= 0
        delta = None
        update = None
        reset = None
        if site == "pre_ffn":
            attn = parent + "attention.o_proj"
            if call["delta_from"] is None:
                reset = parent + "attention_prefix.reset"
                if inputs[reset] != {attn}:
                    raise ValueError("unexpected prefix reset")
                backing = attn
                prefix = reset
            else:
                update = parent + "attention_prefix.add"
                delta = attn
        elif call["delta_from"] is not None:
            prev = base + f"layer.{(93 if i is None else i) - 1:03d}."
            update = prev + "residual.add"
            delta = prev + ("ffn.down_proj" if i == 1 else "ffn.merge")
        if update and delta:
            if inputs[update] != {prefix, delta}:
                raise ValueError("unexpected prefix or delta")
            prefix = update
        source = module + (".sources" if blocks else ".prefix_only")
        if call["num_blocks"] != len(blocks) or inputs[source] != {*blocks, prefix}:
            raise ValueError("unexpected AttnRes sources")
        writer = parent + "block_write.copy" if save else None
        if writer and (inputs[writer] != {prefix} or call["block_write_idx"] != len(blocks)):
            raise ValueError("unexpected saved prefix")
        for sibling in (update, reset, writer):
            if sibling:
                if groups.pop(sibling.rsplit(".", 1)[0], []) != [sibling]:
                    raise ValueError("unaccounted sibling")
                members.append(sibling)
        owner = module + ".cast_back"
        if owner not in members or any(
            shapes.get(k) != [1, 1, 7168] for k in (owner, prefix, backing, delta, writer) if k
        ):
            raise ValueError("unexpected boundary shape")
        weights = []
        if blocks:
            weights.extend([module + ".score_norm.affine", module + ".score_product"])
        if i is not None:
            weights.append(module + ".output_norm.affine")
        if not set(weights) <= set(members):
            raise ValueError("missing weight owner")
        access = boundary(len(blocks), delta is not None, save)
        calls.append(
            dict(
                step=step,
                module=module,
                activation_owner=owner,
                prefix_backing=backing,
                delta_source=delta,
                inplace_update=update,
                reset_alias=reset,
                block_sources=list(blocks),
                saved_block=writer,
                weight_owners=weights,
                existing_weight_read_bytes=len(weights) * VECTOR,
                members=members,
                **access,
            )
        )
        if writer:
            blocks.append(writer)
    if (
        groups
        or len(blocks) != 8
        or inputs[base + "output.final_norm.square"] != {calls[-1]["activation_owner"]}
    ):
        raise ValueError("unclaimed leaves or invalid final boundary")
    return calls
