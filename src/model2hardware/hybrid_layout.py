"""Pure F06 state and group checks shared by offline audits and the v6 plan."""

from collections import defaultdict
from math import prod
from typing import Any

from model2hardware.contracts import Storage, Tensor, WorkloadIR

Row = dict[str, Any]


def state_row(layer: int, name: str, history: int, store: Storage, aliases: list[Tensor]) -> Row:
    prefix = store.id.removesuffix(".storage")
    if name == "latent_kv":
        before_shape = [1, history, 576]
        after_shape = stored = [1, history + 1, 576]
        dtype, reader = "BF16", "cache_append"
    elif name == "conv_history":
        before_shape = after_shape = [1, 3, 96, 128, 3]
        stored = [3, 36864]
        dtype, reader = "BF16", "convolution.window"
    elif name == "recurrent":
        before_shape = after_shape = [1, 96, 128, 128]
        stored = [96, 128, 128]
        dtype, reader = "FP32", "recurrence.state_float"
    else:
        raise ValueError("unexpected state")
    values = {t.id: t for t in aliases}
    before = values.get(prefix + ".before")
    after = values.get(prefix + "_write.out")
    amount = prod(stored) * (2 if dtype == "BF16" else 4)
    capacity = store.capacity
    if (
        len(aliases) != 2
        or before is None
        or after is None
        or before.role != "state_input"
        or after.role != "state_output"
        or before.producer is not None
        or after.producer != prefix + "_write"
        or before.consumers != [prefix.rsplit(".", 1)[0] + "." + reader]
        or after.consumers
        or before.shape.value != before_shape
        or after.shape.value != after_shape
        or before.stored_shape.value != (before_shape if name == "latent_kv" else stored)
        or after.stored_shape.value != stored
        or any(t.storage_id != store.id or t.storage_dtype.value != dtype for t in aliases)
        or store.category != "persistent_state"
        or capacity.status != "incomplete"
        or capacity.value is not None
        or capacity.known_subtotal != amount
    ):
        raise ValueError("invalid active state: " + store.id)
    return dict(
        layer=layer,
        state=name,
        storage_id=store.id,
        dtype=dtype,
        active_bytes=amount,
        allocated_bytes=None,
    )


def active_states(ir: WorkloadIR, config: Row, phase: str, history: int) -> list[Row]:
    linear = config["linear_attn_config"]
    kda = set(linear["kda_layers"])
    mla = set(linear["full_attn_layers"])
    if len(kda) != 69 or len(mla) != 24 or kda | mla != set(range(1, 94)):
        raise ValueError("unexpected layer partition")
    stores = {s.id: s for s in ir.storages if s.category == "persistent_state"}
    if len(stores) != sum(s.category == "persistent_state" for s in ir.storages):
        raise ValueError("duplicate persistent storage")
    aliases: dict[str, list[Tensor]] = defaultdict(list)
    for tensor in ir.tensors:
        if tensor.storage_id in stores:
            aliases[tensor.storage_id].append(tensor)
        elif tensor.role in ("state_input", "state_output"):
            raise ValueError("unbound state")
    writers = {n.id for n in ir.nodes if n.operator == "state_write"}
    rows = []
    for i in range(93):
        for name in ("conv_history", "recurrent") if i + 1 in kda else ("latent_kv",):
            prefix = f"{phase}.layer.{i:03d}.attention.{name}"
            sid = prefix + ".storage"
            if sid not in stores or prefix + "_write" not in writers:
                raise ValueError("missing state: " + sid)
            rows.append(state_row(i, name, history, stores.pop(sid), aliases[sid]))
    if stores:
        raise ValueError("unclaimed persistent storage")
    return rows


def round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def manager_geometry(initial: int, state_alignment: int) -> tuple[int, int]:
    """Only the bounded pre-alignment branch in F06-B §5."""
    if (
        type(initial) is not int
        or initial not in range(16, 129, 16)
        or type(state_alignment) is not int
        or state_alignment not in (1, 16)
    ):
        raise ValueError("outside the audited hybrid alignment conditions")
    state = sum(round_up(size, state_alignment) for size in (3 * 36864 * 2, 96 * 128 * 128 * 4))
    base = max(initial, 16, 128)
    tokens = round_up(state, base * 1152) // 1152
    return max(initial, round_up(tokens, 16)), state


def groups(kda: list[int], mla: list[int]) -> list[tuple[str, list[int]]]:
    if (
        len(kda) != 69
        or len(mla) != 24
        or sorted(kda + mla) != list(range(93))
        or kda != sorted(kda)
        or mla != sorted(mla)
    ):
        raise ValueError("expected the ordered K3 layer partition")
    small, large = sorted((len(kda), len(mla)))
    width = large if large * 2 < small * 3 else small
    result: list[tuple[str, list[int]]] = []
    for kind, layers in (("KDA", kda), ("MLA", mla)):
        count = (len(layers) + width - 1) // width
        result.extend((kind, layers[i::count]) for i in range(count))
    return result


def plan(tokens: int, kda: list[int], mla: list[int]) -> Row:
    if type(tokens) is not int or tokens < 1:
        raise ValueError("expected positive updated token count")
    # All covered pre-alignment choices must yield the same geometry.
    geometries = {manager_geometry(b, a) for b in range(16, 129, 16) for a in (1, 16)}
    ((page_tokens, state),) = geometries
    page = page_tokens * 1152
    partitions = groups(kda, mla)
    width = max(len(ids) for _, ids in partitions)
    stride = width * page
    details: list[Row] = []
    for index, (kind, ids) in enumerate(partitions):
        recurrent = kind == "KDA"
        count = len(ids)
        blocks = 1 if recurrent else (tokens + page_tokens - 1) // page_tokens
        active = count * (state if recurrent else tokens * 1152)
        padding = count * (page - state) if recurrent else 0
        tail = 0 if recurrent else count * (blocks * page_tokens - tokens) * 1152
        holes = (width - count) * page * blocks
        if active + padding + tail + holes != blocks * stride:
            raise ValueError("group accounting does not reconcile")
        details.append(
            dict(
                case_group=index,
                kind=kind,
                layers=ids,
                request_blocks=blocks,
                active_bytes=active,
                kda_padding_bytes=padding,
                mla_tail_bytes=tail,
                unused_layer_bytes=holes,
                request_block_bytes=blocks * stride,
            )
        )
    totals = {
        key: sum(row[key] for row in details)
        for key in (
            "request_blocks",
            "active_bytes",
            "kda_padding_bytes",
            "mla_tail_bytes",
            "unused_layer_bytes",
            "request_block_bytes",
        )
    }
    return dict(
        selected=False,
        initial_block_token_cases=list(range(16, 129, 16)),
        state_alignment_byte_cases=[1, 16],
        manager_block_tokens=page_tokens,
        kernel_block_tokens=None,
        layer_page_bytes=page,
        block_bytes=stride,
        groups=details,
        **totals,
        null_block_id=0,
        null_block_bytes=stride,
        request_and_null_bytes=totals["request_block_bytes"] + stride,
        deployment_max_tokens=None,
        pool_budget_bytes=None,
        pool_blocks=None,
        allocated_pool_bytes=None,
        free_blocks=None,
    )
