"""F08-D. Reconcile active metadata in pinned v7 graphs without adding charges."""

from collections import Counter
from pathlib import Path

from model2hardware.activation_conditions import verify_activation_conditions
from model2hardware.addressing_consumer import verify_metric
from model2hardware.addressing_producer import producer_rows
from model2hardware.contracts import Artifact, Metric
from model2hardware.hybrid_conditions import verify_hybrid_conditions
from model2hardware.hybrid_layout import plan
from model2hardware.kimi3 import _layer_kinds
from model2hardware.linear_path_sources import addressing_sources
from model2hardware.operator_coverage import Row, load_reference
from model2hardware.snapshots import load_kimi3_sources


def excluded() -> list[Row]:
    """Source-level extents only. None are part of the active-row credit."""
    entries = (
        ("persistent_ids", "block_table.py:125-158", "4*D", "D scheduled INT32 IDs"),
        ("staged_uva", "buffer_utils.py:301-368", "16*W+4*D", "W nonempty writes plus contents"),
        ("num_blocks_uva", "block_table.py:72-78,146-158", "16*M", "full group counts on apply"),
        ("query_start_h2d", "model_runner.py:1530-1540", "4*(M+1)", "full INT32 prefix array"),
        ("idx_mapping_h2d", "model_runner.py:1473-1479", None, "INT64 destination only"),
        ("seq_lens_tail", "input_batch.py:357-411", "4*(L-1)", "unused length rows"),
        ("table_clear", "block_table.py:178-212,293-303", "4*(B-1)*sum(C)", "padded or dirty rows"),
        ("slot_pad", "block_table.py:229-260,354-366", "32*(T-1)", "remaining INT64 slots"),
        (
            "gather_descriptors",
            "block_table.py:99-123,293-310",
            "4*(8+8+8)",
            "src/dst pointers and stride",
        ),
        (
            "slot_descriptors",
            "block_table.py:99-123,368-375",
            "4*(8+8+4+1)",
            "pointer, stride, size, bool",
        ),
    )
    return [
        dict(
            item=name,
            source="vllm/v1/worker/gpu/" + path,
            extent_bytes=formula,
            condition=note,
            actual_transfer_bytes=None,
            credited=False,
        )
        for name, path, formula, note in entries
    ]


def field_rows(phase: str, history: int, case: Row) -> list[Row]:
    if type(history) is not int or history < 0 or case["manager_block_tokens"] != 5760:
        raise ValueError("invalid addressing geometry")
    pages = 1 + history // 5760
    groups = case["groups"]
    if (
        case["request_blocks"] != 3 + pages
        or len(groups) != 4
        or sorted(i for group in groups for i in group["layers"]) != list(range(93))
    ):
        raise ValueError("invalid block partition")
    owner = phase + ".metadata.addressing"
    rows = []
    for r in producer_rows(owner, 3 + pages, 4):
        rows.append(
            dict(
                side="producer",
                owner=owner,
                boundary=r["boundary"],
                field=r["field"],
                direction=r["direction"],
                credited_bytes=r["size_bytes"],
            )
        )
    for group in groups:
        kda = group["kind"] == "KDA"
        if (
            group["kind"] not in ("KDA", "MLA")
            or len(group["layers"]) != (23 if kda else 24)
            or group["request_blocks"] != (1 if kda else pages)
        ):
            raise ValueError("invalid addressing group")
        fields = (
            (
                ("convolution.window", "causal_conv1d_update", "state_indices", 4),
                ("recurrence.state_float", "fused_recurrent_kda_packed_decode", "state_indices", 4),
            )
            if kda
            else (
                ("cache_append", "mla_insert", "slot_mappings", 8),
                ("cache_read", "decode_attention_fwd", "input_block_tables", 4 * pages),
                ("cache_read", "decode_attention_fwd", "seq_lens", 4),
            )
        )
        for i in group["layers"]:
            for name, boundary, field, size in fields:
                rows.append(
                    dict(
                        side="consumer",
                        owner=f"{phase}.layer.{i:03d}.attention." + name,
                        boundary=boundary,
                        field=field,
                        direction="read",
                        credited_bytes=size,
                    )
                )
    if (
        len(rows) != 224
        or len({(r["owner"], r["boundary"], r["direction"], r["field"]) for r in rows}) != 224
    ):
        raise ValueError("duplicate or missing field")
    return rows


def reconcile(data: Artifact, rows: list[Row]) -> Row:
    if data.analysis is None:
        raise ValueError("missing analysis")
    meta = data.scenario.id + ".decode.metadata."
    owner = meta + "addressing"
    nodes = {n.id: n for n in data.ir.nodes}
    tensors = {t.id: t for t in data.ir.tensors}
    metrics: dict[tuple[str, str], Metric] = {
        (r.node_id, r.name): r.metric for r in data.analysis.metrics
    }
    control = tensors[owner + ".out"]
    controls = {
        r["owner"] for r in rows if r["owner"].endswith((".convolution.window", ".cache_append"))
    }
    if (
        nodes[owner].operator != "unexpanded.cache_addressing"
        or nodes[owner].support != "unsupported"
        or nodes[owner].parent_id != meta.rstrip(".")
        or control.producer != owner
        or len(control.consumers) != 93
        or set(control.consumers) != controls
        or {t.id for t in tensors.values() if owner in t.consumers}
        != {meta + "position.out", meta + "length.out"}
        or nodes[meta + "length"].operator != "add_scalar"
        or metrics[meta + "length", "special_operations"].value != 1
        or any(
            metrics[owner, m].status != "unknown" for m in ("macs", "flops", "special_operations")
        )
    ):
        raise ValueError("addressing boundary mismatch")
    for name, op in (("position", "identity"), ("length", "add_scalar")):
        if (
            nodes[meta + name].operator != op
            or tensors[meta + name + ".out"].consumers != [owner]
            or meta + name not in tensors[meta + "history.out"].consumers
        ):
            raise ValueError("invalid position or length producer")
    totals: Counter[tuple[str, str]] = Counter()
    for r in rows:
        totals[r["owner"], r["direction"]] += r["credited_bytes"]
    history = data.scenario.history_tokens
    consumer = 0
    for (key, direction), amount in totals.items():
        extra = 0
        if key.endswith(".convolution.window"):
            extra = 221184
        elif key.endswith(".recurrence.state_float"):
            extra = 6291456
        elif key.endswith(".cache_read"):
            extra = (history + 1) * 1152
        if key != owner:
            consumer += amount
            verify_metric(metrics[key, "logical_write"], 0)
        verify_metric(
            metrics[key, "logical_" + direction],
            amount + extra,
            partial=key == owner or key.endswith(".cache_read"),
        )
    read, write = totals[owner, "read"], totals[owner, "write"]
    pages = 1 + history // 5760
    if (read, write, consumer) != (96 + 4 * pages, 56 + 4 * pages, 744 + 24 * (4 * pages + 4)):
        raise ValueError("invalid active-row totals")
    return dict(
        owner=owner,
        control_edges=len(controls),
        producer_read_bytes=read,
        producer_write_bytes=write,
        consumer_read_bytes=consumer,
        active_read_bytes=read + consumer,
        active_write_bytes=write,
        total_read_bytes=None,
        total_write_bytes=None,
        product_support=nodes[owner].support,
        product_length_additions=metrics[meta + "length", "special_operations"].value,
        product_read_status=metrics[owner, "logical_read"].status,
        product_write_status=metrics[owner, "logical_write"].status,
        product_macs=metrics[owner, "macs"].value,
        product_flops=metrics[owner, "flops"].value,
        product_special_operations=metrics[owner, "special_operations"].value,
        address_integer_operations=None,
    )


def audit(path: Path, root: Path = Path("sources")) -> Row:
    data, identity = load_reference(path)
    verify_activation_conditions(root)
    verify_hybrid_conditions(root)
    receipt = addressing_sources(root)
    kinds = _layer_kinds(load_kimi3_sources(root).text_config)
    kda = [i for i, (kind, _) in enumerate(kinds) if kind == "KDA"]
    mla = [i for i, (kind, _) in enumerate(kinds) if kind == "MLA"]
    case = plan(identity["history"] + 1, kda, mla)
    rows = field_rows(data.scenario.id + ".decode", identity["history"], case)
    return dict(
        scope="F08-D",
        **identity,
        product_updated=False,
        source_receipt=receipt,
        mla_pages=case["request_blocks"] - 3,
        request_blocks=case["request_blocks"],
        addressing_steps=dict(
            position="S",
            length="S+1 (credited to metadata.length)",
            enabled_slot=(
                "block_table[S // group_block_size] * group_block_size + S % group_block_size"
            ),
            disabled_slot="PAD_ID",
            kda_state="column 0 of group input_block_tables, not slot_mappings",
        ),
        evidence="docs/M2_F08_OPERATOR_COVERAGE_SPEC.md#7-f08-d",
        conditions=[
            "one real request, one token, CP=1, no sliding window, non-FULL",
            "four groups, no page splitting, no extra blocks, no speculative tokens",
        ],
        summary=reconcile(data, rows),
        fields=rows,
        excluded=excluded(),
        variables=dict(
            D="staged IDs",
            W="nonempty group writes",
            M="max requests",
            L="length buffer rows",
            B="max(padded requests, prior dirty rows)",
            C="per-group table strides",
            T="slot buffer columns",
        ),
    )
