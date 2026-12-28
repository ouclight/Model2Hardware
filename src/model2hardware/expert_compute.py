"""F08-B conditional Marlin expert audit. No Artifact or metric updates."""

from collections import defaultdict
from pathlib import Path

from model2hardware.activation_conditions import verify_activation_conditions
from model2hardware.contracts import Artifact, Metric
from model2hardware.expert_parameters import (
    HIDDEN,
    INTER,
    TOPK,
    banks,
    check_selection_ir,
    inventory,
    verify_config,
)
from model2hardware.linear_path_sources import (
    expert_compute_sources,
    expert_layout_sources,
    expert_padding_sources,
    marlin_native_sources,
)
from model2hardware.operator_coverage import Row, load_reference
from model2hardware.snapshots import load_kimi3_sources
from model2hardware.weight_binding import weight_bindings


def counts(n: int, k: int, slots: int) -> dict[str, int]:
    """Scalar equivalents for one decode per selected weight, excluding tile repeats."""
    if min(n, k, slots) <= 0 or k % 32:
        raise ValueError("invalid MXFP4 group")
    elements = n * k * slots
    return dict(
        packed_bytes=elements // 2,
        scale_bytes=elements // 32,
        credited_macs=elements,
        credited_flops=2 * elements,
        conditional_rebias_multiplies=elements,
        conditional_scale_multiplies=elements,
    )


def pairs(data: Artifact, phase: str, layouts: list[Row]) -> list[Row]:
    if data.analysis is None:
        raise ValueError("missing analysis")
    check_selection_ir(data.ir, phase)
    tensors = {t.id: t for t in data.ir.tensors}
    nodes = {n.id: n for n in data.ir.nodes}
    stores = {s.id: s for s in data.ir.storages}
    remaining = set()
    for row in layouts:
        key = f"{phase}.layer.{row['layer']:03d}.ffn.selected_experts.{row['parameter']}.storage"
        s = stores[key]
        if key in remaining or s.category != "weight" or s.capacity.value != row["bank_bytes"]:
            raise ValueError("bank capacity mismatch: " + key)
        remaining.add(key)
    metrics: dict[str, dict[str, Metric]] = defaultdict(dict)
    for entry in data.analysis.metrics:
        if ".selected_experts." in entry.node_id:
            metrics[entry.node_id][entry.name] = entry.metric
    result = []
    for layer in range(1, 93):
        base = f"{phase}.layer.{layer:03d}.ffn.selected_experts."
        for role in ("gate", "up", "down"):
            down = role == "down"
            n, k = (HIDDEN, INTER) if down else (INTER, HIDDEN)
            bank = base + ("w2" if down else "w13")
            weight = bank + "_weight.storage"
            scale = bank + "_weight_scale.storage"
            prefix = base + role
            gather, fmt, proj = prefix + "_gather", prefix + "_format", prefix + "_proj"
            act = base + ("situ.cast_back.out" if down else "dispatch.out")
            formatted = tensors[fmt + ".out"]
            out = tensors[proj + ".out"]
            cost = counts(n, k, TOPK)
            read = metrics[gather]["logical_read"]
            if (
                tensors[prefix + "_bank"].storage_id != weight
                or formatted.producer != fmt
                or formatted.consumers != [proj]
                or formatted.shape.value != [TOPK, k, n]
                or proj not in tensors[act].consumers
                or nodes[proj].operator != "expert_batched_matmul"
                or out.producer != proj
                or out.shape.value != [1, 1, TOPK, n]
                or read.value is not None
                or read.known_subtotal != cost["packed_bytes"] + cost["scale_bytes"]
                or metrics[fmt]["flops"].value is not None
                or metrics[proj]["macs"].value != cost["credited_macs"]
                or metrics[proj]["flops"].value != cost["credited_flops"]
            ):
                raise ValueError("expert path mismatch: " + prefix)
            if role != "up":
                remaining.remove(weight)
                remaining.remove(scale)
            result.append(
                dict(
                    layer=layer,
                    role=role,
                    gather=gather,
                    format_node=fmt,
                    projection=proj,
                    activation=act,
                    weight_storage=weight,
                    scale_storage=scale,
                    logical_k=k,
                    logical_n=n,
                    selected=TOPK,
                    gemm_m=TOPK if down else 1,
                    gemm_n=n if down else 2 * n,
                    gemm_k=k,
                    gemm_topk=1 if down else TOPK,
                    product_support=nodes[fmt].support,
                    product_compute=out.compute_dtype.value,
                    product_accumulation=out.accumulation_dtype.value,
                    conditional_activation="BF16",
                    conditional_decoded_weight="BF16",
                    conditional_accumulation="FP32",
                    conditional_output_buffer="BF16",
                    conditional_topk_mul="BF16" if down else "not_applied",
                    **cost,
                )
            )
    if remaining:
        raise ValueError("unclaimed bank")
    return result


def audit(path: Path, root: Path = Path("sources")) -> Row:
    data, identity = load_reference(path)
    verify_activation_conditions(root)
    expert_layout_sources(root)
    expert_padding_sources(root)
    marlin_native_sources(root)
    native = expert_compute_sources(root)
    sources = load_kimi3_sources(root)
    if sources.checkpoint is None:
        raise ValueError("missing checkpoint metadata")
    config = sources.text_config
    verify_config(config)
    phase = data.scenario.id + ".decode"
    layouts = banks(phase, inventory(weight_bindings(config, phase), sources.checkpoint))
    rows = pairs(data, phase, layouts)
    totals = {key: sum(r[key] for r in rows) for key in counts(HIDDEN, INTER, TOPK)}
    return dict(
        scope="F08-B",
        **identity,
        source_receipt=native,
        evidence="docs/M2_F08_OPERATOR_COVERAGE_SPEC.md#5-f08-b",
        conditions=[
            "F07 v7 ordinary eager Marlin W4A16",
            "BF16 input, MXFP4 E2M1, E8M0 group 32, no zero points",
            "no hooks, no input weighting, no atomic add, FP32 reduce",
            "successful matching native specialization; one decode per selected scalar for counts",
        ],
        load_only=["INT32 repack", "scale permutation and conversion"],
        step="register decode and scale before MMA; no additional full BF16 bank credited",
        unknown=[
            "actual dispatch",
            "physical repeats and scratch traffic",
            "checkpoint scale values",
            "scale code 0 maps to zero; code 255 excluded from numeric proof",
        ],
        product_updated=False,
        summary=dict(
            pair_count=len(rows),
            bank_parts=len(layouts),
            resident_bytes=sum(r["bank_bytes"] for r in layouts),
            **totals,
        ),
        banks=layouts,
        pairs=rows,
    )
