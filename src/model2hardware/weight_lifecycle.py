"""F05-C: conditional, unique weight payloads per single-token Decode step."""

from collections import Counter, defaultdict
from math import prod
from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact
from model2hardware.expert_layout import audit as expert_audit
from model2hardware.expert_parameters import EXPERTS, TOPK
from model2hardware.linear_path_sources import mla_sources, output_sources
from model2hardware.ordinary_layout import _from_inventory
from model2hardware.parameter_layout import ordinary_uses as ordinary_uses

Row = dict[str, Any]


def parameter(
    name: str,
    family: str,
    size: int,
    uses: dict[str, int],
    capacity: int | None = None,
    credit: int = 0,
    owners: list[str] | None = None,
) -> Row:
    required = sum(uses.values())
    if (
        size <= 0
        or required > size
        or any(n <= 0 for n in uses.values())
        or (not uses) != (family == "no_consumer")
        or capacity not in (None, size)
        or credit != (required if capacity else 0)
        or sorted(owners or []) != sorted(uses if credit else [])
    ):
        raise ValueError("invalid weight attribution: " + name)
    return dict(
        parameter=name,
        family=family,
        base_bytes=size,
        read_by_owner=uses,
        required_read_bytes=required,
        v4_capacity_bytes=capacity,
        v4_read_credit_bytes=credit,
        uncredited_capacity_bytes=size - (capacity or 0),
        uncredited_read_bytes=required - credit,
    )


def expert_parameter(phase: str, bank: Row) -> Row:
    prefix = f"{phase}.layer.{bank['layer']:03d}.ffn.selected_experts."
    name = bank["parameter"]
    roles = {"w13": ("gate", "up"), "w2": ("down",)}[name.split("_")[0]]
    size = bank["bank_bytes"]
    selected = bank["selected_payload_bytes"]
    if size % EXPERTS or selected * EXPERTS != size * TOPK or selected % len(roles):
        raise ValueError("invalid selected weight payload")
    uses = {prefix + role + "_gather": selected // len(roles) for role in roles}
    return parameter(prefix + name, "expert_" + bank["part"], size, uses)


def repack_stages(banks: list[Row]) -> list[Row]:
    """At return from conversion, all four new tensors precede the first replacement."""
    layers: dict[int, dict[str, int]] = defaultdict(dict)
    for bank in banks:
        layer = layers[bank["layer"]]
        name = bank["parameter"]
        if (
            name in layer
            or bank["load_dtype"] != "U8"
            or prod(bank["load_shape"]) != bank["bank_bytes"]
            or prod(bank["shape"]) * {"INT32": 4, "float8_e8m0fnu": 1}[bank["dtype"]]
            != bank["bank_bytes"]
        ):
            raise ValueError("invalid repack buffer")
        layer[name] = bank["bank_bytes"]
    stages = []
    for index, layer in sorted(layers.items()):
        if set(layer) != {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"}:
            raise ValueError("incomplete layer at replacement")
        size = sum(layer.values())
        stages.append(
            dict(
                layer=index,
                source_bytes=size,
                conversion_outputs_bytes=size,
                simultaneous_parameter_bytes=2 * size,
                post_replace_base_bytes=size,
                additional_repack_copy_bytes_after_release=0,
            )
        )
    return stages


def aggregate(
    rows: list[Row], parents: dict[str, str | None], scenario: str
) -> dict[str, dict[str, int]]:
    """Sum disjoint reads, union physical parameter IDs on every ancestor path."""
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    seen: set[str] = set()
    for r in rows:
        name = r["parameter"]
        if name in seen:
            raise ValueError("duplicate physical parameter")
        seen.add(name)
        charged: set[str] = set()
        uses = r["read_by_owner"] or {scenario + ".decode.layer.000": 0}
        for owner, amount in uses.items():
            node: str | None = owner
            path: set[str] = set()
            while node is not None:
                if node in path or node not in parents:
                    raise ValueError("invalid weight ancestry")
                path.add(node)
                c = totals[node]
                if node not in charged:
                    charged.add(node)
                    c["parameters"] += 1
                    c["base_bytes"] += r["base_bytes"]
                    c["uncredited_capacity_bytes"] += r["uncredited_capacity_bytes"]
                c["required_read_bytes"] += amount
                c["uncredited_read_bytes"] += amount if not r["v4_read_credit_bytes"] else 0
                parent = parents[node]
                if node != scenario and (not parent or not node.startswith(parent + ".")):
                    raise ValueError("misplaced weight consumer")
                node = parent
            if scenario not in path or scenario + ".decode" not in path:
                raise ValueError("weight outside Decode")
    for field in (
        "base_bytes",
        "required_read_bytes",
        "uncredited_capacity_bytes",
        "uncredited_read_bytes",
    ):
        if totals[scenario][field] != sum(r[field] for r in rows):
            raise ValueError("incorrect root charge")
    return {k: dict(v) for k, v in totals.items()}


def audit(artifact: Artifact, root: Path = Path("sources")) -> Row:
    a = expert_audit(artifact, root)
    b = _from_inventory(artifact, root, a)
    assert artifact.analysis is not None
    scenario = a["scenario"]
    phase = scenario + ".decode"
    ir = artifact.ir
    tensors = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    aliases = Counter(t.storage_id for t in ir.tensors)
    ops = {n.id: n.operator for n in ir.nodes}
    reads = {m.node_id: m.metric for m in artifact.analysis.metrics if m.name == "logical_read"}
    rows = []
    copies = []
    for r in b["parameters"]:
        uses = ordinary_uses(r, tensors, ops)
        rows.append(
            parameter(
                r["parameter"],
                r["family"],
                r["payload_bytes"],
                uses,
                r["v4_capacity_bytes"],
                r["v4_read_credit_bytes"],
                r["v4_read_owners"],
            )
        )
        if r["family"] in ("kda_norm", "conv1d"):
            copies.append(r["parameter"].removesuffix(".weight") + ".runtime.decode_weight")
    for bank in a["banks"]:
        row = expert_parameter(phase, bank)
        for owner in row["read_by_owner"]:
            key = owner.removesuffix("_gather") + "_bank"
            sid = key + ".storage"
            t = tensors[key]
            if (
                t.storage_id != sid
                or aliases[sid] != 1
                or t.producer is not None
                or stores[sid].capacity.status != "unknown"
                or reads[owner].status != "unknown"
            ):
                raise ValueError("unexpected existing expert charge or alias: " + key)
        rows.append(row)
    totals = aggregate(rows, {n.id: n.parent_id for n in ir.nodes}, scenario)
    summary = totals[scenario].copy()
    if (
        len(copies) != 138
        or len(set(copies)) != 138
        or summary["base_bytes"]
        != a["summary"]["expert_bank_bytes"] + b["summary"]["base_payload_bytes"]
        or summary["required_read_bytes"]
        != a["summary"]["selected_payload_bytes"]
        + b["summary"]["base_payload_bytes"]
        - 2 * 7168 * 2
        - (163840 - 1) * 7168 * 2
    ):
        raise ValueError("weight lifecycle totals disagree")
    return dict(
        scope="f05_c_conditional_unique_weight_payload_only",
        provenance=b["provenance"],
        config_sha256=b["config_sha256"],
        evidence=[*a["evidence"], b["gate_evidence"], mla_sources(root), output_sources(root)],
        assumptions=[
            *a["assumptions"],
            *b["assumptions"],
            "One valid token, full vocabulary projection, one use per distinct required slice",
            "Cold contiguous aligned same-device Marlin replacement, no reload or DCP",
            "Separate dense repack outputs, no external retention after replacement",
            "Logical shares only, without physical gather buffers or repeated kernel loads",
        ],
        lifecycle=dict(
            marlin_cold_load_by_layer=repack_stages(a["banks"]),
            loading_only=[
                "Marlin repack outputs before copy-back",
                "scale conversion and permutation",
            ],
            shared_views=["MLA W_UK_T and W_UV share kv_b", "KDA fused projection slices"],
            zero_decode_copy_storage_ids=copies,
            extra_resident_bytes=None,
            loading_peak_bytes=None,
            runtime_total_bytes=None,
            logical_weight_read_bytes=None,
        ),
        summary={
            **summary,
            "v4_capacity_bytes": b["summary"]["v4_capacity_bytes"],
            "v4_read_credit_bytes": b["summary"]["v4_read_credit_bytes"],
            "expert_selected_bytes": a["summary"]["selected_payload_bytes"],
        },
        nodes=totals,
        parameters=rows,
    )
