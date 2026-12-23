"""F05-I02: attach ordinary cold-load parameters after validating inherited regions."""

from collections import defaultdict
from dataclasses import dataclass
from math import prod
from typing import Any

from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import Evidence, KnownText, Metric, Shape, Storage, WorkloadIR
from model2hardware.parameter_layout import KNOWN, WIDTH, check_config, layout, ordinary_uses
from model2hardware.runtime_profile import WEIGHTS_SPEC, RuntimeBaseline
from model2hardware.weight_binding import weight_bindings
from model2hardware.weight_conditions import WEIGHTS_MANIFEST_SHA256
from model2hardware.weight_reads import WeightRead, register

FORMULA_VERSION = "m2-resource-9-base-weights"
FORMULA = WEIGHTS_SPEC + "#3-唯一存储与归属"
SCOPE = "普通权重按冷加载基础参数去重，融合切片共用整份容量；额外驻留副本未知。"


@dataclass(frozen=True)
class BaseWeights:
    phase: str
    profile: RuntimeBaseline
    config: dict[str, Any]
    checkpoint: Checkpoint


def _parameters(plan: BaseWeights, ir: WorkloadIR) -> list[dict[str, Any]]:
    plan.profile.validate()
    if not plan.profile.is_weights:
        raise ValueError("base weights require v5")
    check_config(plan.config)
    parts = []
    weights = {t.id: t for t in ir.tensors if t.role == "weight"}
    for binding in weight_bindings(plan.config, plan.phase):
        if binding.tensor is not None:
            t = weights.pop(binding.tensor, None)
            if t is None or t.producer is not None or t.shape.value != list(binding.logical_shape):
                raise ValueError("unexpected logical weight")
        for part in binding.parts:
            if part.experts:
                continue
            entry = plan.checkpoint.entries.get(part.name)
            if (
                entry is None
                or entry.name != part.name
                or entry.header not in plan.checkpoint.files
            ):
                raise ValueError("missing base parameter: " + part.name)
            parts.append(
                dict(
                    tensor=binding.tensor,
                    source=part.name,
                    count=1,
                    checkpoint_bytes=entry.nbytes,
                    formats=[dict(dtype=entry.dtype, shape=list(entry.shape))],
                )
            )
    if weights:
        raise ValueError("unbound v5 weight")
    return layout(plan.phase, parts)


def _slices(row: dict[str, Any]) -> list[tuple[int, list[int]]]:
    shape = row["shape"]
    if len(row["tensors"]) <= 1:
        return [(0, shape)]
    starts = row["row_offsets"]
    return [
        (start, [end - start, *shape[1:]])
        for start, end in zip(starts, starts[1:] + shape[:1], strict=True)
    ]


def apply_base_weights(
    ir: WorkloadIR,
    plan: BaseWeights,
    extras: dict[str, set[str]],
    *,
    reads: dict[str, WeightRead] | None = None,
) -> set[str]:
    """Validate old ownership before swapping storage IDs. Retain validated use slices."""
    rows = _parameters(plan, ir)
    tensors = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    ops = {n.id: n.operator for n in ir.nodes}
    first = plan.phase + ".layer.000"
    if first not in ops or len(stores) != len(ir.storages) or len(tensors) != len(ir.tensors):
        raise ValueError("invalid base parameter graph")
    aliases: dict[str, set[str]] = defaultdict(set)
    for t in ir.tensors:
        aliases[t.storage_id].add(t.id)
    expected = {t.id + ".storage" for t in ir.tensors if t.role == "weight"}
    copies = {
        r["parameter"].removesuffix(".weight") + ".runtime.decode_weight"
        for r in rows
        if r["family"] in ("conv1d", "kda_norm")
    }
    if {k for k, s in stores.items() if s.category == "weight"} != expected | copies:
        raise ValueError("stale or missing weight storage")
    old_ids = expected | copies
    owned = {(owner, sid) for owner, ids in extras.items() for sid in ids if sid in old_ids}
    if owned != {(sid.removesuffix(".runtime.decode_weight"), sid) for sid in copies}:
        raise ValueError("unexpected extra ownership")
    for key, t in tensors.items():
        if t.role == "weight" and ".selected_experts." in key:
            bank = key + ".storage"
            if (
                t.storage_id != bank
                or aliases[bank] != {key}
                or stores[bank].capacity.status != "unknown"
            ):
                raise ValueError("unexpected expert storage")
    for sid in copies:
        c = stores[sid].capacity
        if aliases[sid] or c.status != "known" or c.value != 0:
            raise ValueError("unexpected KDA decode copy")
    removed: set[str] = set()
    replacements: dict[str, Storage] = {}
    changes: dict[str, tuple[str, list[int], str, Evidence]] = {}
    unused = set()
    for row in rows:
        keys = row["tensors"]
        sid = row["parameter"] + ".storage"
        family = row["family"]
        dtype = row["dtype"]
        size = row["payload_bytes"]
        uses = ordinary_uses(row, tensors, ops)
        if reads is not None:
            for owner, amount in uses.items():
                register(reads, owner, WeightRead(family, sid, amount))
        if family in KNOWN:
            (key,) = keys
            t = tensors[key]
            allowed = {key}
            if family == "kv_b_proj":
                prefix = key.removesuffix("kv_b_weight")
                allowed.update(prefix + v + ".out" for v in ("w_uk", "w_uv"))
                if sorted(t.consumers) != [prefix + "w_uk", prefix + "w_uv"]:
                    raise ValueError("invalid MLA consumers")
            cap = stores[sid].capacity
            if (
                t.storage_id != sid
                or aliases[sid] != allowed
                or t.storage_dtype.value != dtype
                or t.stored_shape.value != row["shape"]
                or cap.status != "known"
                or cap.value != size
            ):
                raise ValueError("existing weight charge mismatch: " + key)
            continue
        if sid in replacements or (sid in stores and keys != [row["parameter"]]):
            raise ValueError("base storage collision: " + sid)
        evidence = Evidence(
            status="conditional",
            reference=FORMULA,
            explanation=f"冷加载基础参数 {sid}，{row['shape']} {dtype}，{size} B。"
            f"来源 {row['sources']}，起始行 {row['row_offsets']}。"
            + ("首层无 Decode 消费者，容量挂在层上。" if not keys else "仅计参数本体。"),
            assumptions=[
                f"profile SHA-256={plan.profile.sha256}",
                f"F05 条件 SHA-256={WEIGHTS_MANIFEST_SHA256}",
                SCOPE,
            ],
        )
        replacements[sid] = Storage(
            id=sid,
            category="weight",
            capacity=Metric(
                unit="B",
                status="known",
                value=size,
                reason=None,
                known_subtotal=None,
                formula_ref=FORMULA,
                evidence=evidence,
            ),
        )
        if not keys:
            unused.add(sid)
            continue
        for key, (offset, shape) in zip(keys, _slices(row), strict=True):
            t = tensors[key]
            old = key + ".storage"
            if (
                old in removed
                or t.storage_id != old
                or aliases[old] != {key}
                or stores[old].capacity.status != "unknown"
                or t.storage_dtype.value is not None
                or t.stored_shape.value is not None
                or prod(t.shape.value or []) != prod(shape)
            ):
                raise ValueError("invalid prior weight or slice: " + key)
            removed.add(old)
            detail = evidence.model_copy(
                update={
                    "explanation": evidence.explanation
                    + f" 本成员行范围 [{offset}, {offset + shape[0]})，"
                    f"切片 {prod(shape) * WIDTH[dtype]} B。"
                }
            )
            changes[key] = (sid, shape, dtype, detail)
    if len(unused) != 2 or len(replacements) != 1513 or len(removed) != 1997:
        raise ValueError("incomplete ordinary parameter ownership")
    for key, (sid, shape, dtype, detail) in changes.items():
        t = tensors[key]
        t.storage_id = sid
        t.stored_shape = Shape(value=shape, reason=None)
        t.storage_dtype = KnownText(value=dtype, reason=None)
        t.evidence.append(detail)
    ir.storages = [s for s in ir.storages if s.id not in removed] + list(replacements.values())
    extras.setdefault(first, set()).update(unused)
    return set(replacements)
