"""F05-I03: replace logical expert banks by shared packed and scale storages."""

from collections import Counter, defaultdict
from typing import Any

from model2hardware.base_weights import BaseWeights
from model2hardware.contracts import Evidence, KnownText, Metric, Shape, Storage, WorkloadIR
from model2hardware.expert_parameters import (
    EXPERTS,
    HIDDEN,
    INTER,
    banks,
    check_selection_ir,
    inventory,
    verify_config,
)
from model2hardware.runtime_profile import WEIGHTS_SPEC
from model2hardware.weight_binding import weight_bindings
from model2hardware.weight_conditions import WEIGHTS_MANIFEST_SHA256

FORMULA_VERSION = "m2-resource-10-expert-banks"
FORMULA = WEIGHTS_SPEC + "#3-唯一存储与归属"
SCOPE = "全部专家常驻，gate/up 共享 w13，down 使用 w2；packed 与 scale 分别去重，额外副本未知。"
MIXED = "MXFP4 逻辑矩阵由 INT32 packed 和 E8M0 scale 共同表示，无单一存储类型或形状。"


def apply_expert_weights(
    ir: WorkloadIR, plan: BaseWeights, extras: dict[str, set[str]]
) -> set[str]:
    """Use the verified snapshot, never the generated F05-A/B/C reports."""
    plan.profile.validate()
    if not plan.profile.is_weights or HIDDEN % 256 or INTER % 128:
        raise ValueError("expected v5 unpadded Marlin")
    verify_config(plan.config)
    parts = inventory(weight_bindings(plan.config, plan.phase), plan.checkpoint)
    return _attach(ir, plan.phase, banks(plan.phase, parts), extras, plan.profile.sha256)


def _attach(
    ir: WorkloadIR, phase: str, rows: list[dict[str, Any]], extras: dict[str, set[str]], digest: str
) -> set[str]:
    """Stage all replacements before mutating the graph. Validate each logical use once."""
    check_selection_ir(ir, phase)
    tensors = {t.id: t for t in ir.tensors}
    nodes = {n.id: n for n in ir.nodes}
    stores = {s.id: s for s in ir.storages}
    aliases = Counter(t.storage_id for t in ir.tensors)
    inputs: dict[str, list[str]] = defaultdict(list)
    for t in ir.tensors:
        for owner in t.consumers:
            inputs[owner].append(t.id)
    reserved = set().union(*extras.values())
    entries = {(r["layer"], r["parameter"]): r for r in rows}
    if len(entries) != len(rows) or len(stores) != len(ir.storages):
        raise ValueError("duplicate expert parameter or storage")
    removed: set[str] = set()
    added: dict[str, Storage] = {}
    changes: dict[str, tuple[str, str, str, Evidence]] = {}
    for layer in range(1, 93):
        ffn = f"{phase}.layer.{layer:03d}.ffn."
        root = ffn + "selected_experts."
        for group, roles in (("w13", ("gate", "up")), ("w2", ("down",))):
            handle = root + group + "_weight"
            packed = handle + ".storage"
            scale = handle + "_scale.storage"
            w = entries.pop((layer, group + "_weight"), None)
            s = entries.pop((layer, group + "_weight_scale"), None)
            if not w or not s:
                raise ValueError("missing packed or scale: " + handle)
            n, k = (2 * INTER, HIDDEN) if group == "w13" else (HIDDEN, INTER)
            if (
                w["shape"] != [EXPERTS, k // 16, n * 2]
                or w["dtype"] != "INT32"
                or s["shape"] != [EXPERTS, k // 32, n]
                or s["dtype"] != "float8_e8m0fnu"
                or w["bank_bytes"] != EXPERTS * n * k // 2
                or s["bank_bytes"] != EXPERTS * n * k // 32
            ):
                raise ValueError("invalid full-bank layout: " + handle)
            evidence = Evidence(
                status="conditional",
                reference=FORMULA,
                explanation=(
                    f"{'/'.join(roles)} 共用 {group}。" if len(roles) > 1 else "down 独占 w2。"
                )
                + f"{EXPERTS} 个专家，MXFP4 每 32 个值一个 scale。"
                f"packed {packed} INT32 {w['shape']}，{w['bank_bytes']} B。"
                f"scale {scale} E8M0 {s['shape']}，{s['bank_bytes']} B。"
                f"来源 {w['sources'] + s['sources']}。按全量驻留，与动态选中数量分开。",
                assumptions=[
                    f"profile SHA-256={digest}",
                    f"F05 条件 SHA-256={WEIGHTS_MANIFEST_SHA256}",
                    SCOPE,
                ],
            )
            for sid, entry in ((packed, w), (scale, s)):
                if sid in stores or sid in reserved or aliases[sid]:
                    raise ValueError("expert storage collision: " + sid)
                added[sid] = Storage(
                    id=sid,
                    category="weight",
                    capacity=Metric(
                        status="known",
                        value=entry["bank_bytes"],
                        unit="B",
                        reason=None,
                        known_subtotal=None,
                        formula_ref=FORMULA,
                        evidence=evidence,
                    ),
                )
            for role in roles:
                key = root + role + "_bank"
                owner = root + role + "_gather"
                t = tensors[key]
                old = key + ".storage"
                prior = stores.get(old)
                if (
                    prior is None
                    or prior.category != "weight"
                    or prior.capacity.status != "unknown"
                    or old in reserved
                    or t.storage_id != old
                    or aliases[old] != 1
                    or t.role != "weight"
                    or t.producer is not None
                    or t.stored_shape.value is not None
                    or t.storage_dtype.value is not None
                    or nodes[owner].parent_id != root[:-1]
                    or tensors[owner + ".out"].producer != owner
                    or sorted(inputs[owner]) != sorted([key, ffn + "router.topk.out"])
                    or extras.get(owner)
                ):
                    raise ValueError("unexpected expert ownership: " + key)
                removed.add(old)
                changes[key] = (owner, packed, scale, evidence)
    if (
        entries
        or {
            sid
            for sid in stores
            if ".selected_experts." in sid and stores[sid].category == "weight"
        }
        != removed
    ):
        raise ValueError("unclaimed expert storage")
    for key, (owner, packed, scale, evidence) in changes.items():
        t = tensors[key]
        t.storage_id = packed
        t.stored_shape = Shape(value=None, reason=MIXED)
        t.storage_dtype = KnownText(value=None, reason=MIXED)
        t.evidence.append(evidence)
        nodes[owner].evidence.append(evidence)
        extras[owner] = {scale}
    ir.storages = [s for s in ir.storages if s.id not in removed] + list(added.values())
    return set(added)
