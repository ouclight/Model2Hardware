"""Internal fused-boundary accounting, separate from ordinary Tensor AccessPlan.

Regions are produced from verified source/configuration, not deserialized input.
The compiler validates coverage before replacing any ordinary plan. No new IR
Tensor is invented for runtime-only buffers and no parent receives a region sum.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Literal

from model2hardware.contracts import Evidence, Metric, WorkloadIR

if TYPE_CHECKING:
    from model2hardware.resource_analysis import AccessPlan

REGION_SPEC = "docs/M2_RUNTIME_INTEGRATION_SPEC.md#融合区域的逻辑访问归属"


@dataclass(frozen=True)
class RegionMember:
    id: str
    parent: str
    operator: str
    inputs: tuple[str, ...]
    output: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class BoundaryAccess:
    buffer: str
    direction: Literal["read", "write"]
    start: int
    elements: int
    owner: str
    tensor_id: str | None
    element_bytes: int | None
    reason: str | None

    def __post_init__(self) -> None:
        if (
            not self.buffer
            or not self.owner
            or self.direction not in {"read", "write"}
            or type(self.start) is not int
            or self.start < 0
            or type(self.elements) is not int
            or self.elements <= 0
            or (
                self.element_bytes is not None
                and (type(self.element_bytes) is not int or self.element_bytes <= 0)
            )
            or (self.element_bytes is None and (not self.reason or not self.reason.strip()))
            or (self.element_bytes is not None and self.reason is not None)
        ):
            raise ValueError("invalid fused boundary access")

    @property
    def bytes(self) -> int | None:
        return None if self.element_bytes is None else self.elements * self.element_bytes


@dataclass(frozen=True)
class VerifiedAccessRegion:
    id: str
    root: str
    sibling: str
    members: tuple[RegionMember, ...]
    accesses: tuple[BoundaryAccess, ...]
    replaced_plan_ids: tuple[str, ...]
    profile_sha256: str
    source_url: str
    source_sha256: str
    source_symbol: str
    parameter_evidence: tuple[str, ...] = ()
    kind: Literal["recurrence", "convolution", "paired_recurrence"] = "recurrence"


def _metric(region: VerifiedAccessRegion, owner: str, direction: str) -> Metric:
    items = [a for a in region.accesses if a.owner == owner and a.direction == direction]
    unknown = [a for a in items if a.bytes is None]
    subtotal = sum(a.bytes or 0 for a in items)
    detail = (
        "; ".join(
            f"{a.buffer}[{a.start}:{a.start + a.elements}] "
            f"{a.bytes if a.bytes is not None else 'unknown'} B"
            + (f" ({a.reason})" if a.reason else "")
            for a in items
        )
        or "融合边界口径下无独立物化/访问；不是没有计算或硬件内部数据传递"
    )
    note = (
        f"region={region.id}; owner={owner}; direction={direction}; {detail}。"
        "边界每项唯一计费一次；不计 kernel 分块重复加载，不是 HBM 流量或实测。"
        "叶节点归属仅为记账规则，不表示 kernel 拆分。"
    )
    return Metric(
        value=None if unknown else subtotal,
        unit="B",
        status="incomplete" if unknown else "known",
        reason=note + " 存在未知边界；小计不是完整总量。" if unknown else None,
        known_subtotal=subtotal if unknown else None,
        formula_ref=REGION_SPEC
        if region.kind == "recurrence"
        else "docs/M2_F02_CONVOLUTION_SPEC.md#3-区域与唯一归属",
        evidence=Evidence(
            status="conditional",
            reference=region.source_url,
            explanation=note,
            assumptions=[
                "B=1、TP=1、Triton、单步非投机 Decode、有效正状态槽；仅已核验区域。",
                f"profile SHA-256={region.profile_sha256}",
                f"{region.source_symbol}; 固定来源 SHA-256={region.source_sha256}",
                *region.parameter_evidence,
            ],
        ),
    )


def compile_regions(
    ir: WorkloadIR,
    plans: dict[str, AccessPlan],
    regions: tuple[VerifiedAccessRegion, ...],
) -> tuple[dict[str, AccessPlan], dict[str, tuple[Metric, Metric]]]:
    """All-or-nothing compilation; ordinary plan reference validation stays unchanged."""
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    storages = {s.id: s for s in ir.storages}
    children: dict[str, set[str]] = {key: set() for key in nodes}
    inputs: dict[str, set[str]] = {key: set() for key in nodes}
    outputs: dict[str, set[str]] = {key: set() for key in nodes}
    for n in ir.nodes:
        if n.parent_id is not None:
            children[n.parent_id].add(n.id)
    for t in ir.tensors:
        for c in t.consumers:
            inputs[c].add(t.id)
        if t.producer is not None:
            outputs[t.producer].add(t.id)
    seen_regions: set[str] = set()
    covered: set[str] = set()
    removed: set[str] = set()
    metrics: dict[str, tuple[Metric, Metric]] = {}
    if any(r.kind != "recurrence" for r in regions):
        from model2hardware.conv_access import check_pairs

        check_pairs(regions, plans, nodes, tensors, storages, inputs)
    for region in regions:
        conv = region.kind == "convolution"
        members = {m.id for m in region.members}
        if (
            not members
            or region.id in seen_regions
            or members & covered
            or len(members) != len(region.members)
            or region.root not in nodes
            or nodes[region.root].kind != "module"
            or region.sibling not in nodes
            or nodes[region.sibling].parent_id != nodes[region.root].parent_id
            or nodes[region.sibling].operator != "state_write"
        ):
            raise ValueError("invalid or overlapping fused region")
        descendants: set[str] = set()
        stack = list(children[region.root])
        while stack:
            key = stack.pop()
            descendants.add(key)
            stack.extend(children[key])
        actual = {k for k in descendants if nodes[k].kind == "operator"} | {region.sibling}
        if actual != members:
            raise ValueError("fused region member coverage differs from semantic subtree/sibling")
        for member in region.members:
            n = nodes[member.id]
            out = tensors.get(member.output)
            if (
                n.kind != "operator"
                or n.support != "represented"
                or n.parent_id != member.parent
                or n.operator != member.operator
                or inputs[n.id] != set(member.inputs)
                or outputs[n.id] != {member.output}
                or out is None
                or out.shape.value != list(member.shape)
            ):
                raise ValueError("fused member operator/edges/shape disagree with verified rule")
        external_reads = {
            (key, tid)
            for key in members
            for tid in inputs[key]
            if tensors[tid].producer not in members
        }
        external_writes = {
            (key, tid)
            for key in members
            for tid in outputs[key]
            if any(c not in members for c in tensors[tid].consumers)
            or tensors[tid].role in {"output", "state_output"}
        }
        if conv:
            # The semantic control edge is required by the member manifest.
            # Its actual runtime payload is the one state_indices entry below.
            metadata = region.root.rsplit(".layer.", 1)[0] + ".metadata.addressing.out"
            control = (region.root + ".window", metadata)
            if control not in external_reads:
                raise ValueError("missing convolution addressing dependency")
            external_reads.remove(control)
        mapped: dict[str, set[tuple[str, str]]] = {"read": set(), "write": set()}
        spans: dict[tuple[str, str], list[tuple[int, int]]] = {}
        runtime_only = []
        for access in region.accesses:
            if access.owner not in members:
                raise ValueError("fused boundary owner is not a member")
            end = access.start + access.elements
            ranges = spans.setdefault((access.direction, access.buffer), [])
            if any(access.start < stop and start < end for start, stop in ranges):
                raise ValueError("duplicate or overlapping fused buffer range")
            ranges.append((access.start, end))
            if access.tensor_id is None:
                runtime_only.append(access)
            else:
                pair = (access.owner, access.tensor_id)
                expected = external_reads if access.direction == "read" else external_writes
                if pair not in expected or pair in mapped[access.direction]:
                    raise ValueError("fused boundary is unrelated/internal or counted twice")
                mapped[access.direction].add(pair)
                tensor = tensors[access.tensor_id]
                if tensor.shape.value is None:
                    raise ValueError("unknown fused boundary logical shape")
                if prod(tensor.shape.value) != access.elements:
                    raise ValueError("fused boundary range differs from logical elements")
        if mapped["read"] != external_reads or mapped["write"] != external_writes:
            raise ValueError("unmapped fused boundary input/output")
        state_accesses = [a for a in region.accesses if a.buffer == "state"]
        if (
            len(state_accesses) != 2
            or {a.direction for a in state_accesses} != {"read", "write"}
            or any(
                a.element_bytes != (2 if conv else 4) or a.tensor_id is None for a in state_accesses
            )
        ):
            raise ValueError(
                "invalid BF16 state boundary" if conv else "invalid FP32 state boundary"
            )
        state_tensors = [tensors[a.tensor_id] for a in state_accesses if a.tensor_id is not None]
        before, after = state_tensors
        expected_sid = region.root.removesuffix(".recurrence") + ".recurrent.storage"
        if conv:
            expected_sid = region.root.removesuffix(".convolution") + ".conv_history.storage"
        if (
            before.storage_id != expected_sid
            or after.storage_id != expected_sid
            or storages[expected_sid].category != "persistent_state"
            or {t.role for t in state_tensors} != {"state_input", "state_output"}
            or before.shape.value != after.shape.value
            or before.stored_shape.value != after.stored_shape.value
            or any(t.storage_dtype.value != ("BF16" if conv else "FP32") for t in state_tensors)
        ):
            raise ValueError("fused state shape/alias/format conflict")
        if (
            len(runtime_only) != 1
            or runtime_only[0].buffer != "state_indices"
            or runtime_only[0].owner != region.root + (".window" if conv else ".state_float")
            or (region.kind != "recurrence" and runtime_only[0].element_bytes != 4)
            or runtime_only[0].direction != "read"
            or runtime_only[0].start != 0
            or runtime_only[0].elements != 1
        ):
            raise ValueError("invalid runtime-only state_indices boundary")
        for ranges in spans.values():
            expected_start = 0
            for start, end in sorted(ranges):
                if start != expected_start:
                    raise ValueError("noncontiguous fused buffer coverage")
                expected_start = end
        replacements = set(region.replaced_plan_ids)
        if (
            replacements
            != (
                {region.root + ".product"}
                if conv
                else {region.root + ".a_exp", region.root + ".gate_bias"}
            )
            or len(replacements) != len(region.replaced_plan_ids)
            or set(plans) & members != replacements
        ):
            raise ValueError("fused region old-plan replacement whitelist mismatch")
        for key in replacements:
            plan = plans[key]
            if (
                {a.tensor_id for a in plan.reads} != inputs[key]
                or len(plan.reads) != len(inputs[key])
                or {a.tensor_id for a in plan.writes} != outputs[key]
                or len(plan.writes) != len(outputs[key])
            ):
                raise ValueError("replaced plan has unexpected accesses")
        for key in sorted(members):
            metrics[key] = (_metric(region, key, "read"), _metric(region, key, "write"))
        seen_regions.add(region.id)
        covered.update(members)
        removed.update(replacements)
    return {key: plan for key, plan in plans.items() if key not in removed}, metrics
