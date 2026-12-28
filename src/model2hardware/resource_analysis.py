"""Conservative M2 C rollups: arithmetic sums, storage unions, explicit accesses."""

from dataclasses import dataclass

from model2hardware.access_regions import VerifiedAccessRegion, compile_regions
from model2hardware.activation_boundaries import apply_event, plan_boundaries
from model2hardware.address_counts import resolve_addresses
from model2hardware.addressing_consumer import apply_consumers
from model2hardware.addressing_producer import compile_producer
from model2hardware.attention_boundaries import (
    apply_attention,
    check_retained,
    plan_attention,
    retained_credits,
)
from model2hardware.base_weights import SCOPE as BASE_SCOPE
from model2hardware.base_weights import BaseWeights, apply_base_weights
from model2hardware.contracts import (
    AnalysisResult,
    Evidence,
    KnownText,
    Metric,
    NodeMetric,
    WorkloadIR,
)
from model2hardware.expert_format import apply_formats
from model2hardware.expert_weights import SCOPE as EXPERT_SCOPE
from model2hardware.expert_weights import apply_expert_weights
from model2hardware.gated_norm_access import GatedNormPlan, compile_gated_norm
from model2hardware.hybrid_capacity import apply_hybrid_capacity
from model2hardware.mla_cache import MLACachePlan, compile_mla_cache
from model2hardware.mla_identity import apply_mla_identities
from model2hardware.moe_boundaries import plan_moe
from model2hardware.moe_boundaries import verify_prior as verify_moe_prior
from model2hardware.resource_rules import Counts, OperatorSpec, operator_counts
from model2hardware.runtime_profile import AddressProfile, CountsProfile
from model2hardware.weight_reads import WeightRead, add_expert_reads, check_coverage, resolve

FORMULA_VERSION = "m2-resource-1"
SPEC = "docs/M2_MODEL_ANALYSIS_SPEC.md#M2-C-首批资源核算规格"
PRECISION_REASON = "逻辑核算未按计算/累加精度完整分类；不据此指认硬件精度。"
CAPACITY_SCOPE = "仅 weight/persistent_state 去重驻留量；不含临时峰值，不是硬件最低总容量。"


def metric(value: int | None, unit: str, rule: str, note: str) -> Metric:
    return Metric.model_validate(
        {
            "value": value,
            "unit": unit,
            "status": "known" if value is not None else "unknown",
            "reason": None if value is not None else note,
            "known_subtotal": None,
            "formula_ref": SPEC + "/" + rule,
            "evidence": Evidence(
                status="conditional",
                reference=SPEC,
                explanation=note,
                assumptions=["单步逻辑核算，非物理执行测量；算子来源见节点证据。"],
            ).model_dump(),
        }
    )


def sum_metrics(items: list[Metric], unit: str, rule: str, note: str) -> Metric:
    if any(item.unit != unit for item in items):
        raise ValueError("cannot sum different metric units")
    subtotal = sum(
        int(item.value if item.value is not None else item.known_subtotal or 0) for item in items
    )
    if all(item.status == "known" for item in items):
        return metric(subtotal, unit, rule, note)
    result = metric(None, unit, rule, note + " 存在未知项；已知小计不是完整总量。")
    result.status = "incomplete"
    result.known_subtotal = subtotal
    return result


@dataclass(frozen=True)
class Access:
    tensor_id: str
    bytes: int | None
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.tensor_id or (
            self.bytes is not None and (type(self.bytes) is not int or self.bytes < 0)
        ):
            raise ValueError("access requires tensor and nonnegative integer bytes")
        if (
            self.bytes is None and (not isinstance(self.reason, str) or not self.reason.strip())
        ) or (self.bytes is not None and self.reason is not None):
            raise ValueError("unknown access needs a reason; known access must not have one")


@dataclass(frozen=True)
class AccessPlan:
    """An exhaustive per-node logical access policy, not inferred from graph edges."""

    policy: str
    source: str
    reads: tuple[Access, ...]
    writes: tuple[Access, ...]
    formula_ref: str | None = None

    def __post_init__(self) -> None:
        if not self.policy.strip() or not self.source.strip():
            raise ValueError("access plan requires explicit policy and evidence")


def access_metric(accesses: tuple[Access, ...], plan: AccessPlan) -> Metric:
    unresolved = "; ".join(
        f"{item.tensor_id}: {item.reason}" for item in accesses if item.bytes is None
    )
    result = sum_metrics(
        [metric(item.bytes, "B", "F-C-TRAFFIC-1", item.reason or plan.policy) for item in accesses],
        "B",
        "F-C-TRAFFIC-1",
        plan.policy
        + "; 逻辑访问，不是 HBM 流量。"
        + (" 未知访问: " + unresolved if unresolved else ""),
    )
    if plan.formula_ref is not None:
        result.formula_ref = plan.formula_ref
    result.evidence.reference = plan.source
    return result


def resource_analysis(
    ir: WorkloadIR,
    specs: dict[str, OperatorSpec],
    access_plans: dict[str, AccessPlan] | None = None,
    *,
    resident_extras: dict[str, set[str]] | None = None,
    resident_scope_notes: dict[str, str] | None = None,
    access_regions: tuple[VerifiedAccessRegion, ...] = (),
    mla_cache: MLACachePlan | None = None,
    gated_norm: GatedNormPlan | None = None,
    base_weights: BaseWeights | None = None,
) -> AnalysisResult:
    nodes = {node.id: node for node in ir.nodes}
    tensors = {tensor.id: tensor for tensor in ir.tensors}
    storages = {storage.id: storage for storage in ir.storages}
    children: dict[str, list[str]] = {key: [] for key in nodes}
    attached: dict[str, set[str]] = {key: set() for key in nodes}
    plans = access_plans or {}
    plans, region_metrics = (
        compile_regions(ir, plans, access_regions) if access_regions else (plans, {})
    )
    extras = resident_extras or {}
    scope_notes = dict(resident_scope_notes or {})
    if mla_cache is not None:
        state_ids = {root + ".latent_kv.storage" for root in mla_cache.roots}
        if state_ids.intersection(scope_notes) or any(
            state_ids.intersection(v) for v in extras.values()
        ):
            raise ValueError("MLA cache has conflicting resident ownership")
        cache_notes, cache_metrics = compile_mla_cache(
            ir, mla_cache, set(plans) | set(region_metrics)
        )
        scope_notes.update(cache_notes)
        region_metrics.update(cache_metrics)
    if gated_norm is not None:
        region_metrics.update(
            compile_gated_norm(ir, gated_norm, specs, set(plans) | set(region_metrics))
        )
    # Validate all inherited regions on their original tensors before v5 remapping.
    weight_reads: dict[str, WeightRead] = {}
    base_ids: set[str] = set()
    expert_ids: set[str] = set()
    phase_note = ""
    if base_weights is not None:
        if gated_norm is None or gated_norm.profile != base_weights.profile:
            raise ValueError("missing inherited v5 regions")
        extras = {key: set(ids) for key, ids in extras.items()}
        base_ids = apply_base_weights(ir, base_weights, extras, reads=weight_reads)
        expert_ids = apply_expert_weights(ir, base_weights, extras)
        if base_weights.profile.is_hybrid:
            phase_note = apply_hybrid_capacity(ir, base_weights, mla_cache, extras, scope_notes)
        storages = {storage.id: storage for storage in ir.storages}
        add_expert_reads(weight_reads, base_weights.phase, storages, extras)
        check_coverage(weight_reads, storages)
        if base_weights.profile.is_hybrid:
            assert mla_cache is not None  # checked by apply_hybrid_capacity
            region_metrics.update(
                compile_producer(
                    base_weights.phase,
                    mla_cache,
                    nodes,
                    tensors,
                    set(plans) | set(region_metrics) | set(weight_reads),
                )
            )
            apply_consumers(
                base_weights.phase,
                mla_cache,
                nodes,
                region_metrics,
                tensors[base_weights.phase + ".metadata.addressing.out"].consumers,
            )
    if any(
        sid not in storages
        or storages[sid].category not in {"weight", "persistent_state"}
        or not note.strip()
        for sid, note in scope_notes.items()
    ):
        raise ValueError("resident scope must reference persistent storage with a note")
    for node_id, storage_ids in extras.items():
        if node_id not in nodes or any(
            sid not in storages or storages[sid].category not in {"weight", "persistent_state"}
            for sid in storage_ids
        ):
            raise ValueError("runtime resident ownership references invalid node/storage")
    for key in set(specs) | set(plans):
        if key not in nodes or nodes[key].kind != "operator":
            raise ValueError("resource metadata must reference existing operators")
    for key, spec in specs.items():
        if (
            spec.output not in tensors
            or tensors[spec.output].producer != key
            or any(
                name not in tensors or key not in tensors[name].consumers for name in spec.inputs
            )
        ):
            raise ValueError("resource operands disagree with IR edges")
    for node in ir.nodes:
        if node.parent_id is not None:
            children[node.parent_id].append(node.id)
    for tensor in ir.tensors:
        for key in tensor.consumers:
            attached[key].add(tensor.id)
        if tensor.producer is not None:
            attached[tensor.producer].add(tensor.id)
    for key, plan in plans.items():
        if any(access.tensor_id not in attached[key] for access in (*plan.reads, *plan.writes)):
            raise ValueError("access plan references an unrelated tensor")

    moe_members: dict[str, str] = {}
    attention_events = {}
    retained = {}
    activation_events = {}
    addresses: dict[str, Counts] = {}
    mode = None
    if base_weights is not None and base_weights.profile.activation is not None:
        mode = base_weights.profile.activation.mode
        activation_events = plan_boundaries(
            ir, base_weights.phase, base_weights.profile, base_weights.config
        )

        moe_events, moe_members = plan_moe(
            ir, base_weights.phase, base_weights.profile, base_weights.config
        )
        if activation_events.keys() & moe_events.keys():
            raise ValueError("overlapping activation owners")
        activation_events.update(moe_events)
        attention_events = plan_attention(
            ir, base_weights.phase, base_weights.profile, base_weights.config
        )
        assert mla_cache is not None
        retained = retained_credits(mla_cache.roots, mla_cache.history, mode)
        if (
            retained.keys() & attention_events.keys()
            or activation_events.keys() & attention_events.keys()
        ):
            raise ValueError("overlapping attention owners")

        if isinstance(base_weights.profile.activation, CountsProfile):
            apply_formats(
                base_weights.phase,
                nodes,
                tensors,
                specs,
                weight_reads,
                attached,
                set(plans)
                | set(region_metrics)
                | set(weight_reads)
                | set(extras)
                | set(activation_events)
                | set(attention_events),
            )

            apply_mla_identities(
                base_weights.phase,
                mla_cache,
                base_weights.config["mla_use_nope"],
                nodes,
                tensors,
                specs,
                region_metrics,
            )

            if isinstance(base_weights.profile.activation, AddressProfile):
                addresses = resolve_addresses(base_weights.phase, mla_cache, nodes, tensors, specs)

    persistent = {
        key for key, item in storages.items() if item.category in {"weight", "persistent_state"}
    }
    used: dict[str, set[str]] = {}
    unresolved_capacity: dict[str, bool] = {}
    calculated: dict[str, dict[str, Metric]] = {}

    def visit(key: str) -> None:
        if key in calculated:
            return
        node = nodes[key]
        for child in children[key]:
            visit(child)
        used[key] = {tensors[name].storage_id for name in attached[key]} & persistent
        used[key].update(extras.get(key, set()))
        for child in children[key]:
            used[key].update(used[child])
        # An unreferenced persistent bank cannot disappear from whole-model capacity.
        if node.parent_id is None:
            used[key].update(persistent)
        unresolved_capacity[key] = (
            key in addresses
            or node.support == "unsupported"
            or any(unresolved_capacity[child] for child in children[key])
        )
        values: dict[str, Metric] = {}
        if node.kind == "operator":
            counts = addresses.get(key) or (
                operator_counts(node, specs[key], tensors)
                if key in specs
                else Counts(None, None, None, "F-C-UNKNOWN", "未提供算子计数元数据。")
            )
            for name, value, unit in (
                ("macs", counts.macs, "MAC"),
                ("flops", counts.flops, "FLOPs"),
            ):
                values[name] = metric(value, unit, counts.rule, counts.note)
            if counts.special != 0:
                values["special_operations"] = metric(
                    counts.special, "count", counts.special_rule or counts.rule, counts.note
                )
            plan = plans.get(key)
            for name, accesses in (
                ("logical_read", plan.reads if plan else ()),
                ("logical_write", plan.writes if plan else ()),
            ):
                values[name] = (
                    access_metric(accesses, plan)
                    if plan
                    else metric(
                        None, "B", "F-C-TRAFFIC-1", "未注册物化/访问计划；不按图边自动收费。"
                    )
                )
            if key in region_metrics:
                values["logical_read"], values["logical_write"] = region_metrics[key]
            if key in weight_reads:
                values["logical_read"] = resolve(
                    key,
                    weight_reads.pop(key),
                    values["logical_read"],
                    values["logical_write"],
                    plan,
                    key in region_metrics,
                )
            if key in moe_members:
                verify_moe_prior(moe_members.pop(key), values)
            if key in retained:
                check_retained(key, values, retained.pop(key))
            if key in attention_events:
                apply_attention(key, values, attention_events.pop(key))
            if key in activation_events:
                apply_event(values, activation_events.pop(key))
        else:
            for name, unit in (
                ("macs", "MAC"),
                ("flops", "FLOPs"),
                ("logical_read", "B"),
                ("logical_write", "B"),
            ):
                values[name] = (
                    sum_metrics(
                        [calculated[child][name] for child in children[key]],
                        unit,
                        "F-C-ROLLUP-1",
                        "仅相加直接子节点，包含后代一次。",
                    )
                    if children[key]
                    else metric(None, unit, "F-C-UNKNOWN", "空模块尚无可核算后代。")
                )
            if mode and (node.parent_id is None or node.kind == "phase"):
                for direction in ("logical_read", "logical_write"):
                    values[direction].evidence.assumptions.append(
                        f"F07-I04 单步逻辑字节，MLA sigmoid = {mode}。"
                        "已计 KDA 复制和 MLA 分投影，内部访问、临时峰值和物理流量仍未知。"
                    )
            values["special_operations"] = metric(
                None,
                "count",
                "F-C-SPECIAL-1",
                "按叶节点类型查看次数；契约尚不支持父级运算类别分项。",
            )
        capacities = [storages[name].capacity for name in sorted(used[key])]
        if unresolved_capacity[key]:
            capacities.append(
                metric(
                    None,
                    "B",
                    "F-C-RESIDENT-1",
                    "寻址相关的额外驻留存储尚未核验。"
                    if addresses
                    else "未支持区域的额外驻留存储尚未核验。",
                )
            )
        notes = sorted({scope_notes[sid] for sid in used[key] if sid in scope_notes})
        if not base_ids.isdisjoint(used[key]):
            capacities.append(metric(None, "B", "F-C-RESIDENT-1", BASE_SCOPE))
            notes.append(BASE_SCOPE)
        if not expert_ids.isdisjoint(used[key]):
            capacities.append(metric(None, "B", "F-C-RESIDENT-1", EXPERT_SCOPE))
            notes.append(EXPERT_SCOPE)
        if phase_note and node.kind == "phase":
            notes.append(phase_note)
        scope = CAPACITY_SCOPE + (" " + " ".join(notes) if notes else "")
        values["resident_capacity"] = sum_metrics(capacities, "B", "F-C-RESIDENT-1", scope)
        calculated[key] = values

    rows = []
    order = (
        "macs",
        "flops",
        "special_operations",
        "resident_capacity",
        "logical_read",
        "logical_write",
    )
    for node in ir.nodes:
        visit(node.id)
        for name in order:
            if name in calculated[node.id]:
                rows.append(
                    NodeMetric.model_validate(
                        {
                            "node_id": node.id,
                            "name": name,
                            "precision": KnownText(
                                value=None, reason=PRECISION_REASON
                            ).model_dump(),
                            "metric": calculated[node.id][name].model_dump(),
                        }
                    )
                )
    if activation_events or moe_members or attention_events or retained:
        raise ValueError("unclaimed activation events")
    if weight_reads:
        raise ValueError("unclaimed weight reads")
    return AnalysisResult(formula_version=FORMULA_VERSION, completeness="partial", metrics=rows)
