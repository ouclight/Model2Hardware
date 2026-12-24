"""F07-I03: v7 single-row Marlin Standard with caller-owned reduction output."""

from collections import Counter
from typing import Any

from model2hardware.activation_boundaries import UNKNOWN_RULE, Event
from model2hardware.contracts import Metric, WorkloadIR
from model2hardware.moe_flow import EX, access_plan, trace_moe
from model2hardware.runtime_profile import SEMANTICS_SPEC, RuntimeBaseline
from model2hardware.weight_reads import FORMULA as WEIGHT_RULE

FORMULA_VERSION = "m2-resource-16-activation-moe"
ROUTING_RULE = SEMANTICS_SPEC + "#32-单组路由"
ROUTING = {
    "router.sigmoid": (3584, 0),
    "router.corrected": (3584, 0),
    "router.topk": (0, 64),
    "router.gather": (0, 0),
    "router.sum": (0, 0),
    "router.epsilon": (0, 0),
    "router.renormalize": (0, 0),
    "router.scale": (0, 0),
    "router.runtime_routing": (0, 64),
}
# MXFP4 packed bytes plus one scale per 32 logical elements, for 16 selected slots.
EXPERT_SLICE = 16 * 3584 * 3072 * 17 // 32
WEIGHTS = {
    "router.projection": 7168 * 896 * 2,
    "routed_down_proj": 7168 * 3584 * 2,
    "routed_up_proj": 7168 * 3584 * 2,
    "routed_norm.affine": 3584 * 2,
    **{EX + part + "_gather": EXPERT_SLICE for part in ("gate", "up", "down")},
    **{"shared." + part + "_proj": 7168 * 6144 * 2 for part in ("gate", "up", "down")},
}
# A merged gate/up activation has one owner. Weight slices retain separate owners.
OWNERS = {
    "router.projection": ("matmul", "原输入到 FP32 路由分数，消费归原路由计划"),
    "routed_down_proj": ("matmul", "原输入降维至单行 latent"),
    EX + "gate_proj": ("expert_batched_matmul", "单行 latent 仅计一次，合并 16 槽 gate/up 输出"),
    EX + "situ.cast_back": ("cast", "路由专家融合 SiTU"),
    EX + "down_proj": ("expert_batched_matmul", "16 槽 down 融合加权，路由元数据另计"),
    EX + "combine": ("reduce_sum", "16 槽归约直接写调用方目标，假设同一对象，无 finalize 复制"),
    "routed_norm.affine": ("multiply", "单行 vllm_c RMSNorm 同型输出"),
    "routed_up_proj": ("matmul", "路由分支升维"),
    "shared.gate_proj": ("matmul", "共享专家读取原输入，合并 gate/up 投影"),
    "shared.situ.cast_back": ("cast", "共享专家融合 SiTU"),
    "shared.down_proj": ("matmul", "共享专家合并输出"),
    "merge": ("add", "共享与路由两行相加，独立写出，后续消费归 AttnRes"),
}


def verify_prior(name: str, values: dict[str, Metric]) -> None:
    """Reject changed routing, duplicated copies or internal charges even on non-owners."""
    for i, key in enumerate(("logical_read", "logical_write")):
        m = values[key]
        expected: tuple[str, int | None, int | None, str]
        if name in ROUTING:
            expected = ("known", ROUTING[name][i], None, ROUTING_RULE)
        elif i == 0 and name in WEIGHTS:
            expected = ("incomplete", None, WEIGHTS[name], WEIGHT_RULE)
        else:
            expected = ("unknown", None, None, UNKNOWN_RULE)
        if m.unit != "B" or (m.status, m.value, m.known_subtotal, m.formula_ref) != expected:
            raise ValueError("unexpected prior MoE charge: " + name)


def direct_events() -> dict[str, Event]:
    # Caller identity is an explicit condition of both v7 profiles, never inferred
    # from a NoOP label or an alias in the semantic graph.
    events = {}
    for entry in access_plan(alias=True):
        name = entry["owner"]
        if name not in OWNERS or name in events or entry["operation"] != name:
            raise ValueError("duplicate or unsupported MoE operation")
        events[name] = Event(
            "MoE " + OWNERS[name][1], entry["read_bytes"], entry["write_bytes"], WEIGHTS.get(name)
        )
    if events.keys() != OWNERS.keys():
        raise ValueError("missing MoE activation")
    return events


def plan_moe(
    ir: WorkloadIR, phase: str, profile: RuntimeBaseline, config: dict[str, Any]
) -> tuple[dict[str, Event], dict[str, str]]:
    profile.validate()
    expected = dict(
        num_hidden_layers=93,
        hidden_size=7168,
        first_k_dense_replace=1,
        hidden_act="situ",
        num_experts=896,
        num_experts_per_token=16,
        moe_intermediate_size=3072,
        routed_expert_hidden_size=3584,
        num_shared_experts=2,
        routed_scaling_factor=1.0,
    )
    if profile.activation is None or any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("invalid MoE activation conditions")
    nodes = {n.id: n for n in ir.nodes}
    outputs = {t.producer: t for t in ir.tensors if t.producer}
    refs = Counter(t.storage_id for t in ir.tensors)
    plan = direct_events()
    members = {}
    events = {}
    for prefix, leaves in trace_moe(ir, phase).items():
        if not (OWNERS.keys() | WEIGHTS.keys() | ROUTING.keys()) <= set(leaves):
            raise ValueError("incomplete MoE layer")
        for name in leaves:
            key = prefix + name
            node = nodes[key]
            t = outputs.get(key)
            view = name == EX + "weight_view"
            sid = (prefix + "router.runtime_routing" if view else key) + ".out.storage"
            if (
                node.parent_id != key.rsplit(".", 1)[0]
                or t is None
                or t.id != key + ".out"
                or t.storage_id != sid
                or refs[sid] != (2 if view or name == "router.runtime_routing" else 1)
            ):
                raise ValueError("invalid MoE storage or parent: " + name)
            members[key] = name
            if name in plan:
                if node.operator != OWNERS[name][0] or node.support != "represented":
                    raise ValueError("unexpected MoE activation operator: " + name)
                events[key] = plan[name]
        for name, users in {
            "router.projection": ["router.sigmoid"],
            EX + "gate_proj": [EX + "situ.gate_float"],
            EX + "up_proj": [EX + "situ.up_float"],
            EX + "combine": ["routed_norm.square", "routed_norm.normalize"],
            "shared.gate_proj": ["shared.situ.gate_float"],
            "shared.up_proj": ["shared.situ.up_float"],
            "routed_up_proj": ["merge"],
            "shared.down_proj": ["merge"],
        }.items():
            if sorted(outputs[prefix + name].consumers) != sorted(prefix + u for u in users):
                raise ValueError("unexpected MoE consumer: " + name)
    if len(events) != 1104 or len(members) != 5428:
        raise ValueError("MoE coverage mismatch")
    return events, members
