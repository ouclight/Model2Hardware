"""F07-I02. Charge external BF16 rows once, after v6 credits and before rollup."""

from collections import Counter
from dataclasses import dataclass
from typing import Any

from model2hardware.activation_conditions import ACTIVATION_MANIFEST_SHA256
from model2hardware.attnres_flow import VECTOR, trace
from model2hardware.contracts import Metric, WorkloadIR
from model2hardware.runtime_profile import ACTIVATION_SPEC, SEMANTICS_SPEC, RuntimeBaseline
from model2hardware.weight_reads import FORMULA as WEIGHT_RULE

FORMULA_VERSION = "m2-resource-15-activation-boundaries"
FORMULA = ACTIVATION_SPEC + "#31-条件增量"
OUTPUT_RULE = SEMANTICS_SPEC + "#33-输出链"
HALF = 33792 * 2
UNKNOWN_RULE = "docs/M2_MODEL_ANALYSIS_SPEC.md#M2-C-首批资源核算规格/F-C-TRAFFIC-1"


@dataclass(frozen=True)
class Event:
    operation: str
    reads: int
    writes: int
    prior_read: int | None = None
    prior_write: int | None = None


def augment(old: Metric, prior: int | None, amount: int, operation: str, direction: str) -> Metric:
    rule = UNKNOWN_RULE if prior is None else WEIGHT_RULE
    if operation == "runtime.hidden_selection":
        rule = OUTPUT_RULE
        operation += " 选行源读与写出，保留 Norm 输入读取，索引未计"
    if (
        old.unit != "B"
        or old.value is not None
        or old.status != ("unknown" if prior is None else "incomplete")
        or old.known_subtotal != prior
        or old.formula_ref != rule
        or (rule == WEIGHT_RULE and old.evidence.reference != WEIGHT_RULE)
        or old.evidence.status != "conditional"
        or type(amount) is not int
        or amount < 0
    ):
        raise ValueError("unexpected prior activation credit or duplicate event")
    if not amount:
        return old
    return increment(old, prior, amount, operation, direction)


def increment(
    old: Metric, prior: int | None, amount: int, operation: str, direction: str
) -> Metric:
    """Record a verified, positive delta including any retained prior credit."""
    previous = "未知" if prior is None else f" {prior} B"
    note = (
        f"{operation}。{direction}原小计{previous}，本步增加 {amount} B。其余物化和内部访问未知。"
    )
    result = old.model_copy(deep=True)
    result.status = "incomplete"
    result.value = None
    result.known_subtotal = (prior or 0) + amount
    result.reason = note
    result.formula_ref = FORMULA
    result.evidence.assumptions.extend(
        [
            f"原依据 {old.formula_ref}，{old.evidence.reference}。"
            f"原说明 {old.evidence.explanation}",
            f"F07 条件 SHA-256={ACTIVATION_MANIFEST_SHA256}",
        ]
    )
    result.evidence.reference = FORMULA
    result.evidence.explanation = note
    return result


def apply_event(values: dict[str, Metric], event: Event) -> None:
    read = augment(values["logical_read"], event.prior_read, event.reads, event.operation, "逻辑读")
    write = augment(
        values["logical_write"], event.prior_write, event.writes, event.operation, "逻辑写"
    )
    values.update(logical_read=read, logical_write=write)


def plan_boundaries(
    ir: WorkloadIR, phase: str, profile: RuntimeBaseline, config: dict[str, Any]
) -> dict[str, Event]:
    profile.validate()
    expected = dict(
        hidden_size=7168,
        first_k_dense_replace=1,
        intermediate_size=33792,
        hidden_act="situ",
        num_hidden_layers=93,
        attn_res_block_size=12,
    )
    if profile.activation is None or any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("unexpected activation conditions")
    calls = trace(ir, phase)
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.producer: t for t in ir.tensors if t.producer}
    aliases = Counter(t.storage_id for t in ir.tensors)
    events: dict[str, Event] = {}

    def check(key: str, consumers: list[str] | None = None, width: int = 7168) -> None:
        t = tensors.get(key)
        if (
            t is None
            or key not in nodes
            or nodes[key].kind != "operator"
            or nodes[key].parent_id != key.rsplit(".", 1)[0]
            or t.id != key + ".out"
            or t.shape.value != [1, 1, width]
            or t.storage_id != t.id + ".storage"
            or aliases[t.storage_id] != 1
            or (consumers is not None and Counter(t.consumers) != Counter(consumers))
        ):
            raise ValueError("invalid activation boundary: " + key)

    def register(key: str, event: Event) -> None:
        op = "cast" if key.endswith(".cast_back") else "matmul"
        if key.endswith(".lookup"):
            op = "embedding_lookup"
        elif key.endswith(".square"):
            op = "multiply"
        if nodes[key].operator != op or nodes[key].support != "represented":
            raise ValueError("unexpected activation operator")
        if key in events:
            raise ValueError("duplicate activation owner")
        events[key] = event

    for call in calls:
        j = call["step"]
        i = j // 2
        layer = phase + f".layer.{i:03d}."
        owner = call["activation_owner"]
        paths: tuple[str, ...]
        if j == 186:
            users = [phase + ".output.final_norm." + name for name in ("square", "normalize")]
        elif j % 2:
            paths = (
                ("gate_proj", "up_proj")
                if not i
                else ("router.projection", "routed_down_proj", "shared.gate_proj", "shared.up_proj")
            )
            users = [layer + "ffn." + name for name in paths]
        else:
            paths = (
                ("q_a_proj", "kv_a_proj", "g_proj")
                if i % 4 == 3 or i == 92
                else ("q_proj", "k_proj", "v_proj", "f_a_proj", "b_proj", "g_proj")
            )
            users = [layer + "attention." + name for name in paths]
        check(owner, users)
        for sibling in ("inplace_update", "reset_alias", "saved_block"):
            if call[sibling]:
                check(call[sibling])
        if call["delta_source"]:
            check(call["delta_source"], [call["inplace_update"]])
        if call["reset_alias"]:
            check(call["prefix_backing"], [call["reset_alias"]])
        b = len(call["block_sources"])
        d = int(call["delta_source"] is not None)
        w = int(call["saved_block"] is not None)
        note = (
            f"AttnRes {j}，每行 {VECTOR} B，读 prefix、{b} 个历史块、{d} 个 delta，"
            f"写输出、{d} 次原位更新、{w} 个新块"
        )
        if call["reset_alias"]:
            note += "，prefix 改指向 Attention 输出，无额外复制"
        register(
            owner,
            Event(
                note,
                call["prefix_read"] + call["block_read"] + call["delta_read"],
                call["output_write"] + call["prefix_write"] + call["block_write"],
            ),
        )

    embedding = phase + ".embedding.lookup"
    check(
        embedding,
        [phase + ".layer.000.pre_attention.prefix_only", phase + ".layer.000.block_write.copy"],
    )
    register(embedding, Event("Embedding 写一行 BF16，沿用权重读取", 0, VECTOR, VECTOR))
    dense = phase + ".layer.000.ffn."
    for name in ("gate", "up"):
        check(dense + name + "_proj", [dense + "situ." + name + "_float"], 33792)
    check(dense + "situ.multiply", [dense + "situ.cast_back"], 33792)
    check(dense + "situ.cast_back", [dense + "down_proj"], 33792)
    weight = 7168 * HALF
    register(
        dense + "gate_proj",
        Event("合并 gate/up 投影，输入只读一次，写两个 BF16 切片", VECTOR, 2 * HALF, weight),
    )
    register(
        dense + "situ.cast_back", Event("融合 CUDA SiTU，读两个切片并写一行 BF16", 2 * HALF, HALF)
    )
    register(
        dense + "down_proj", Event("dense down 投影，读 SiTU 输出并写 delta", HALF, VECTOR, weight)
    )
    norm = phase + ".output.final_norm.square"
    check(norm, [phase + ".output.final_norm.reduce"])
    register(norm, Event("runtime.hidden_selection", VECTOR, VECTOR, VECTOR, 0))
    if len(events) != 192 or len(calls) != 187 or sum(len(c["members"]) for c in calls) != 5218:
        raise ValueError("incomplete activation boundaries")
    return events
