"""F04-I03: conditional fused grouped_topk boundary for the fixed Kimi3 v4 profile."""

from collections import defaultdict
from dataclasses import replace
from typing import Any

from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import Evidence, KnownText, WorkloadIR
from model2hardware.resource_analysis import Access, AccessPlan
from model2hardware.resource_rules import OperatorSpec
from model2hardware.routing_conditions import FUSED_CHAIN, check_layers, routing_case
from model2hardware.runtime_profile import SEMANTICS_SPEC, CountsProfile, RuntimeBaseline
from model2hardware.semantics_conditions import SEMANTICS_MANIFEST_SHA256
from model2hardware.source_ids import RUNTIME_COMMIT

FORMULA_VERSION = "m2-resource-7-grouped-routing"
FORMULA = SEMANTICS_SPEC + "#32-单组路由"
SOURCE = f"https://raw.githubusercontent.com/vllm-project/vllm/{RUNTIME_COMMIT}/csrc/moe/grouped_topk_kernels.cu"
NOTES = {
    "sigmoid": "读取 896 个 FP32 Gate logits，投影写入在区域外。",
    "corrected": "读取一次 896 个 FP32 校正偏置，仅用于选择。沿用原驻留量。",
    "topk": "按校正分数选 16 项，有限同分取较小 ID。出口写 16 个 INT32 ID，下游转换未知。",
    "gather": "按 ID 取原 sigmoid 分数，不使用校正分数作为权重。",
    "sum": "归约 16 个已选原分数，融合内部无独立读写。",
    "epsilon": "分母加 1e-20。PyTorch 回退不使用本规则。",
    "renormalize": "原分乘以分母倒数，有效原分全零时权重为零。保留数学除法计数。",
    "scale": "比例 1，沿用已有逻辑比例节点，不增加实现指令数。",
    "runtime_routing": "出口写 16 个 FP32 权重。全部候选无效时为 1/16，ID 未知。",
}


def apply_routing(
    ir: WorkloadIR,
    phase: str,
    config: dict[str, Any],
    checkpoint: Checkpoint,
    profile: RuntimeBaseline,
    specs: dict[str, OperatorSpec],
    plans: dict[str, AccessPlan],
) -> None:
    """Bind once after checkpoint/profile verification. Refuse conflicting plans atomically."""
    profile.validate()
    if not profile.is_semantics:
        raise ValueError("grouped_topk requires the explicit v4 profile")
    indices = routing_case(config)["layer_indices"]
    rows = check_layers(ir, phase, checkpoint, indices, fused=True)
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    aliases: dict[str, set[str]] = defaultdict(set)
    for t in ir.tensors:
        aliases[t.storage_id].add(t.id)
    for row in rows:
        p = row["router"] + "."
        view = p.removesuffix("router.") + "selected_experts.weight_view.out"
        for leaf, (_, _, args) in FUSED_CHAIN.items():
            key = p + leaf
            spec = specs.get(key)
            if (
                key in plans
                or spec is None
                or spec.integer
                or spec.inputs != tuple(p + x for x in args)
                or spec.output != key + ".out"
                or spec.reduction_axes != ((-1,) if leaf == "sum" else None)
            ):
                raise ValueError("conflicting routing access or operands: " + key)
        bias = tensors[p + "correction_bias"]
        if (
            bias.storage_dtype.value != "FP32"
            or bias.stored_shape.value != [896]
            or bias.storage_id != bias.id + ".storage"
            or aliases[bias.storage_id] != {bias.id}
            or bias.storage_id not in stores
            or stores[bias.storage_id].category != "weight"
            or stores[bias.storage_id].capacity.status != "known"
            or stores[bias.storage_id].capacity.value != 896 * 4
        ):
            raise ValueError("unexpected routing bias residency")
        for leaf in ("projection", *FUSED_CHAIN):
            t = tensors[p + leaf + ".out"]
            group = {t.id, view} if leaf == "runtime_routing" else {t.id}
            if (
                t.storage_id != t.id + ".storage"
                or aliases[t.storage_id] != group
                or t.storage_id not in stores
                or stores[t.storage_id].category != "activation"
                or any(tensors[k].storage_dtype.value is not None for k in group)
            ):
                raise ValueError("unexpected router output alias or type: " + t.id)
        if (
            tensors[view].shape.value != [1, 1, 16, 1]
            or tensors[view].producer != view.removesuffix(".out")
            or view.removesuffix(".out") not in nodes
            or nodes[view.removesuffix(".out")].operator != "reshape"
            or tensors[view].consumers != [view.removesuffix("weight_view.out") + "weighted"]
        ):
            raise ValueError("unexpected routing weight view")

    count_selection = isinstance(profile.activation, CountsProfile)
    if count_selection:
        expected = {f"{phase}.layer.{i:03d}.ffn.router.topk" for i in range(1, 93)}
        if {n.id for n in ir.nodes if n.operator == "topk_indices"} != expected:
            raise ValueError("unexpected grouped Top-K coverage")
        for key in expected:
            corrected = key.removesuffix("topk") + "corrected.out"
            if (
                specs[key] != OperatorSpec((corrected,), key + ".out")
                or tensors[corrected].compute_dtype.value not in (None, "FP32")
                or tensors[key + ".out"].compute_dtype.value not in (None, "INT32")
            ):
                raise ValueError("unexpected fused Top-K precision or operands: " + key)
    for row in rows:
        p = row["router"] + "."
        if count_selection:
            specs[p + "topk"] = replace(specs[p + "topk"], fused_topk=True)
        reads = {
            "sigmoid": (Access(p + "projection.out", 896 * 4),),
            "corrected": (Access(p + "correction_bias", 896 * 4),),
        }
        writes = {
            "topk": (Access(p + "topk.out", 16 * 4),),
            "runtime_routing": (Access(p + "runtime_routing.out", 16 * 4),),
        }
        for name in FUSED_CHAIN:
            note = NOTES[name]
            key = p + name
            proof = Evidence(
                status="conditional",
                reference=SOURCE,
                explanation=note,
                assumptions=[
                    "模块化 CUDA 融合单组 896 选 16，非 padding，"
                    "至少 16 个有效候选，无 EPLB 或模拟。",
                    f"profile SHA-256={profile.sha256}",
                    f"F04 条件及固定源码收据 SHA-256={SEMANTICS_MANIFEST_SHA256}",
                ],
            )
            nodes[key].evidence.append(proof)
            plans[key] = AccessPlan(
                "CUDA 融合 grouped_topk 单次边界。" + note,
                SOURCE,
                reads.get(name, ()),
                writes.get(name, ()),
                FORMULA,
            )
        for name, owner, dtype in (
            (p + "projection.out", "sigmoid", "FP32"),
            (p + "topk.out", "topk", "INT32"),
            (p + "runtime_routing.out", "runtime_routing", "FP32"),
            (
                p.removesuffix("router.") + "selected_experts.weight_view.out",
                "runtime_routing",
                "FP32",
            ),
        ):
            tensors[name].storage_dtype = KnownText(value=dtype, reason=None)
            tensors[name].evidence.append(nodes[p + owner].evidence[-1].model_copy(deep=True))
