"""F03-C3: cold BF16 kv_b storage and logical BMM boundaries for KIMI 3."""

from collections import defaultdict
from dataclasses import dataclass
from math import prod
from typing import Any

from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import Evidence, KnownText, Metric, Shape, WorkloadIR
from model2hardware.mla_cache import SOURCE, MLACachePlan
from model2hardware.mla_conditions import MLA_CASES_SHA256
from model2hardware.resource_analysis import Access, AccessPlan
from model2hardware.resource_rules import OperatorSpec
from model2hardware.runtime_layout import RuntimePlan
from model2hardware.runtime_profile import MLA_SPEC
from model2hardware.snapshots import RUNTIME_MLA

FORMULA_VERSION = "m2-resource-5-mla-projection"
FORMULA = MLA_SPEC + "#4-c3-吸收投影"
SCOPE = "每层一份 BF16 kv_b，两个视图共享驻留；不含重载副本或 BMM 内部重排。"
BASE = (24576, 512)


@dataclass(frozen=True)
class View:
    shape: tuple[int, int, int]
    stride: tuple[int, int, int]
    offset: int


def cold_views(heads: int, rank: int, nope: int, value: int) -> tuple[View, View]:
    """Split [L,H,P+V] after transposing the contiguous [H*(P+V),L] bank."""
    if any(type(d) is not int or d <= 0 for d in (heads, rank, nope, value)):
        raise ValueError("invalid kv_b geometry")
    step = (nope + value) * rank
    return (
        View((heads, nope, rank), (step, rank, 1), 0),
        View((heads, rank, value), (step, 1, rank), nope * rank),
    )


def check_views(uk: View, uv: View) -> None:
    """Prove the two dense per-head spans tile the pinned bank exactly once."""
    if uk.shape != (96, 128, 512) or uv.shape != (96, 512, 128):
        raise ValueError("unexpected absorbed projection shape")
    for view in (uk, uv):
        if len(view.stride) != 3 or any(
            type(x) is not int for x in (*view.shape, *view.stride, view.offset)
        ):
            raise ValueError("invalid absorbed view layout")
    cursor = 0
    for h in range(96):
        for view, axes in ((uk, (2, 1)), (uv, (1, 2))):
            start = view.offset + h * view.stride[0]
            if start != cursor:
                raise ValueError("kv_b view overlap or gap")
            width = 1
            for axis in axes:
                if view.stride[axis] != width:
                    raise ValueError("kv_b view stride mismatch")
                width *= view.shape[axis]
            cursor += width
    if cursor != prod(BASE):
        raise ValueError("incomplete kv_b bank coverage")


def apply_mla_projections(
    ir: WorkloadIR,
    config: dict[str, Any],
    checkpoint: Checkpoint,
    specs: dict[str, OperatorSpec],
    plan: MLACachePlan,
    runtime: RuntimePlan,
) -> dict[str, str]:
    """Validate all 24 layers and mandatory operands before publishing any changes."""
    from model2hardware.loading_analysis import normalize_case

    plan.profile.validate()
    quant = config["quantization_config"]
    case = normalize_case(quant, "KimiK3ForConditionalGeneration")
    if (
        not plan.profile.is_mla
        or len(set(plan.roots)) != 24
        or len(plan.roots) != 24
        or case["linear_method_under_conditions"] != "UnquantizedLinearMethod"
        or "re:.*self_attn.*" not in quant["ignore"]
    ):
        raise ValueError("outside cold unquantized MLA projection case")
    uk, uv = cold_views(
        config["num_attention_heads"],
        config["kv_lora_rank"],
        config["qk_nope_head_dim"],
        config["v_head_dim"],
    )
    check_views(uk, uv)
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    storage = {s.id: s for s in ir.storages}
    refs: dict[str, set[str]] = defaultdict(set)
    inputs: dict[str, set[str]] = defaultdict(set)
    for t in ir.tensors:
        refs[t.storage_id].add(t.id)
        for c in t.consumers:
            inputs[c].add(t.id)
    extra = {sid for ids in runtime.resident_extras.values() for sid in ids}
    plans: dict[str, AccessPlan] = {}
    proofs: dict[str, Evidence] = {}
    for root in plan.roots:
        prefix = root + "."
        layer = nodes[root].parent_id
        if layer is None or len(nodes[layer].layer_indices) != 1:
            raise ValueError("invalid MLA layer binding")
        i = nodes[layer].layer_indices[0]
        name = f"language_model.model.layers.{i}.self_attn.kv_b_proj.weight"
        header = checkpoint.entries.get(name)
        bank = prefix + "kv_b_weight"
        sid = bank + ".storage"
        if (
            not root.endswith(f".layer.{i:03d}.attention")
            or header is None
            or header.name != name
            or header.shape != BASE
            or header.dtype != "BF16"
            or header.nbytes != 2 * prod(BASE)
            or header.header not in checkpoint.files
            or sid in extra
            or sid not in storage
            or storage[sid].category != "weight"
            or storage[sid].capacity.status != "unknown"
            or refs[sid] != {bank, prefix + "w_uk.out", prefix + "w_uv.out"}
            or tensors[bank].stored_shape.value not in (None, list(BASE))
            or tensors[bank].storage_dtype.value not in (None, "BF16")
            or tensors[bank].role != "weight"
            or tensors[bank].producer is not None
            or tensors[bank].shape.value != [512, 96, 256]
            or sorted(tensors[bank].consumers) != [prefix + "w_uk", prefix + "w_uv"]
        ):
            raise ValueError("kv_b header or shared storage conflict: " + root)
        assumptions = [
            "固定 v3，TP=DCP=1，普通未量化 Linear，连续 BF16 冷加载，同类型首次绑定，无 gather。",
            f"profile SHA-256={plan.profile.sha256}；MLA 条件清单 SHA-256={MLA_CASES_SHA256}",
            f"{name}；头部 SHA-256={checkpoint.files[header.header].sha256}；核验形状和类型。",
        ]
        proofs[sid] = Evidence(
            status="conditional",
            reference=SOURCE + RUNTIME_MLA,
            explanation=f"kv_b 连续基址 [24576,512]，元素步长 [512,1]。{SCOPE}",
            assumptions=assumptions,
        )
        for view_name, view, op, x, consumer in (
            ("w_uk", uk, "q_absorb", "q_nope", "q_concat"),
            ("w_uv", uv, "v_expand", "pv", "flatten"),
        ):
            loader = prefix + view_name
            w = loader + ".out"
            key = prefix + op
            a = prefix + x + ".out"
            out = key + ".out"
            old = runtime.access_plans.get(loader)
            spec = specs.get(key)
            if (
                old is None
                or old.reads
                or old.writes
                or loader not in nodes
                or key not in nodes
                or out not in tensors
                or a not in tensors
                or nodes[loader].operator != "weight_view"
                or nodes[loader].support != "represented"
                or tensors[w].role != "intermediate"
                or tensors[out].role != "intermediate"
                or tensors[a].consumers != [key]
                or nodes[loader].parent_id != root
                or inputs[loader] != {bank}
                or tensors[w].producer != loader
                or tensors[w].consumers != [key]
                or key in runtime.access_plans
                or nodes[key].operator != "batched_matmul"
                or nodes[key].parent_id != root
                or nodes[key].support != "represented"
                or inputs[key] != {a, w}
                or spec is None
                or spec.inputs != (a, w)
                or spec.output != out
                or spec.contraction != "bthk,hkn->bthn"
                or tensors[a].producer != prefix + x
                or tensors[out].producer != key
                or tensors[out].consumers != [prefix + consumer]
            ):
                raise ValueError("MLA projection access or contraction conflict: " + key)
            h, k, n = view.shape
            for tid, shape in ((w, list(view.shape)), (a, [1, 1, h, k]), (out, [1, 1, h, n])):
                t = tensors[tid]
                if (
                    t.shape.value != shape
                    or t.storage_dtype.value not in (None, "BF16")
                    or t.stored_shape.value not in (None, shape)
                ):
                    raise ValueError("MLA projection tensor format conflict: " + tid)
            weight_bytes = 2 * prod(view.shape)
            policy = (
                f"BF16 {op} 读取输入 {2 * h * k} B 和 {view_name} {weight_bytes} B，"
                f"写出 {2 * h * n} B。视图元素步长 {view.stride}，偏移 {view.offset}。{SCOPE}"
            )
            plans[key] = AccessPlan(
                policy,
                SOURCE + RUNTIME_MLA,
                (Access(a, 2 * h * k), Access(w, weight_bytes)),
                (Access(out, 2 * h * n),),
                formula_ref=FORMULA,
            )

    for root in plan.roots:
        bank = root + ".kv_b_weight"
        sid = bank + ".storage"
        proof = proofs[sid]
        storage[sid].capacity = Metric(
            value=2 * prod(BASE),
            unit="B",
            status="known",
            reason=None,
            known_subtotal=None,
            formula_ref=FORMULA,
            evidence=proof,
        )
        for tid, stored_shape, layout in (
            (bank, BASE, None),
            (root + ".w_uk.out", uk.shape, uk),
            (root + ".w_uv.out", uv.shape, uv),
        ):
            tensor = tensors[tid]
            tensor.stored_shape = Shape(value=list(stored_shape), reason=None)
            tensor.storage_dtype = KnownText(value="BF16", reason=None)
            for initial in tensor.evidence:
                if initial.explanation == "逻辑维度来自配置/调用边界；物理格式仍待核验。":
                    initial.explanation = (
                        "逻辑维度来自模型配置。BF16 共享存储仅适用于指定冷加载条件。"
                    )
            evidence = proof.model_copy(deep=True)
            if layout:
                evidence.explanation = (
                    f"共享 {sid}，元素步长 {layout.stride}，偏移 {layout.offset}。{SCOPE}"
                )
            tensor.evidence.append(evidence)
        nodes[root].evidence.append(proof)
    runtime.access_plans.update(plans)
    return {sid: SCOPE for sid in proofs}
