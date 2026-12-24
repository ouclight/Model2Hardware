"""F08-I02. Specialize checked Marlin operands after inherited access planning."""

from dataclasses import replace

from model2hardware.contracts import Evidence, GraphNode, KnownText, Tensor
from model2hardware.expert_parameters import HIDDEN, INTER, TOPK
from model2hardware.resource_rules import OperatorSpec
from model2hardware.runtime_profile import COUNTS_SPEC
from model2hardware.weight_reads import WeightRead

FORMULA_VERSION = "m2-resource-18-expert-format"
ROLES = ("gate", "up", "down")


def evidence(note: str) -> Evidence:
    return Evidence(
        status="conditional",
        reference=COUNTS_SPEC + "#31-专家格式精度与费用",
        explanation=note,
        assumptions=[
            "Marlin W4A16，BF16 输入，无零点、hook 或输入路由加权，非原子、FP32 归约。",
            "E8M0 码 0 位移后为零，255 不在有限值证明内。未读取实际分布。",
        ],
    )


def check_role(
    root: str,
    role: str,
    nodes: dict[str, GraphNode],
    tensors: dict[str, Tensor],
    specs: dict[str, OperatorSpec],
    reads: dict[str, WeightRead],
    attached: dict[str, set[str]],
) -> None:
    prefix = root + role
    gather, fmt, proj = (prefix + suffix for suffix in ("_gather", "_format", "_proj"))
    down = role == "down"
    k, n = (INTER, HIDDEN) if down else (HIDDEN, INTER)
    bank = root + ("w2" if down else "w13")
    activation = root + ("situ.cast_back.out" if down else "dispatch.out")
    consumer = root + ("weighted" if down else f"situ.{role}_float")
    ids = root.removesuffix("selected_experts.") + "router.topk.out"
    size = TOPK * k * n
    expected = {
        gather: OperatorSpec((prefix + "_bank", ids), gather + ".out"),
        fmt: OperatorSpec((gather + ".out",), fmt + ".out"),
        proj: OperatorSpec((activation, fmt + ".out"), proj + ".out", "btek,ekn->bten"),
    }
    for key, spec in expected.items():
        if (
            specs.get(key) != spec
            or attached.get(key) != {*spec.inputs, spec.output}
            or nodes[key].parent_id != root[:-1]
        ):
            raise ValueError("expert operands disagree: " + key)
    node = nodes[fmt]
    if (
        node.support != "unsupported"
        or node.operator != "unexpanded." + role + "_format"
        or node.unsupported_reason != node.label
        or nodes[proj].operator != "expert_batched_matmul"
        or nodes[proj].support != "represented"
        or tensors[activation].shape.value != [1, 1, TOPK, k]
        or tensors[activation].producer != activation[:-4]
        or reads.get(gather)
        != WeightRead(
            "expert",
            bank + "_weight.storage",
            size // 2,
            bank + "_weight_scale.storage",
            size // 32,
        )
    ):
        raise ValueError("invalid expert format boundary: " + fmt)
    for key, shape, target in ((fmt, [TOPK, k, n], proj), (proj, [1, 1, TOPK, n], consumer)):
        t = tensors[key + ".out"]
        if (
            t.producer != key
            or t.consumers != [target]
            or t.shape.value != shape
            or t.storage_id != t.id + ".storage"
            or t.role != "intermediate"
            or any(
                field.value is not None
                for field in (
                    t.compute_dtype,
                    t.accumulation_dtype,
                    t.storage_dtype,
                    t.stored_shape,
                )
            )
        ):
            raise ValueError("invalid expert output: " + key)


def apply_formats(
    phase: str,
    nodes: dict[str, GraphNode],
    tensors: dict[str, Tensor],
    specs: dict[str, OperatorSpec],
    reads: dict[str, WeightRead],
    attached: dict[str, set[str]],
    occupied: set[str],
) -> None:
    """F05 already checked heads, bank selection and shared top-k. Check all roles before edits."""
    targets = {
        root + role + "_format": (root, role)
        for i in range(1, 93)
        for root in [f"{phase}.layer.{i:03d}.ffn.selected_experts."]
        for role in ROLES
    }
    found = {
        key
        for key, node in nodes.items()
        if node.operator in {f"unexpanded.{r}_format" for r in ROLES}
    }
    if found != targets.keys() or found & occupied:
        raise ValueError("missing, extra or already charged expert formats")
    for root, role in targets.values():
        check_role(root, role, nodes, tensors, specs, reads, attached)
    for key, (root, role) in targets.items():
        node = nodes[key]
        part = "w2" if role == "down" else "w13 的独立分区"
        source = evidence(
            f"{role} 使用 {part}。每 32 个 K 元素共享 E8M0 scale，E2M1 恢复为 BF16 寄存器操作数。"
            "packed 和 scale 已在 gather 计读，无额外驻留对象。"
        )
        node.operator = "mxfp4_group_decode"
        node.label = f"{role} · MXFP4 按组解码"
        node.support = "represented"
        node.unsupported_reason = None
        node.evidence = [source]
        specs[key] = replace(specs[key], mxfp4_group_size=32)
        operand = tensors[key + ".out"]
        operand.compute_dtype = KnownText(value="BF16", reason=None)
        operand.accumulation_dtype = KnownText(value=None, reason="格式解码不涉及累加。")
        operand.evidence.append(source)
        result = tensors[root + role + "_proj.out"]
        result.compute_dtype = KnownText(value="BF16", reason=None)
        result.accumulation_dtype = KnownText(value="FP32", reason=None)
        note = (
            "down 先路由加权再写回 BF16，乘法归 weighted。"
            if role == "down"
            else "gate/up 合并写入 BF16 缓冲，不推断独立存储。"
        )
        result.evidence.append(evidence("MMA 输入 BF16，累加 FP32。" + note))
