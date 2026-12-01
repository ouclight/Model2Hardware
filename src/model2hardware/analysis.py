"""First M2 arithmetic rule and conservative hierarchy aggregation, not a full engine."""

import math

from model2hardware.contracts import (
    AnalysisResult,
    Evidence,
    KnownText,
    Metric,
    NodeMetric,
    Tensor,
    WorkloadIR,
)

FORMULA_VERSION = "m2-matmul-1"
MATMUL_FORMULA = "docs/M1_ANALYSIS_SPEC.md#4-已采纳的单位与公式口径/F-MATMUL-1"
ROLLUP_FORMULA = "docs/M2_MODEL_ANALYSIS_SPEC.md#首批计数与汇总口径"
UNKNOWN_PRECISION = "计算与累加精度待逐算子核验；不从 checkpoint 位宽推定。"


def dense_matmul_counts(m: int, k: int, n: int) -> tuple[int, int]:
    """Return (MAC, FLOPs) for a bias-free logical dense floating-point product."""
    if any(type(dimension) is not int or dimension <= 0 for dimension in (m, k, n)):
        raise ValueError("matrix dimensions must be positive integers")
    macs = m * k * n
    return macs, 2 * macs


def partial_matmul_analysis(
    ir: WorkloadIR, dimensions: dict[str, tuple[int, int, int]]
) -> AnalysisResult:
    """Count only explicitly registered matmuls, propagating every omitted leaf as unknown."""
    nodes = {node.id: node for node in ir.nodes}
    if any(key not in nodes or nodes[key].operator != "matmul" for key in dimensions):
        raise ValueError("matrix dimensions must reference existing matmul operators")
    operands: dict[str, list[Tensor]] = {node_id: [] for node_id in dimensions}
    results: dict[str, list[Tensor]] = {node_id: [] for node_id in dimensions}
    for tensor in ir.tensors:
        for consumer in tensor.consumers:
            if consumer in operands:
                operands[consumer].append(tensor)
        if tensor.producer in results:
            results[tensor.producer].append(tensor)
    for node_id, (m, k, n) in dimensions.items():
        dense_matmul_counts(m, k, n)  # Validate before checking or summing any dimensions.
        weights = [t for t in operands[node_id] if t.role == "weight"]
        inputs = [t for t in operands[node_id] if t.role != "weight"]
        outputs = results[node_id]
        if len(weights) != 1 or len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("registered projection needs one input, weight and output")
        shape = inputs[0].shape.value
        if (
            shape is None
            or len(shape) < 2
            or math.prod(shape[:-1]) != m
            or shape[-1] != k
            or weights[0].shape.value != [k, n]
            or outputs[0].shape.value != [*shape[:-1], n]
        ):
            raise ValueError("matrix dimensions disagree with the IR tensors")
    children: dict[str, list[str]] = {key: [] for key in nodes}
    for node in ir.nodes:
        if node.parent_id is not None:
            children[node.parent_id].append(node.id)
    metrics: dict[str, tuple[Metric, Metric]] = {}

    def visit(node_id: str) -> tuple[Metric, Metric]:
        if node_id in metrics:
            return metrics[node_id]
        node = nodes[node_id]
        evidence = Evidence(
            status="conditional",
            reference=ROLLUP_FORMULA,
            explanation="仅已实现的逻辑稠密矩阵乘计数；未展开或未计数的叶节点保留未知。",
            assumptions=["1 FMA = 2 FLOPs；不代表物理 kernel 指令或某精度硬件算力。"],
        )
        result: list[Metric] = []
        child_rows = [visit(child) for child in children[node_id]]
        for index, unit in enumerate(("MAC", "FLOPs")):
            value: int | None = None
            subtotal: int | None = None
            status: str = "unknown"
            reason: str | None = node.unsupported_reason or "本批未实现此叶节点的操作计数。"
            formula = ROLLUP_FORMULA
            if node_id in dimensions and node.support == "represented":
                value = dense_matmul_counts(*dimensions[node_id])[index]
                status, reason, formula = "known", None, MATMUL_FORMULA
            elif child_rows:
                children_metrics = [row[index] for row in child_rows]
                total = sum(
                    int(metric.value if metric.value is not None else metric.known_subtotal or 0)
                    for metric in children_metrics
                )
                if all(metric.status == "known" for metric in children_metrics):
                    value, status, reason = total, "known", None
                else:
                    subtotal, status = total, "incomplete"
                    reason = "至少一个后代未展开或未计数；小计不包含未知部分。"
            result.append(
                Metric.model_validate(
                    {
                        "value": value,
                        "unit": unit,
                        "status": status,
                        "reason": reason,
                        "known_subtotal": subtotal,
                        "formula_ref": formula,
                        "evidence": evidence.model_dump(),
                    }
                )
            )
        metrics[node_id] = (result[0], result[1])
        return metrics[node_id]

    rows = []
    for node in ir.nodes:
        macs, flops = visit(node.id)
        for name, metric in (("macs", macs), ("flops", flops)):
            rows.append(
                NodeMetric.model_validate(
                    {
                        "node_id": node.id,
                        "name": name,
                        "precision": KnownText(value=None, reason=UNKNOWN_PRECISION).model_dump(),
                        "metric": metric.model_dump(),
                    }
                )
            )
    return AnalysisResult(formula_version=FORMULA_VERSION, completeness="partial", metrics=rows)
