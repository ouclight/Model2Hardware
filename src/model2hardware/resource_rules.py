"""M2 C logical rules. No hardware instruction, dtype or materialization inference."""

import math
from dataclasses import dataclass
from itertools import zip_longest

from model2hardware.contracts import GraphNode, Tensor
from model2hardware.selection_counts import selection_counts


@dataclass(frozen=True)
class OperatorSpec:
    """Private build-time semantics; deliberately not a serialized contract extension."""

    inputs: tuple[str, ...]
    output: str
    contraction: str | None = None
    reduction_axes: tuple[int, ...] | None = None
    integer: bool = False
    parameter_independent: bool = False
    mxfp4_group_size: int | None = None
    fused_topk: bool = False


@dataclass(frozen=True)
class Counts:
    macs: int | None
    flops: int | None
    special: int | None
    rule: str
    note: str
    special_rule: str | None = None


def elements(shape: list[int]) -> int:
    if not shape or any(type(size) is not int or size < 0 for size in shape):
        raise ValueError("shape must have nonnegative integer dimensions")
    return math.prod(shape)


def contraction_counts(
    expression: str, inputs: list[list[int]], output: list[int]
) -> tuple[int, int]:
    """Count an explicit two-operand contraction with exact named dimensions.

    No implicit broadcasting, ellipsis, diagonal extraction or output reduction.
    Batch dimensions are named once, so heads/top-k are not counted twice.
    """
    if expression.count("->") != 1:
        raise ValueError("invalid contraction expression")
    left, result = expression.split("->")
    terms = left.split(",")
    if len(terms) != 2 or len(inputs) != 2:
        raise ValueError("contraction needs two operands")
    dimensions: dict[str, int] = {}
    for axes, shape in zip([*terms, result], [*inputs, output], strict=True):
        elements(shape)
        if (
            len(axes) != len(shape)
            or not axes.isascii()
            or not axes.isalpha()
            or len(set(axes)) != len(axes)
        ):
            raise ValueError("invalid contraction axes/rank")
        for axis, size in zip(axes, shape, strict=True):
            if size <= 0 or (axis in dimensions and dimensions[axis] != size):
                raise ValueError("contraction dimensions disagree")
            dimensions[axis] = size
    available = set(terms[0]) | set(terms[1])
    contracted = available - set(result)
    if (
        not set(result) <= available
        or not contracted
        or not contracted <= (set(terms[0]) & set(terms[1]))
    ):
        raise ValueError("contraction has invalid reduction indices")
    macs = math.prod(dimensions[axis] for axis in sorted(available))
    return macs, 2 * macs


def reduction_counts(shape: list[int], output: list[int], axes: tuple[int, ...]) -> tuple[int, int]:
    """Return (binary reduction operations, output groups)."""
    n, groups = elements(shape), elements(output)
    if not axes or any(
        type(axis) is not int or not -len(shape) <= axis < len(shape) for axis in axes
    ):
        raise ValueError("invalid reduction axes")
    normalized = {axis % len(shape) for axis in axes}
    if len(normalized) != len(axes):
        raise ValueError("duplicate reduction axes")
    removed = [size for axis, size in enumerate(shape) if axis not in normalized]
    kept = [1 if axis in normalized else size for axis, size in enumerate(shape)]
    if output not in (removed, kept) or any(shape[axis] == 0 for axis in normalized):
        raise ValueError("reduction output shape disagrees or empty reduction")
    return n - groups, groups


def broadcast_shape(shapes: list[list[int]]) -> list[int]:
    result: list[int] = []
    for shape in shapes:
        elements(shape)
        merged = []
        for a, b in zip_longest(reversed(result), reversed(shape), fillvalue=1):
            if a != b and a != 1 and b != 1:
                raise ValueError("invalid elementwise broadcast")
            merged.append(b if a == 1 else a)
        result = list(reversed(merged))
    return result


def dense_storage_bytes(shape: list[int], storage_bits: int) -> int:
    """F-C-STORAGE-1: caller must establish unpacked, contiguous, unpadded storage."""
    if type(storage_bits) is not int or storage_bits not in (8, 16, 32, 64):
        raise ValueError("unsupported unpacked storage width")
    return elements(shape) * (storage_bits // 8)


def grouped_storage_bytes(
    shape: list[int], *, value_bits: int, group_elements: int, scale_bits: int
) -> int:
    """Whole last-axis groups, byte-aligned rows/scales, no padding/zero-points."""
    count = elements(shape)
    if any(type(x) is not int or x <= 0 for x in (value_bits, group_elements, scale_bits)):
        raise ValueError("invalid packed format")
    if shape[-1] % group_elements or shape[-1] * value_bits % 8 or scale_bits % 8:
        raise ValueError("packed layout requires whole groups and byte alignment")
    return count * value_bits // 8 + count // group_elements * (scale_bits // 8)


def operator_counts(node: GraphNode, spec: OperatorSpec, tensors: dict[str, Tensor]) -> Counts:
    unknown = Counts(None, None, None, "F-C-UNKNOWN", node.unsupported_reason or "算子计数未实现。")
    if node.support == "unsupported" and not (
        spec.parameter_independent and node.operator == "add_scalar"
    ):
        return unknown
    raw_shapes = [tensors[key].shape.value for key in (*spec.inputs, spec.output)]
    if any(shape is None for shape in raw_shapes):
        return Counts(None, None, None, "F-C-UNKNOWN", "缺少逻辑 shape。")
    shapes = [shape for shape in raw_shapes if shape is not None]
    inputs, output = shapes[:-1], shapes[-1]
    size = elements(output)
    for shape in inputs:
        elements(shape)
    kind = node.operator
    if kind == "mxfp4_group_decode":
        if (
            spec.mxfp4_group_size != 32
            or inputs != [output]
            or len(output) != 3
            or not size
            or output[1] % 32
        ):
            raise ValueError("expected complete MXFP4 groups of 32 along K")
        return Counts(
            0,
            size,
            size,
            "F-C-MXFP4-1",
            "每个选中权重计一次组缩放乘法及一次逻辑解码请求。指数修正、加载重排与重复解码不另计。",
        )
    if kind in {"matmul", "batched_matmul", "expert_batched_matmul", "state_matvec"}:
        if spec.contraction is None:
            return Counts(None, None, None, "F-C-UNKNOWN", "未注册明确的收缩维度。")
        macs, flops = contraction_counts(spec.contraction, inputs, output)
        return Counts(macs, flops, 0, "F-C-CONTRACT-1", spec.contraction + "; FMA=2 FLOPs")
    if kind in {"reduce_sum", "reduce_mean", "reduce_max", "argmax"}:
        if len(inputs) != 1 or spec.reduction_axes is None:
            raise ValueError("reduction needs one numeric operand and explicit axes")
        operations, groups = reduction_counts(inputs[0], output, spec.reduction_axes)
        if kind in {"reduce_max", "argmax"}:
            return Counts(0, 0, operations, "F-C-COMPARE-1", "逻辑比较；非浮点算术。")
        return Counts(
            0,
            operations + (groups if kind == "reduce_mean" else 0),
            0,
            "F-C-REDUCE-1",
            f"axes={spec.reduction_axes}; 加法 N-G，mean 另加 G 次除法。",
        )
    if kind in {"add", "elementwise_add", "subtract", "multiply", "divide", "scale", "add_scalar"}:
        unary = kind in {"scale", "add_scalar"} or (kind == "multiply" and len(inputs) == 1)
        if len(inputs) != (1 if unary else 2) or broadcast_shape(inputs) != output:
            raise ValueError("elementwise input/output shape disagrees")
        return Counts(
            0,
            0 if spec.integer else size,
            size if spec.integer else 0,
            "F-C-INTEGER-1" if spec.integer else "F-C-ELEMENT-1",
            "显式整数操作。" if spec.integer else "每个输出元素一次逻辑算术；不做常量消除。",
        )
    if kind == "outer_product":
        if (
            len(inputs) != 2
            or any(len(shape) != 4 or shape[1] != 1 for shape in inputs)
            or inputs[0][:3] != inputs[1][:3]
            or output != [inputs[0][0], inputs[0][2], inputs[0][3], inputs[1][3]]
        ):
            raise ValueError("outer product dimensions disagree")
        return Counts(0, size, 0, "F-C-ELEMENT-1", "逐元素外积乘法；未在此节点累加。")
    if kind in {"exp", "tanh", "sigmoid", "rsqrt", "cast"}:
        if inputs != [output]:
            raise ValueError("unary operator must preserve shape")
        return Counts(0, 0, size, "F-C-SPECIAL-1", f"{kind} 的逻辑调用/转换请求次数。")
    if kind == "topk_indices":
        if len(inputs) != 1 or inputs[0][:-1] != output[:-1] or output[-1] > inputs[0][-1]:
            raise ValueError("invalid top-k shape")
        if spec.fused_topk:
            if (
                inputs != [[1, 1, 896]]
                or output != [1, 1, 16]
                or tensors[spec.output].storage_dtype.value != "INT32"
            ):
                raise ValueError("invalid fused single-row Top-K")
            parts = selection_counts(inputs[0][-1], output[-1])
            return Counts(
                0,
                0,
                parts["conditional_order_comparisons"],
                "F-C-COMPARE-1",
                "CUDA 融合单组 896 选 16，FP32 校正分数与索引组合键，有限同分取较小索引。"
                "4 个工作 warp、1 个归并 warp，含 128 个填充位置。"
                "二元顺序比较等价数 3072 + 32 + 80 × 31，不计相等及控制判断，不代表硬件指令数。",
                special_rule="F-C-COMPARE-2",
            )
        return Counts(0, 0, None, "F-C-COMPARE-1", "top-k 比较算法未核验，不套排序复杂度。")
    if kind in {
        "reshape",
        "weight_view",
        "identity",
        "valid_prefix_mask",
        "slice",
        "stack",
        "concat",
        "embedding_lookup",
        "dispatch",
        "gather",
        "gather_weights",
        "cache_append",
        "state_write",
        "block_write",
        "scenario_constant",
    }:
        if kind in {"identity", "valid_prefix_mask", "state_write", "block_write"} and inputs != [
            output
        ]:
            raise ValueError("copy/identity must preserve logical shape")
        if kind == "reshape" and (len(inputs) != 1 or elements(inputs[0]) != size):
            raise ValueError("reshape must preserve element count")
        return Counts(0, 0, 0, "F-C-MOVE-1", "无显式浮点算术；不代表零字节或零延迟。")
    return unknown
