"""F02 logical convolution boundary. Metadata controls addressing, not data size."""

from model2hardware.access_regions import BoundaryAccess, RegionMember, VerifiedAccessRegion
from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import Evidence, GraphNode, KnownText, SourceFile, Storage, Tensor
from model2hardware.conv_conditions import CASES_SHA256
from model2hardware.resource_analysis import AccessPlan

FORMULA_VERSION = "m2-resource-3-kda-conv"
CONDITIONS = (
    f"F02 条件清单 SHA-256={CASES_SHA256}；F01 eager Marlin、C8 BF16 投影，"
    "C7 V1 GPU 非 align 普通 Decode；两次调用各读一次 INT32 decode_conv_indices。"
)


def members(attn: str, h: int, d: int, w: int) -> tuple[RegionMember, ...]:
    root = attn + ".convolution"
    meta = attn.rsplit(".layer.", 1)[0] + ".metadata.addressing.out"
    base = (1, 3, h, d)
    result = []

    def add(name: str, op: str, inputs: tuple[str, ...], shape: tuple[int, ...]) -> str:
        key = root + "." + name
        result.append(RegionMember(key, root, op, inputs, key + ".out", shape))
        return key + ".out"

    stack = add("qkv_stack", "stack", tuple(attn + f".{c}_proj.out" for c in "qkv"), (*base, 1))
    cast = add("input_cast", "cast", (stack,), (*base, 1))
    window = add("window", "concat", (attn + ".conv_history.before", cast, meta), (*base, w))
    product = add("product", "multiply", (window, root + ".weight"), (*base, w))
    total = add("sum", "reduce_sum", (product,), base)
    sig = add("sigmoid", "sigmoid", (total,), base)
    silu = add("silu", "multiply", (total, sig), base)
    history = add("history_shift", "slice", (window,), (*base, w - 1))
    for c in "qkv":
        add(c, "slice", (silu,), (1, 1, h, d))
    write = attn + ".conv_history_write"
    result.append(
        RegionMember(write, attn, "state_write", (history,), write + ".out", (*base, w - 1))
    )
    return tuple(result)


def accesses(attn: str, length: int, w: int, verified: bool) -> tuple[BoundaryAccess, ...]:
    root = attn + ".convolution"
    write = attn + ".conv_history_write"
    n = 3 * length
    return (
        *(
            BoundaryAccess(
                "mixed_qkv",
                "read",
                i * length,
                length,
                root + ".qkv_stack",
                attn + f".{c}_proj.out",
                2,
                None,
            )
            for i, c in enumerate("qkv")
        ),
        BoundaryAccess(
            "state",
            "read",
            0,
            n * (w - 1),
            root + ".window",
            attn + ".conv_history.before",
            2,
            None,
        ),
        BoundaryAccess("state_indices", "read", 0, 1, root + ".window", None, 4, None),
        BoundaryAccess(
            "weight",
            "read",
            0,
            n * w,
            root + ".product",
            root + ".weight",
            4 if verified else None,
            None if verified else "卷积参数头部缺失，无法核实完整 FP32 权重读取",
        ),
        BoundaryAccess("state", "write", 0, n * (w - 1), write, write + ".out", 2, None),
        *(
            BoundaryAccess(
                "packed_qkv",
                "write",
                i * length,
                length,
                root + "." + c,
                root + f".{c}.out",
                2,
                None,
            )
            for i, c in enumerate("qkv")
        ),
    )


def convolution_region(
    attn: str,
    index: int,
    h: int,
    d: int,
    w: int,
    checkpoint: Checkpoint,
    tensors: dict[str, Tensor],
    profile_hash: str,
    source: SourceFile,
) -> VerifiedAccessRegion:
    root = attn + ".convolution"
    length = h * d
    receipts = []
    for c in "qkv":
        name = f"language_model.model.layers.{index}.self_attn.{c}_conv1d.weight"
        entry = checkpoint.entries.get(name)
        if entry is None:
            continue
        if (
            entry.name != name
            or entry.dtype != "F32"
            or entry.shape != (length, 1, w)
            or entry.header not in checkpoint.files
        ):
            raise ValueError("invalid convolution weight binding")
        receipt = checkpoint.files[entry.header]
        receipts.append(f"{name}: {receipt.url} SHA-256={receipt.sha256}")
    verified = len(receipts) == 3
    weight = tensors[root + ".weight"]
    if weight.storage_dtype.value != (
        "FP32" if verified else None
    ) or weight.stored_shape.value != ([3 * length, 1, w] if verified else None):
        raise ValueError("convolution header/runtime weight conflict")
    proof = Evidence(
        status="conditional",
        reference=source.url,
        explanation="BF16 packed 缓冲的逻辑切片；不表示独立分配，未推断累加类型。",
        assumptions=[CONDITIONS, f"profile SHA-256={profile_hash}"],
    )
    for c in "qkv":
        for key in (attn + f".{c}_proj.out", root + f".{c}.out"):
            tensor = tensors[key]
            if tensor.storage_dtype.value not in (None, "BF16"):
                raise ValueError("conflicting packed dtype")
            tensor.storage_dtype = KnownText(value="BF16", reason=None)
            if proof not in tensor.evidence:
                tensor.evidence.append(proof.model_copy(deep=True))
    return VerifiedAccessRegion(
        id=attn + ".runtime.convolution.v2",
        root=root,
        sibling=attn + ".conv_history_write",
        members=members(attn, h, d, w),
        accesses=accesses(attn, length, w, verified),
        replaced_plan_ids=(root + ".product",),
        profile_sha256=profile_hash,
        source_url=source.url,
        source_sha256=source.sha256,
        source_symbol="causal_conv1d_update / packed Decode",
        parameter_evidence=(
            CONDITIONS,
            "BF16 同型 input_cast 无独立副本；packed 输出按 Q/K/V 分片归属。",
            *receipts,
        ),
        kind="convolution",
    )


def check_pairs(
    regions: tuple[VerifiedAccessRegion, ...],
    plans: dict[str, AccessPlan],
    nodes: dict[str, GraphNode],
    tensors: dict[str, Tensor],
    storages: dict[str, Storage],
    inputs: dict[str, set[str]],
) -> None:
    from model2hardware.kda_convolution import _check_targets

    by_root = {r.root: r for r in regions}
    roots = {key for key in nodes if key.endswith(".attention.convolution")}
    if (
        not roots
        or len(regions) != 2 * len(roots)
        or len(by_root) != len(regions)
        or len({r.profile_sha256 for r in regions}) != 1
    ):
        raise ValueError("incomplete or duplicate F02 regions")
    refs: dict[str, set[str]] = {}
    for tensor in tensors.values():
        refs.setdefault(tensor.storage_id, set()).add(tensor.id)
    for root in sorted(roots):
        attn = root.removesuffix(".convolution")
        rec = attn + ".recurrence"
        conv, paired = by_root.get(root), by_root.get(rec)
        if (
            conv is None
            or paired is None
            or conv.kind != "convolution"
            or paired.kind != "paired_recurrence"
            or conv.sibling != attn + ".conv_history_write"
            or paired.sibling != attn + ".recurrent_write"
        ):
            raise ValueError("invalid convolution/recurrence pair")
        weight = tensors.get(root + ".weight")
        dims = weight.shape.value if weight else None
        if (
            weight is None
            or not dims
            or len(dims) != 4
            or dims[0] != 3
            or min(dims) < 1
            or dims[-1] < 2
        ):
            raise ValueError("invalid convolution dimensions")
        _, h, d, w = dims
        length = h * d
        _check_targets(attn, h, d, w, nodes, tensors, storages, refs, inputs)
        metadata = root.rsplit(".layer.", 1)[0] + ".metadata.addressing.out"
        if (
            tensors[metadata].producer != metadata.removesuffix(".out")
            or tensors[metadata].consumers.count(root + ".window") != 1
            or tensors[metadata].shape.value != [1]
        ):
            raise ValueError("invalid Decode addressing control")
        for name in ("input_cast", "qkv_stack"):
            if tensors[root + "." + name + ".out"].storage_dtype.value not in (None, "BF16"):
                raise ValueError("conflicting convolution cast dtype")
        plan = plans.get(root + ".product")
        known = weight.storage_dtype.value == "FP32"
        if (
            plan is None
            or weight.storage_dtype.value not in (None, "FP32")
            or weight.stored_shape.value != ([3 * length, 1, w] if known else None)
            or weight.consumers != [root + ".product"]
            or {a.tensor_id: a.bytes for a in plan.reads}
            != {weight.id: 12 * length * w if known else None, root + ".window.out": None}
            or any(a.bytes is not None for a in plan.writes)
            or conv.members != members(attn, h, d, w)
            or conv.accesses != accesses(attn, length, w, known)
        ):
            raise ValueError("invalid convolution plan, coverage or width")
        reads = []
        for i, (c, owner) in enumerate(
            zip("qkv", ("q_l2.cast", "k_l2.cast", "error"), strict=True)
        ):
            projection = attn + f".{c}_proj"
            x = tensors.get(projection + ".out")
            y = tensors.get(root + f".{c}.out")
            if (
                x is None
                or y is None
                or x.producer != projection
                or projection not in nodes
                or nodes[projection].operator != "matmul"
                or nodes[projection].parent_id != attn
                or projection + ".weight" not in inputs[projection]
                or x.shape.value != [1, 1, length]
                or x.consumers != [root + ".qkv_stack"]
                or y.consumers != [rec + "." + owner]
                or x.storage_dtype.value != "BF16"
                or y.storage_dtype.value != "BF16"
            ):
                raise ValueError("invalid packed projection or consumer")
            reads.append(
                BoundaryAccess(
                    "packed_qkv", "read", i * length, length, rec + "." + owner, y.id, 2, None
                )
            )
        if [a for a in paired.accesses if a.buffer == "packed_qkv"] != reads or any(
            a.element_bytes is not None
            for a in paired.accesses
            if a.buffer in {"raw_g", "raw_beta", "out"}
        ):
            raise ValueError("unverified recurrence activation range or width")
