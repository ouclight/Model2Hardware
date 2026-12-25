"""Conditional Marlin GEMM2 writeback and direct top-k reduction (F09-L)."""

from collections import defaultdict
from pathlib import Path

from model2hardware.activation_boundaries import FORMULA as ACCESS
from model2hardware.contracts import (
    AnalysisResult,
    Evidence,
    KnownText,
    Metric,
    Shape,
    Tensor,
    WorkloadIR,
)
from model2hardware.expert_workspace import verify_workspace
from model2hardware.runtime_profile import (
    EXPERT_DOWN_SPEC,
    ExpertDownProfile,
    load_runtime_baseline,
)
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

LAYERS = range(1, 93)
MARLIN = "csrc/moe/marlin_moe_wna16/"
WRAPPER = "vllm/model_executor/layers/fused_moe/experts/marlin_moe.py"
REDUCTION = "csrc/moe/moe_align_sum_kernels.cu"
SOURCES = {
    WRAPPER: "29e04ba6bf91193c6cb0c25708c6d18ebc7628490e070d02998fee9b8a503c42",
    MARLIN + "ops.cu": "1b4728cb3c00ecc1c47fe592ba31a835d6e3bd0dd1f203c7ca241464567ca49c",
    MARLIN
    + "marlin_template.h": "859b4dc5d242c0a7b1799680eca44c13a5fbfc319738d29c429b357d7b6d7d54",
    REDUCTION: "bc362844967500ad76b5ad063664c3968e766debca1dd549514860f3ff3f0710",
}


def expert_down_evidence(root: Path, profile: ExpertDownProfile) -> Evidence:
    parent = load_runtime_baseline(
        Path(f"evals/m2/kimi3_runtime_kda_recurrence_{profile.mode}.json")
    )
    for path, sha in SOURCES.items():
        _read_verified(root / "runtimes/vllm" / RUNTIME_COMMIT / path, sha, 1024**2)
    return Evidence(
        status="conditional",
        reference=EXPERT_DOWN_SPEC,
        explanation="Marlin 在 GEMM2 输出端加权，moe_sum 直接归并到调用方目标。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            "单行 Marlin W4A16，BF16 激活，16 个有效槽。无 expert_map、LoRA、hook 或输入端加权。",
            "非原子 FP32 归约，调用成功，连续目标匹配且无需复制。工作区峰值未知。",
            *(f"{path} SHA-256={sha}" for path, sha in SOURCES.items()),
        ],
    )


def apply_expert_down(
    ir: WorkloadIR, analysis: AnalysisResult, phase: str, evidence: Evidence
) -> None:
    if evidence.status != "conditional" or evidence.reference != EXPERT_DOWN_SPEC:
        raise ValueError("missing Marlin writeback conditions")
    verify_workspace()
    ts = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    nodes = {n.id: n.operator for n in ir.nodes}
    aliases: dict[str, set[str]] = defaultdict(set)
    inputs: dict[str, set[str]] = defaultdict(set)
    for t in ir.tensors:
        aliases[t.storage_id].add(t.id)
        for user in t.consumers:
            inputs[user].add(t.id)
    metrics: dict[tuple[str, str], Metric] = {
        (m.node_id, m.name): m.metric for m in analysis.metrics
    }

    def check(key: str, field: str, amount: int | None) -> None:
        m = metrics.get((key, field))
        unit = {"macs": "MAC", "flops": "FLOPs"}.get(field, "B")
        count = unit != "B"
        if (
            m is None
            or m.unit != unit
            or m.status != ("known" if count else "unknown" if amount is None else "incomplete")
            or m.value != (amount if count else None)
            or m.known_subtotal != (None if count else amount)
            or (not count and amount is not None and m.formula_ref != ACCESS)
        ):
            raise ValueError(key + " " + field)

    pending: list[tuple[Tensor, Tensor, Tensor]] = []
    for i in LAYERS:
        f = f"{phase}.layer.{i:03d}.ffn."
        b = f + "selected_experts."
        ids = f + "router.topk.out"
        route = f + "router.runtime_routing.out"
        view = b + "weight_view.out"
        d, w, c = b + "down_proj", b + "weighted", b + "combine"
        if (
            ts[ids].storage_dtype.value != "INT32"
            or ts[ids].shape.value != [1, 1, 16]
            or ts[route].shape.value != [1, 1, 16]
            or ts[route].storage_dtype.value != "FP32"
            or ts[view].shape.value != [1, 1, 16, 1]
            or ts[view].storage_dtype.value != "FP32"
            or aliases[route + ".storage"] != {route, view}
            or inputs[b + "weight_view"] != {route}
            or nodes[b + "weight_view"] != "reshape"
            or ts[view].consumers != [w]
            or inputs[b + "down_gather"] != {b + "down_bank", ids}
            or ts[b + "situ.cast_back.out"].shape.value != [1, 1, 16, 3072]
            or ts[b + "down_format.out"].shape.value != [16, 3072, 3584]
        ):
            raise ValueError("invalid expert inputs: " + b)
        # IDs are a control dependency of combine, never an arithmetic operand.
        for key, op, args, users, read, write in (
            (
                d,
                "expert_batched_matmul",
                {b + "situ.cast_back.out", b + "down_format.out"},
                [w],
                98304,
                114688,
            ),
            (w, "multiply", {d + ".out", view}, [c], None, None),
            (
                c,
                "reduce_sum",
                {w + ".out", ids},
                [f + "routed_norm.normalize", f + "routed_norm.square"],
                114688,
                7168,
            ),
        ):
            t = ts[key + ".out"]
            sid = t.storage_id
            if (
                nodes[key] != op
                or inputs[key] != args
                or t.producer != key
                or sorted(t.consumers) != users
                or t.shape.value != ([1, 1, 3584] if key == c else [1, 1, 16, 3584])
                or t.storage_dtype.value is not None
                or t.stored_shape.value is not None
                or t.compute_dtype.value != ("BF16" if key == d else None)
                or t.accumulation_dtype.value != ("FP32" if key == d else None)
                or sid != t.id + ".storage"
                or aliases[sid] != {t.id}
                or stores[sid].category != "activation"
                or stores[sid].capacity.status != "unknown"
            ):
                raise ValueError(key)
            check(key, "logical_read", read)
            check(key, "logical_write", write)
            check(key, "macs", 16 * 3072 * 3584 if key == d else 0)
            check(
                key, "flops", 2 * 16 * 3072 * 3584 if key == d else (16 if key == w else 15) * 3584
            )
        pending.append((ts[d + ".out"], ts[w + ".out"], ts[c + ".out"]))

    def explain(t: Tensor, text: str) -> Evidence:
        note = evidence.model_copy(update={"explanation": text})
        t.evidence = [note, *t.evidence[1:]]
        return note

    for down, weighted, combine in pending:
        reason = "加权前投影在内核中转为 BF16，未独立写出。down_proj 写小计 114688 B 已含带权结果。"
        note = explain(down, reason)
        down.storage_dtype = KnownText(value=None, reason=reason)
        down.stored_shape = Shape(value=None, reason=reason)
        cap = stores[down.storage_id].capacity
        cap.reason = reason
        cap.evidence = note
        weighted.compute_dtype = KnownText(value="BF16", reason=None)
        combine.accumulation_dtype = KnownText(value="FP32", reason=None)
        for t, rows, rule, text in (
            (
                weighted,
                16,
                "F-C-EXPERT-WEIGHTED-1",
                "FP32 路由权重转 BF16 后相乘。"
                "SiTU 消费后复用 workspace2 前 114688 B，写入已归 down_proj。",
            ),
            (
                combine,
                1,
                "F-C-EXPERT-COMBINE-1",
                "moe_sum 沿 16 个槽以 FP32 累加，直接写入 BF16 目标 7168 B。"
                "top-k ID 仅为控制依赖。",
            ),
        ):
            t.storage_dtype = KnownText(value="BF16", reason=None)
            t.stored_shape = Shape(value=[rows, 3584], reason=None)
            stores[t.storage_id].capacity = Metric(
                status="known",
                unit="B",
                value=rows * 3584 * 2,
                reason=None,
                known_subtotal=None,
                formula_ref=rule,
                evidence=explain(t, text),
            )
