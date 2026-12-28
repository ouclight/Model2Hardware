"""F09-I. Cold MLA BMM outputs and the flattened attn_out alias."""

from collections import defaultdict
from pathlib import Path

from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import (
    AnalysisResult,
    Evidence,
    KnownText,
    Metric,
    Shape,
    Tensor,
    WorkloadIR,
)
from model2hardware.mla_linear_storage import LAYERS
from model2hardware.mla_projection import FORMULA, check_views, cold_views
from model2hardware.runtime_profile import MLA_BMM_SPEC, MLABMMProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

CACHE = "docs/M2_F03C_INTEGRATION_SPEC.md#3-c2-缓存与调用边界"
PROOFS = {
    "vllm/models/kimi_k3/nvidia/ops/fused_mla_key_concat_kv_cache.py": (
        "2db7adbdf6a907ccdccfe54e98aa5a8c0f86aad4d8c871918594c223daeb5045"
    ),
    "vllm/v1/attention/backends/mla/triton_mla.py": (
        "0ec52ad03a8aeac9b8231f0166eb66151ab74d8a0632cdf631119d1541d97087"
    ),
}


def mla_bmm_evidence(root: Path, profile: MLABMMProfile) -> Evidence:
    parent = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_linear_{profile.mode}.json"))
    for name, sha in PROOFS.items():
        _read_verified(root / "runtimes/vllm" / RUNTIME_COMMIT / name, sha, 1024**2)
    return Evidence(
        status="conditional",
        reference=MLA_BMM_SPEC,
        explanation="MLA 双 BMM 使用同一份冷加载权重的两个视图，输出有效载荷按 BF16 记录。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            "单行 NoPE，TP=DCP=1，未量化冷加载，TRITON_MLA 和 BF16 缓存。",
            "CUDA eager 稠密 bmm 成功，TunableOp 关闭，无 autocast、编译改写或类型覆盖。",
            "q_absorb 新建连续结果，v_expand 直接写入预分配目标。内部计算与累加精度未知。",
            *(f"{name} SHA-256={sha}" for name, sha in PROOFS.items()),
        ],
    )


def note(text: str) -> Evidence:
    return Evidence(
        status="conditional",
        reference=MLA_BMM_SPEC,
        explanation=text,
        assumptions=["BF16 有效载荷，沿用 F03 读写归属。共享视图不另计，完整峰值未知。"],
    )


def apply_mla_bmm(
    ir: WorkloadIR, analysis: AnalysisResult, phase: str, evidence: Evidence, checkpoint: Checkpoint
) -> None:
    if evidence.reference != MLA_BMM_SPEC or evidence.status != "conditional":
        raise ValueError("missing MLA BMM conditions")
    uk, uv = cold_views(96, 512, 128, 128)
    check_views(uk, uv)
    stores = {s.id: s for s in ir.storages}
    ts = {t.id: t for t in ir.tensors}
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

    def check(
        key: str,
        field: str,
        value: int | None,
        formula: str | None = None,
        *,
        subtotal: bool = False,
    ) -> None:
        m = metrics[key, field]
        unit = {"macs": "MAC", "flops": "FLOPs"}.get(field, "B")
        status = "incomplete" if subtotal else "unknown" if value is None else "known"
        if (m.unit, m.status, m.value, m.known_subtotal) != (
            unit,
            status,
            None if subtotal else value,
            value if subtotal else None,
        ) or (formula and m.formula_ref != formula):
            raise ValueError("unexpected MLA BMM charge: " + key + " " + field)

    pending: list[tuple[Tensor, list[int], Evidence]] = []
    capacities: dict[str, Metric] = {}
    for i in LAYERS:
        name = f"language_model.model.layers.{i}.self_attn.kv_b_proj.weight"
        w = checkpoint.entries.get(name)
        if (
            w is None
            or w.name != name
            or w.header not in checkpoint.files
            or w.shape != (24576, 512)
            or w.dtype != "BF16"
            or w.nbytes != 25165824
        ):
            raise ValueError("unexpected MLA BMM weight: " + name)
        p = f"{phase}.layer.{i:03d}.attention."
        bank = p + "kv_b_weight"
        sid = bank + ".storage"
        cap = stores[sid].capacity
        if (
            stores[sid].category != "weight"
            or (cap.status, cap.unit, cap.value) != ("known", "B", 25165824)
            or aliases[sid] != {bank, p + "w_uk.out", p + "w_uv.out"}
            or ts[bank].storage_id != sid
            or ts[bank].stored_shape.value != [24576, 512]
            or ts[bank].storage_dtype.value != "BF16"
            or ts[bank].shape.value != [512, 96, 256]
        ):
            raise ValueError("unexpected MLA BMM bank: " + bank)
        q, pv, flat = ts[p + "q_nope.out"], ts[p + "pv.out"], ts[p + "flatten.out"]
        if (
            q.storage_id != p + "q_b_proj.out.storage"
            or q.storage_dtype.value != "BF16"
            or q.stored_shape.value != [96, 128]
            or "行跨度 384 B" not in q.evidence[0].explanation
            or pv.storage_id != p + "pv.out.storage"
            or pv.storage_dtype.value is not None
            or inputs[p + "q_concat"] != {p + "q_absorb.out", p + "q_shared.out"}
            or inputs[p + "gate_mul"] != {flat.id, p + "output_sigmoid.out"}
        ):
            raise ValueError("unexpected MLA BMM boundary: " + p)
        if (
            nodes[p + "flatten"] != "reshape"
            or flat.producer != p + "flatten"
            or inputs[p + "flatten"] != {p + "v_expand.out"}
            or flat.consumers != [p + "gate_mul"]
            or flat.storage_id != p + "v_expand.out.storage"
            or flat.shape.value != [1, 1, 12288]
            or flat.storage_dtype.value is not None
            or flat.stored_shape.value is not None
        ):
            raise ValueError("unexpected MLA flatten: " + p)
        for field, gate in (("logical_read", 49152), ("logical_write", 24576)):
            check(p + "q_concat", field, 110592, CACHE)
            check(p + "pv", field, 0 if field == "logical_read" else 96 * 513 * 2, CACHE)
            check(p + "gate_mul", field, gate, subtotal=True)
            check(p + "flatten", field, None)
        pending.append(
            (flat, [1, 12288], note("flatten 与 v_expand 共享预分配 attn_out 的 24576 B。"))
        )
        for role, x, weight, user, view, step, target in (
            ("q_absorb", q, "w_uk", "q_concat", uk, 192, "新建连续输出"),
            (
                "v_expand",
                pv,
                "w_uv",
                "flatten",
                uv,
                512,
                "仅取 latent O，不读 LSE，直接写入预分配 attn_out",
            ),
        ):
            _, k, n = view.shape
            key = p + role
            wid = p + weight
            wt, y = ts[wid + ".out"], ts[key + ".out"]
            dest = key + ".out.storage"
            peers = {y.id, flat.id} if role == "v_expand" else {y.id}
            if (
                nodes[wid] != "weight_view"
                or inputs[wid] != {bank}
                or wt.producer != wid
                or wt.storage_id != sid
                or wt.consumers != [key]
                or wt.storage_dtype.value != "BF16"
                or wt.shape.value != [96, k, n]
                or wt.stored_shape.value != [96, k, n]
            ):
                raise ValueError("unexpected MLA BMM view: " + wid)
            if (
                nodes[key] != "batched_matmul"
                or inputs[key] != {x.id, wt.id}
                or x.producer != x.id.removesuffix(".out")
                or x.consumers != [key]
                or x.shape.value != [1, 1, 96, k]
                or y.producer != key
                or y.consumers != [p + user]
                or y.shape.value != [1, 1, 96, n]
                or any(
                    a.value is not None
                    for a in (
                        y.storage_dtype,
                        y.stored_shape,
                        y.compute_dtype,
                        y.accumulation_dtype,
                    )
                )
                or y.storage_id != dest
                or aliases[dest] != peers
                or stores[dest].category != "activation"
                or stores[dest].capacity.status != "unknown"
            ):
                raise ValueError("unexpected MLA BMM output: " + key)
            mac, size = 96 * k * n, 96 * n * 2
            check(key, "macs", mac)
            check(key, "flops", 2 * mac)
            check(wid, "logical_read", 0)
            check(wid, "logical_write", 0)
            check(key, "logical_read", 2 * (mac + 96 * k), FORMULA)
            check(key, "logical_write", size, FORMULA)
            info = note(
                f"{role} 调用 [96,1,{n}]，输入头跨度 {2 * step} B，输出头跨度 {2 * n} B。"
                f"权重偏移 {view.offset} 元素，步长 {view.stride}。{target}。"
            )
            pending.append((y, [96, n], info))
            capacities[dest] = Metric(
                status="known",
                value=size,
                unit="B",
                reason=None,
                known_subtotal=None,
                formula_ref="F-C-MLA-BMM-1",
                evidence=note(f"{role} 有效容量 {size} B。"),
            )
    for tensor, shape, proof in pending:
        tensor.storage_dtype = KnownText(value="BF16", reason=None)
        tensor.stored_shape = Shape(value=shape, reason=None)
        tensor.evidence = [proof, *tensor.evidence[1:]]
    for dest, capacity in capacities.items():
        stores[dest].capacity = capacity
