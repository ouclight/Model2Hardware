"""F09-K packed Decode: explain two internal reductions without adding storage."""

from collections import defaultdict
from pathlib import Path
from typing import Any

from model2hardware.activation_boundaries import FORMULA as COPY
from model2hardware.attention_boundaries import RECURRENCE_RULE
from model2hardware.contracts import AnalysisResult, Evidence, KnownText, Metric, Shape, WorkloadIR
from model2hardware.kda_access import _members
from model2hardware.linear_path_sources import output_dependencies
from model2hardware.mla_linear_storage import LAYERS
from model2hardware.runtime_profile import (
    KDA_RECURRENCE_SPEC,
    KDARecurrenceProfile,
    load_runtime_baseline,
)
from model2hardware.snapshots import RUNTIME_RECURRENCE, _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

KDA_LAYERS = tuple(i for i in range(93) if i not in LAYERS)
KERNEL_SHA = "b94860d4af018237f7316fe807c53ab3ab2d50e268e6b1e707d9e170f40aa214"
ACC = "tl.sum 输入为 FP32。参考 Triton 的 core.reduce 不能证明部署版本及实际累加精度。"
REASONS = {
    "prediction": "更新前预测使用衰减状态和归一化 K，结果直接参与误差计算。",
    "readout": "更新后读出使用新状态和缩放 Q，结果经 cast_back 转为 BF16 后才写出临时输出。",
}


def kda_recurrence_evidence(root: Path, profile: KDARecurrenceProfile) -> Evidence:
    parent = load_runtime_baseline(
        Path(f"evals/m2/kimi3_runtime_mla_attention_{profile.mode}.json")
    )
    _read_verified(
        root / "runtimes/vllm" / RUNTIME_COMMIT / RUNTIME_RECURRENCE, KERNEL_SHA, 1024**2
    )
    ref = next(
        row for row in output_dependencies(root)["files"] if row["path"].endswith("/standard.py")
    )
    return Evidence(
        status="conditional",
        reference=KDA_RECURRENCE_SPEC,
        explanation="KDA 内部归约分别使用更新前后的状态。" + ACC,
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            "单行非投机 packed Decode，有效正 slot，BF16 卷积出口，FP32 递推状态。",
            f"{RUNTIME_RECURRENCE} SHA-256={KERNEL_SHA}",
            f"参考 {ref['path']} SHA-256={ref['sha256']}",
        ],
    )


def apply_kda_recurrence(
    ir: WorkloadIR, analysis: AnalysisResult, phase: str, evidence: Evidence, config: dict[str, Any]
) -> None:
    linear = config["linear_attn_config"]
    if (
        evidence.status != "conditional"
        or evidence.reference != KDA_RECURRENCE_SPEC
        or (linear["num_heads"], linear["head_dim"], linear["gate_lower_bound"]) != (96, 128, -5)
        or linear["kda_layers"] != [i + 1 for i in KDA_LAYERS]
    ):
        raise ValueError("invalid packed KDA conditions")
    ts = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    nodes = {n.id: n.operator for n in ir.nodes}
    inputs: dict[str, set[str]] = defaultdict(set)
    aliases: dict[str, set[str]] = defaultdict(set)
    for t in ir.tensors:
        aliases[t.storage_id].add(t.id)
        for user in t.consumers:
            inputs[user].add(t.id)
    metrics: dict[tuple[str, str], Metric] = {
        (m.node_id, m.name): m.metric for m in analysis.metrics
    }

    def check(key: str, field: str, value: int, rule: str | None = None) -> None:
        m = metrics[key, field]
        partial = rule == COPY
        if (m.unit, m.status, m.value, m.known_subtotal) != (
            {"macs": "MAC", "flops": "FLOPs"}.get(field, "B"),
            "incomplete" if partial else "known",
            None if partial else value,
            value if partial else None,
        ) or (rule and m.formula_ref != rule):
            raise ValueError(key + " " + field)

    pending = []
    for layer in KDA_LAYERS:
        a = f"{phase}.layer.{layer:03d}.attention."
        p = a + "recurrence."
        members = {m.id: m for m in _members(a[:-1], 96, 128)}
        for c in "qkv":
            t = ts[a + f"convolution.{c}.out"]
            if t.shape.value != [1, 1, 96, 128] or t.storage_dtype.value != "BF16":
                raise ValueError(t.id)
        reads = {
            "state_float": 6291460,
            "error": 24576,
            "q_l2.cast": 24576,
            "k_l2.cast": 24576,
            "cast_back": 24576,
        }
        write = a + "recurrent_write"
        for role in (
            "state_float",
            "state_decay",
            "prediction",
            "error",
            "delta",
            "outer",
            "update",
            "readout",
            "q_scale",
            "k_l2.normalize",
            "q_l2.cast",
            "k_l2.cast",
            "cast_back",
            "recurrent_write",
        ):
            key = write if role == "recurrent_write" else p + role
            member = members[key]
            if nodes[key] != member.operator or inputs[key] != set(member.inputs):
                raise ValueError(key)
            rule = COPY if role == "cast_back" else RECURRENCE_RULE
            check(key, "logical_read", reads.get(role, 0), rule)
            check(
                key,
                "logical_write",
                6291456 if key == write else 49152 if role == "cast_back" else 0,
                rule,
            )
            if role in ("q_l2.cast", "k_l2.cast"):
                continue
            t = ts[member.output]
            if t.producer != key or t.shape.value != list(member.shape):
                raise ValueError(key)
            if role not in ("cast_back", "recurrent_write") and (
                t.compute_dtype.value != "FP32"
                or sorted(t.consumers) != sorted(m.id for m in members.values() if t.id in m.inputs)
            ):
                raise ValueError(key)
            if role in REASONS:
                check(key, "macs", 1572864)
                check(key, "flops", 3145728)
                sid = t.storage_id
                if (
                    sid != t.id + ".storage"
                    or aliases[sid] != {t.id}
                    or stores[sid].category != "activation"
                    or stores[sid].capacity.status != "unknown"
                    or any(
                        x.value is not None
                        for x in (t.storage_dtype, t.stored_shape, t.accumulation_dtype)
                    )
                ):
                    raise ValueError(key)
                pending.append((t, REASONS[role]))
        sid = a + "recurrent.storage"
        state = stores[sid]
        if (
            aliases[sid] != {a + "recurrent.before", write + ".out"}
            or state.category != "persistent_state"
            or (state.capacity.status, state.capacity.known_subtotal) != ("incomplete", 6291456)
        ):
            raise ValueError(sid)
        for tid in aliases[sid]:
            t = ts[tid]
            if (
                t.storage_dtype.value != "FP32"
                or t.shape.value != [1, 96, 128, 128]
                or t.stored_shape.value != [96, 128, 128]
            ):
                raise ValueError(tid)
        tmp = ts[p + "cast_back.out"]
        if (
            tmp.storage_dtype.value != "BF16"
            or tmp.storage_id != tmp.id + ".storage"
            or aliases[tmp.storage_id] != {tmp.id, a + "output_gated.out", a + "flatten.out"}
            or stores[tmp.storage_id].capacity.status != "unknown"
        ):
            raise ValueError(tmp.id)

    for t, label in pending:
        reason = label + "归约结果未独立写出，片上用量与溢出未知。" + ACC
        note = evidence.model_copy(update={"explanation": reason})
        t.storage_dtype = KnownText(value=None, reason=reason)
        t.stored_shape = Shape(value=None, reason=reason)
        t.accumulation_dtype = KnownText(value=None, reason=ACC)
        t.evidence = [note, *t.evidence[1:]]
        cap = stores[t.storage_id].capacity
        cap.reason = reason
        cap.evidence = note
