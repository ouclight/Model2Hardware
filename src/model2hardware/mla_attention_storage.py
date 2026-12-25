"""F09-J: distinguish internal score tiles from the grouped MLA latent output."""

from collections import defaultdict
from pathlib import Path

from model2hardware.addressing_consumer import FORMULA as ADDRESS
from model2hardware.contracts import (
    AnalysisResult,
    Evidence,
    KnownText,
    Metric,
    Shape,
    Tensor,
    WorkloadIR,
)
from model2hardware.mla_cache import DECODE, FORMULA, _rules
from model2hardware.mla_linear_storage import LAYERS
from model2hardware.mla_projection import FORMULA as PROJECTION
from model2hardware.runtime_profile import (
    MLA_ATTENTION_SPEC,
    MLAAttentionProfile,
    load_runtime_baseline,
)
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

KERNEL_SHA = "c7915ed5afb74e3c56d877791a86850985149dddf37384da6146bfc4eb46f479"
QK_REASON = "QK 分块参与在线 Softmax，完整分数矩阵未独立写出。片上用量与溢出未知。"
PV_REASON = "PV 写入 BF16 latent O 98304 B。独立 LSE 192 B 已计入写入，V 扩展只读 O 和权重。"


def mla_attention_evidence(root: Path, profile: MLAAttentionProfile) -> Evidence:
    parent = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_bmm_{profile.mode}.json"))
    _read_verified(root / "runtimes/vllm" / RUNTIME_COMMIT / DECODE, KERNEL_SHA, 1024**2)
    return Evidence(
        status="conditional",
        reference=MLA_ATTENTION_SPEC,
        explanation="分组注意力内部计算 QK，第二阶段分别写出 latent O 和 LSE。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            "单行 CUDA eager grouped TRITON_MLA，TP=DCP=1，无滑窗，BF16 查询和缓存。",
            "96 个查询头共享一个 KV 头。分片数、工作区峰值和实际点积精度未知。",
            f"{DECODE} SHA-256={KERNEL_SHA}",
        ],
    )


def note(text: str) -> Evidence:
    return Evidence(
        status="conditional",
        reference=MLA_ATTENTION_SPEC,
        explanation=text,
        assumptions=["分片工作区单列。局部 FP32 累加缓冲不能证明全部点积精度。"],
    )


def apply_mla_attention(
    ir: WorkloadIR, analysis: AnalysisResult, phase: str, evidence: Evidence, history: int
) -> None:
    if (
        evidence.reference != MLA_ATTENTION_SPEC
        or evidence.status != "conditional"
        or type(history) is not int
        or history < 0
    ):
        raise ValueError("missing grouped MLA conditions")
    # The prior addressing pass promotes two original F03 placeholders.
    rules = _rules(history)
    operators = {"cache_read": "paged_kv_read", "query_format": "identity"}
    roles = (
        "q_concat",
        "query_format",
        "cache_read",
        "qk",
        "score_scale",
        "valid_positions",
        "softmax.max",
        "softmax.shift",
        "softmax.exp",
        "softmax.sum",
        "softmax.divide",
        "latent_values",
        "pv",
    )
    users: dict[str, set[str]] = defaultdict(set)
    for role in roles:
        for src in rules[role][1]:
            users[src].add(role)
    users["pv"].add("v_expand")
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

    def check(key: str, field: str, value: int, formula: str | None = None) -> None:
        m = metrics[key, field]
        unit = {"macs": "MAC", "flops": "FLOPs"}.get(field, "B")
        partial = formula == ADDRESS
        if (m.unit, m.status, m.value, m.known_subtotal) != (
            unit,
            "incomplete" if partial else "known",
            None if partial else value,
            value if partial else None,
        ) or (formula and m.formula_ref != formula):
            raise ValueError("unexpected MLA attention charge: " + key + " " + field)

    n = history + 1
    pending: list[tuple[Tensor, Tensor]] = []
    for i in LAYERS:
        p = f"{phase}.layer.{i:03d}.attention."
        for role in roles:
            key = p + role
            op, args, shape = rules[role]
            t = ts[key + ".out"]
            if (
                nodes[key] != operators.get(role, op)
                or t.producer != key
                or t.shape.value != shape
                or inputs[key] != {p + a + ".out" for a in args}
                or sorted(t.consumers) != sorted(p + c for c in users[role])
            ):
                raise ValueError("unexpected MLA attention edge: " + key)
            if role == "cache_read":
                check(key, "logical_read", 1152 * n + 4 * ((n + 5759) // 5760) + 4, ADDRESS)
            else:
                check(key, "logical_read", 110592 if role in ("q_concat", "qk") else 0, FORMULA)
            check(key, "logical_write", {"q_concat": 110592, "pv": 98496}.get(role, 0), FORMULA)
        for name, width in (("q_absorb", 512), ("q_shared", 64), ("v_expand", 128)):
            edge = ts[p + name + ".out"]
            if edge.storage_dtype.value != "BF16" or edge.stored_shape.value != [96, width]:
                raise ValueError("unexpected MLA attention format: " + name)
        if inputs[p + "v_expand"] != {p + "pv.out", p + "w_uv.out"}:
            raise ValueError("unexpected V expansion inputs")
        check(p + "v_expand", "logical_read", 12582912 + 98304, PROJECTION)
        check(p + "v_expand", "logical_write", 24576, PROJECTION)
        for role, width in (("qk", 576), ("pv", 512)):
            key = p + role
            out = ts[key + ".out"]
            sid = out.id + ".storage"
            if (
                out.storage_id != sid
                or aliases[sid] != {out.id}
                or stores[sid].category != "activation"
                or stores[sid].capacity.status != "unknown"
                or any(
                    x.value is not None
                    for x in (
                        out.storage_dtype,
                        out.stored_shape,
                        out.compute_dtype,
                        out.accumulation_dtype,
                    )
                )
            ):
                raise ValueError("unexpected MLA attention output: " + key)
            check(key, "macs", 96 * n * width)
            check(key, "flops", 2 * 96 * n * width)
        pending.append((ts[p + "qk.out"], ts[p + "pv.out"]))
    for qk, pv in pending:
        qk.storage_dtype = KnownText(value=None, reason=QK_REASON)
        qk.stored_shape = Shape(value=None, reason=QK_REASON)
        qk.evidence = [note(QK_REASON), *qk.evidence[1:]]
        cap = stores[qk.storage_id].capacity
        cap.reason = QK_REASON
        cap.evidence = note(QK_REASON)
        pv.storage_dtype = KnownText(value="BF16", reason=None)
        pv.stored_shape = Shape(value=[1, 96, 512], reason=None)
        pv.evidence = [note(PV_REASON), *pv.evidence[1:]]
        stores[pv.storage_id].capacity = Metric(
            status="known",
            value=98304,
            unit="B",
            reason=None,
            known_subtotal=None,
            formula_ref="F-C-MLA-ATTENTION-1",
            evidence=note(PV_REASON),
        )
