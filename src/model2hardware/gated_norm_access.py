"""F04-I02: one in-place FLA gated RMSNorm per ordinary KDA Decode layer."""

from collections import defaultdict
from dataclasses import dataclass
from math import prod
from pathlib import Path

from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import Evidence, KnownText, Metric, WorkloadIR
from model2hardware.gated_norm_conditions import (
    CHAIN,
    EPS,
    FULL,
    check_epsilon,
    check_graph,
    norm_weight,
)
from model2hardware.resource_rules import OperatorSpec
from model2hardware.runtime_profile import SEMANTICS_SPEC, RuntimeBaseline
from model2hardware.semantics_conditions import SEMANTICS_MANIFEST_SHA256
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

FORMULA_VERSION = "m2-resource-6-gated-norm"
FORMULA = SEMANTICS_SPEC + "#31-kda-门控-norm"
FLA = "vllm/third_party/flash_linear_attention/ops/kda.py"
FLA_SHA = "10ee5bc177770eeba34da96001957d07c8c23473ecad972e2a46bea57421a677"
SOURCE = f"https://raw.githubusercontent.com/vllm-project/vllm/{RUNTIME_COMMIT}/{FLA}"
UNKNOWN_WEIGHT = "128 个共享权重的运行时存储类型未知，不能按 checkpoint F32 计读。"
X = "recurrence.cast_back.out"
G = "g_proj.out"
Y = "output_gated.out"
W = "output_norm.weight"


@dataclass(frozen=True)
class GatedNormPlan:
    profile: RuntimeBaseline
    roots: tuple[str, ...]


def verify_gated_norm(
    root: Path, phase: str, indices: list[int], checkpoint: Checkpoint, profile: RuntimeBaseline
) -> GatedNormPlan:
    profile.validate()
    if not profile.is_semantics or len(set(indices)) != 69 or len(indices) != 69:
        raise ValueError("expected 69 F04 KDA layers")
    check_epsilon(_read_verified(root / "runtimes/vllm" / RUNTIME_COMMIT / FLA, FLA_SHA, 65536))
    for i in indices:
        norm_weight(checkpoint, i)
    return GatedNormPlan(profile, tuple(f"{phase}.layer.{i:03d}.attention" for i in indices))


def compile_gated_norm(
    ir: WorkloadIR, plan: GatedNormPlan, specs: dict[str, OperatorSpec], occupied: set[str]
) -> dict[str, tuple[Metric, Metric]]:
    """Validate all regions before annotating any tensor or assigning traffic."""
    plan.profile.validate()
    if not plan.profile.is_semantics or len(plan.roots) != 69 or len(set(plan.roots)) != 69:
        raise ValueError("invalid gated Norm plan")
    check_graph(ir, list(plan.roots), selected=True)
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    aliases: dict[str, set[str]] = defaultdict(set)
    operands: dict[str, set[str]] = defaultdict(set)
    for tensor in ir.tensors:
        aliases[tensor.storage_id].add(tensor.id)
        for user in tensor.consumers:
            operands[user].add(tensor.id)
    for root in plan.roots:
        prefix = root + "."
        for name in CHAIN:
            key = prefix + name
            spec = specs.get(key)
            if (
                key in occupied
                or spec is None
                or spec.output != key + ".out"
                or set(spec.inputs) != operands[key]
                or len(spec.inputs) != len(operands[key])
                or spec.integer
                or (
                    name != "output_gate_heads"
                    and tensors[spec.output].compute_dtype.value not in (None, "FP32")
                )
            ):
                raise ValueError("conflicting gated Norm access or operands: " + key)
        if nodes[prefix + "output_norm.epsilon"].label != f"归约值 + eps={EPS}" or specs[
            prefix + "output_norm.reduce"
        ].reduction_axes != (-1,):
            raise ValueError("unexpected gated Norm epsilon or axis")
        for base, views in ((X, (Y, "flatten.out")), (G, ("output_gate_heads.out",)), (W, ())):
            sid = prefix + base + ".storage"
            expected = {prefix + suffix for suffix in (base, *views)}
            weight = base == W
            if (
                aliases[sid] != expected
                or sid not in stores
                or stores[sid].category != ("weight" if weight else "activation")
                or any(
                    tensors[t].role != ("weight" if weight else "intermediate") for t in expected
                )
                or any(tensors[t].storage_dtype.value not in (None, "BF16") for t in expected)
            ):
                raise ValueError("unexpected gated Norm alias or dtype: " + sid)
        copy_id = prefix + "output_norm.runtime.decode_weight"
        copy = stores.get(copy_id)
        if (
            copy is None
            or copy.category != "weight"
            or copy.capacity.status != "known"
            or copy.capacity.value != 0
            or aliases[copy_id]
            or tensors[prefix + W].storage_dtype.value is not None
            or prefix + "flatten.out" not in tensors
            or tensors[prefix + "flatten.out"].producer != prefix + "flatten"
            or tensors[prefix + "flatten.out"].shape.value != [1, 1, prod(FULL)]
            or nodes[prefix + "flatten"].operator != "reshape"
        ):
            raise ValueError("unexpected gated Norm copy, weight or view")

    def proof(note: str) -> Evidence:
        return Evidence(
            status="conditional",
            reference=SOURCE,
            explanation=note,
            assumptions=[
                "FLA forward_cuda，连续 BF16 x，g 按有效行步长读取，sigmoid 门控；无残差或偏置。",
                f"profile SHA-256={plan.profile.sha256}",
                f"F04 条件 SHA-256={SEMANTICS_MANIFEST_SHA256}",
                f"FusedRMSNormGated SHA-256={FLA_SHA}",
            ],
        )

    def amount(value: int | None, note: str) -> Metric:
        return Metric(
            value=value,
            unit="B",
            status="known" if value is not None else "unknown",
            known_subtotal=None,
            reason=UNKNOWN_WEIGHT if value is None else None,
            formula_ref=FORMULA,
            evidence=proof(note),
        )

    width = prod(FULL) * 2
    rules: dict[str, tuple[int | None, int, str]] = {
        "output_gate_heads": (0, 0, "g_proj 的分头视图，无独立读写。"),
        "output_norm.square": (width, 0, "96×128 个 BF16 x 读一次，normalize 复用。"),
        "output_sigmoid": (width, 0, "96×128 个 BF16 g 读一次，FP32 sigmoid。"),
        "output_norm.epsilon": (0, 0, "FusedRMSNormGated 以 self.eps=1e-5 覆盖 helper 默认值。"),
        "output_norm.rsqrt": (0, FULL[-2] * 4, "每头写一个 FP32 rstd 辅助值，不另建逻辑张量。"),
        "output_norm.affine": (None, 0, UNKNOWN_WEIGHT),
        "output_gated": (0, width, "原位写回 96×128 个 BF16 结果；外层 copy_ 同址，无额外复制。"),
    }
    if plan.profile.is_weights:
        rules["output_norm.affine"] = (
            FULL[-1] * 2,
            0,
            "共享 BF16 权重只读一次，融合内部无独立写。",
        )
    metrics = {}
    for root in plan.roots:
        prefix = root + "."
        for name in CHAIN:
            key = prefix + name
            read, write, note = rules.get(name, (0, 0, "融合内部计算，无独立边界读写。"))
            metrics[key] = (amount(read, note), amount(write, note))
            evidence = proof(note)
            if evidence not in nodes[key].evidence:
                nodes[key].evidence.append(evidence)
            if name != "output_gate_heads":
                tensors[key + ".out"].compute_dtype = KnownText(value="FP32", reason=None)
        for suffix in (X, G, "output_gate_heads.out", Y, "flatten.out"):
            t = tensors[prefix + suffix]
            t.storage_dtype = KnownText(value="BF16", reason=None)
            evidence = proof("门控 Norm 调用边界 BF16。x 与结果同址，g 保留投影视图。")
            if evidence not in t.evidence:
                t.evidence.append(evidence)
    return metrics
