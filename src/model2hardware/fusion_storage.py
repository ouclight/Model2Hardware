"""F09-M: distinguish boundary payloads from internal AttnRes and SiTU values."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model2hardware.activation_boundaries import FORMULA, UNKNOWN_RULE
from model2hardware.attnres_access import evidence as attn_sources
from model2hardware.attnres_flow import VECTOR, trace
from model2hardware.contracts import AnalysisResult, Evidence, KnownText, Metric, Shape, WorkloadIR
from model2hardware.ffn_storage import SITU
from model2hardware.runtime_profile import FUSION_SPEC, FusionProfile, load_runtime_baseline
from model2hardware.weight_reads import FORMULA as WEIGHT_RULE


def fusion_evidence(root: Path, profile: FusionProfile) -> Evidence:
    parent = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_expert_down_{profile.mode}.json"))
    return Evidence(
        status="conditional",
        reference=FUSION_SPEC,
        explanation="AttnRes 与普通 CUDA SiTU 按融合边界记录输出，沿用已有读写归属。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            "单行 BF16，AttnRes 仅取 native 与 Triton 共同边界，未选择后端。"
            "内部重读、溢出及全局峰值未知。",
            f"evals/m2/ffn_situ_sources.json SHA-256={SITU}",
            *(f"{r['path']} SHA-256={r['sha256']}" for r in attn_sources(root)),
        ],
    )


@dataclass(frozen=True)
class Region:
    owner: str
    members: tuple[str, ...]
    weights: tuple[str, ...]
    special: dict[str, str]
    shape: tuple[int, int]
    read: int
    write: int
    text: str
    gate_storage: str | None = None


def attn_region(call: dict[str, Any]) -> Region:
    special = {}
    for field, label in (
        ("reset_alias", "前缀引用替换，改用 Attention 输出，无额外复制"),
        ("inplace_update", "前缀原位更新，写回已计入调用出口"),
        ("saved_block", "保存更新后的前缀到块槽，写入已计入调用出口"),
    ):
        if call[field]:
            special[call[field]] = label
    b = len(call["block_sources"])
    d = int(call["delta_source"] is not None)
    w = int(call["saved_block"] is not None)
    read = VECTOR * (1 + b + d)
    write = VECTOR * (1 + d + w)
    text = (
        f"AttnRes 输出 14336 B。读前缀、{b} 个历史块、{d} 个 delta，共 {read} B。"
        f"写输出、{d} 次原位更新、{w} 次槽写入，共 {write} B。"
    )
    if call["reset_alias"]:
        text += "前缀引用替换，无额外复制。"
    if not b:
        text += "首层 native 打分权重实际预加载未知。"
    return Region(
        call["activation_owner"],
        tuple(call["members"]),
        tuple(call["weight_owners"]),
        special,
        (1, 7168),
        read,
        write,
        text,
    )


SITU_INPUTS = {
    "gate_float": ("gate_proj",),
    "up_float": ("up_proj",),
    "gate_scale_in": ("gate_float",),
    "gate_tanh": ("gate_scale_in",),
    "gate_scale_out": ("gate_tanh",),
    "gate_sigmoid": ("gate_float",),
    "gate_mul": ("gate_scale_out", "gate_sigmoid"),
    "up_scale_in": ("up_float",),
    "up_tanh": ("up_scale_in",),
    "up_scale_out": ("up_tanh",),
    "multiply": ("gate_mul", "up_scale_out"),
    "cast_back": ("multiply",),
}


def situ_region(base: str, rows: int, width: int) -> Region:
    p = base + "situ."
    size = rows * width * 2
    text = f"SiTU 按行读取 Gate/Up 共 {2 * size} B，合并投影写入仅计一次。输出 {size} B。"
    if rows == 16:
        text += "复用 workspace13 前 98304 B，不另申请。"
    return Region(
        p + "cast_back",
        tuple(p + n for n in SITU_INPUTS),
        (),
        {},
        (rows, width),
        size * 2,
        size,
        text,
        base + "gate_up_proj.out.storage",
    )


def regions(ir: WorkloadIR, phase: str) -> list[Region]:
    result = [attn_region(c) for c in trace(ir, phase)]
    for i in range(93):
        base = f"{phase}.layer.{i:03d}.ffn."
        if not i:
            result.append(situ_region(base, 1, 33792))
        else:
            result.append(situ_region(base + "shared.", 1, 6144))
            result.append(situ_region(base + "selected_experts.", 16, 3072))
    if (len(result), sum(len(r.members) for r in result), sum(len(r.weights) for r in result)) != (
        372,
        7438,
        558,
    ):
        raise ValueError("incomplete fusion coverage")
    return result


def apply_fusion(ir: WorkloadIR, analysis: AnalysisResult, phase: str, evidence: Evidence) -> None:
    if evidence.status != "conditional" or evidence.reference != FUSION_SPEC:
        raise ValueError("missing fusion evidence")
    stores = {s.id: s for s in ir.storages}
    ts = {t.id: t for t in ir.tensors}
    aliases: dict[str, set[str]] = defaultdict(set)
    inputs: dict[str, set[str]] = defaultdict(set)
    for t in ir.tensors:
        aliases[t.storage_id].add(t.id)
        for user in t.consumers:
            inputs[user].add(t.id)
    metrics: dict[tuple[str, str], Metric] = {
        (m.node_id, m.name): m.metric for m in analysis.metrics
    }

    def check(key: str, field: str, amount: int | None, rule: str) -> None:
        m = metrics.get((key, field))
        if m is None or (m.status, m.unit, m.value, m.known_subtotal, m.formula_ref) != (
            "unknown" if amount is None else "incomplete",
            "B",
            None,
            amount,
            rule,
        ):
            raise ValueError(key + " " + field)

    pending: dict[str, tuple[Region, str]] = {}
    for r in regions(ir, phase):
        if r.gate_storage:
            base = r.owner.removesuffix("situ.cast_back")
            pair = {base + n + "_proj.out" for n in ("gate", "up")}
            if aliases[r.gate_storage] != pair or any(
                ts[k].stored_shape.value != list(r.shape) or ts[k].storage_dtype.value != "BF16"
                for k in pair
            ):
                raise ValueError("invalid Gate/Up views")
            check(base + "gate_proj", "logical_write", r.read, FORMULA)
            check(base + "up_proj", "logical_write", None, UNKNOWN_RULE)
            check(
                base + "down_proj",
                "logical_read",
                r.write + (0 if r.shape[0] == 16 else VECTOR * r.shape[1]),
                FORMULA,
            )
            for name, args in SITU_INPUTS.items():
                key = base + "situ." + name
                if inputs[key] != {
                    base + ("" if a.endswith("_proj") else "situ.") + a + ".out" for a in args
                }:
                    raise ValueError(key)
        for k in r.members:
            t = ts[k + ".out"]
            output = k == r.owner
            weight = k in r.weights
            sid = t.id + ".storage"
            expected = {t.id}
            if k.endswith((".weights_view", ".softmax.divide")):
                prefix = k.rsplit(".weights_view", 1)[0].rsplit(".softmax.divide", 1)[0]
                sid = prefix + ".softmax.divide.out.storage"
                expected = {prefix + ".softmax.divide.out", prefix + ".weights_view.out"}
            if (
                k in pending
                or t.producer != k
                or aliases[sid] != expected
                or stores[sid].capacity.status != "unknown"
                or t.storage_dtype.value
                != ("BF16" if k == phase + ".final_attnres.cast_back" else None)
                or t.stored_shape.value is not None
            ):
                raise ValueError(k)
            check(
                k,
                "logical_read",
                r.read if output else VECTOR if weight else None,
                FORMULA if output else WEIGHT_RULE if weight else UNKNOWN_RULE,
            )
            check(
                k, "logical_write", r.write if output else None, FORMULA if output else UNKNOWN_RULE
            )
            if output:
                logical = [1, 1, *r.shape] if r.shape[0] > 1 else [1, 1, r.shape[1]]
                if t.shape.value != logical:
                    raise ValueError(k)
                text = r.text
            else:
                label = r.special.get(k)
                if not label:
                    if not t.consumers or not all(u in r.members for u in t.consumers):
                        raise ValueError("escaping fusion result: " + k)
                    label = (
                        "融合内部视图"
                        if k.endswith((".weights_view", ".prefix_only"))
                        else "融合内部计算"
                    )
                    label += "，结果未独立写出"
                text = f"{label}。激活读写归 {r.owner}。"
                if weight:
                    text += "本节点保留权重读取 14336 B。"
            pending[k] = (r, text)
    # Mutation starts only after all regions and their previous charges have passed.
    for k, (r, text) in pending.items():
        t = ts[k + ".out"]
        note = Evidence(
            status="conditional",
            reference=FUSION_SPEC,
            explanation=text,
            assumptions=["仅计逻辑边界，物理流量未知。"],
        )
        t.evidence = [note, *t.evidence]
        s = stores[t.storage_id]
        if k == r.owner:
            t.storage_dtype = KnownText(value="BF16", reason=None)
            t.stored_shape = Shape(value=list(r.shape), reason=None)
            s.capacity = Metric(
                status="known",
                unit="B",
                value=2 * r.shape[0] * r.shape[1],
                reason=None,
                known_subtotal=None,
                formula_ref="F-C-SITU-1" if r.gate_storage else "F-C-ATTNRES-1",
                evidence=note,
            )
        else:
            t.storage_dtype = KnownText(value=None, reason=text)
            t.stored_shape = Shape(value=None, reason=text)
            if not k.endswith(".weights_view"):
                s.capacity.reason = text
                s.capacity.evidence = note
