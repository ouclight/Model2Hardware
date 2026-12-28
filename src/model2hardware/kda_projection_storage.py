"""F09-F conditional KDA projection rows after F01 producer and F07 access checks."""

from collections import defaultdict
from pathlib import Path
from typing import Any

from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import (
    AnalysisResult,
    Evidence,
    KnownText,
    Metric,
    Shape,
    Storage,
    Tensor,
    WorkloadIR,
)
from model2hardware.kda_activation import split_layout
from model2hardware.runtime_profile import (
    KDA_PROJECTION_SPEC,
    KDAProjectionProfile,
    load_runtime_baseline,
)

PACKED = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj")
VIEWS = {"g_proj": "output_gate_heads", "f_b_proj": "gate_heads"}
ROW = 98752


def kda_projection_evidence(profile: KDAProjectionProfile) -> Evidence:
    parent = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_ffn_{profile.mode}.json"))
    return Evidence(
        status="conditional",
        reference=KDA_PROJECTION_SPEC,
        explanation="KDA 普通合并投影无填充，六个切片共享一行。f_b 和 o 分别输出独立行。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            "沿用 F01 类型链和普通 CUDA eager BF16 二维 F.linear，排除低延迟替换与输出通信融合。",
            "仅记录有效载荷。保持访问归属、计算与累加精度及峰值未知状态。",
        ],
    )


def projection_layout(config: dict[str, Any]) -> dict[str, tuple[int, int, int]]:
    """Return input width, output width and byte offset for each logical projection."""
    linear = config["linear_attn_config"]
    h, d = linear["num_heads"], linear["head_dim"]
    row = split_layout(h, d)
    if (
        (config["hidden_size"], h, d) != (7168, 96, 128)
        or row["padding_bytes"] != 0
        or row["row_bytes"] != ROW
        or tuple(row["slices"]) != PACKED
    ):
        raise ValueError("unexpected KDA projection layout")
    cursor = 0
    layout = {}
    for name, n in zip(PACKED, (h * d,) * 4 + (d, h), strict=True):
        if row["slices"][name] != {"offset_bytes": cursor, "size_bytes": 2 * n}:
            raise ValueError("unexpected KDA slice: " + name)
        layout[name] = (7168, n, cursor)
        cursor += 2 * n
    if cursor != ROW:
        raise ValueError("incomplete KDA row")
    layout["f_b_proj"] = (d, h * d, 0)
    layout["o_proj"] = (h * d, 7168, 0)
    return layout


def check_charge(
    metrics: dict[tuple[str, str], Metric], key: str, k: int, n: int, role: str
) -> None:
    read = 2 * k * n + (2 * k if role not in PACKED or role == "q_proj" else 0)
    write = ROW if role == "q_proj" else None if role in PACKED else 2 * n
    for field, unit, amount in (
        ("macs", "MAC", k * n),
        ("flops", "FLOPs", 2 * k * n),
        ("logical_read", "B", read),
        ("logical_write", "B", write),
    ):
        m = metrics.get((key, field))
        status = "known" if unit != "B" else "unknown" if amount is None else "incomplete"
        if (
            m is None
            or m.status != status
            or m.unit != unit
            or m.value != (amount if unit != "B" else None)
            or m.known_subtotal != (amount if unit == "B" else None)
        ):
            raise ValueError("unexpected KDA charge: " + key + " " + field)


def note(text: str) -> Evidence:
    return Evidence(
        status="conditional",
        reference=KDA_PROJECTION_SPEC,
        explanation=text,
        assumptions=["BF16 有效载荷，沿用原访问计划，不增加常驻或推算峰值。"],
    )


def apply_kda_projections(
    ir: WorkloadIR,
    analysis: AnalysisResult,
    phase: str,
    evidence: Evidence,
    config: dict[str, Any],
    checkpoint: Checkpoint,
) -> None:
    if evidence.reference != KDA_PROJECTION_SPEC or evidence.status != "conditional":
        raise ValueError("missing KDA projection conditions")
    layout = projection_layout(config)
    layers = config["linear_attn_config"]["kda_layers"]
    if layers != [i + 1 for i in range(92) if i % 4 != 3]:
        raise ValueError("unexpected KDA layer schedule")
    stores = {s.id: s for s in ir.storages}
    tensors = {t.id: t for t in ir.tensors}
    nodes = {n.id: n for n in ir.nodes}
    aliases: dict[str, set[str]] = defaultdict(set)
    inputs: dict[str, set[str]] = defaultdict(set)
    for item in ir.tensors:
        aliases[item.storage_id].add(item.id)
        for user in item.consumers:
            inputs[user].add(item.id)
    metrics: dict[tuple[str, str], Metric] = {
        (m.node_id, m.name): m.metric for m in analysis.metrics
    }
    pending: list[tuple[Tensor, str, int, Evidence]] = []
    redirects: list[tuple[Tensor, str]] = []
    replacements: dict[str, Storage | None] = {}
    for index in layers:
        layer = f"{phase}.layer.{index - 1:03d}."
        base = layer + "attention."
        shared = base + "in_proj_qkvgfab.out.storage"
        if shared in stores or shared in aliases:
            raise ValueError("KDA row collision: " + shared)
        for role, (k, n, start) in layout.items():
            key = base + role
            param = f"language_model.model.layers.{index - 1}.self_attn.{role}"
            w = checkpoint.entries.get(param + ".weight")
            if (
                w is None
                or w.name != param + ".weight"
                or w.header not in checkpoint.files
                or w.dtype != "BF16"
                or w.shape != (n, k)
                or w.nbytes != 2 * k * n
                or any(
                    param + s in checkpoint.entries
                    for s in (".bias", ".weight_packed", ".weight_scale")
                )
            ):
                raise ValueError("unexpected KDA parameter: " + param)
            src = (
                layer + "pre_attention.cast_back"
                if role in PACKED
                else base + ("f_a_proj" if role == "f_b_proj" else "flatten")
            )
            x = tensors.get(src + ".out")
            weight = tensors.get(key + ".weight")
            t = tensors.get(key + ".out")
            sid = key + ".out.storage"
            packed = role in PACKED
            dest = shared if packed else sid
            peers = {key + ".out"}
            if role in VIEWS:
                view = tensors.get(base + VIEWS[role] + ".out")
                if (
                    view is None
                    or view.shape.value != [1, 1, 96, 128]
                    or view.storage_id != sid
                    or view.producer != base + VIEWS[role]
                    or inputs[view.producer] != {key + ".out"}
                ):
                    raise ValueError("unexpected KDA view: " + key)
                peers.add(view.id)
                if packed:
                    redirects.append((view, dest))
            if (
                key not in nodes
                or nodes[key].operator != "matmul"
                or nodes[key].support != "represented"
                or x is None
                or x.producer != src
                or x.shape.value != [1, 1, k]
                or weight is None
                or weight.role != "weight"
                or weight.shape.value != [k, n]
                or weight.stored_shape.value != [n, k]
                or weight.storage_dtype.value != "BF16"
                or inputs[key] != {x.id, weight.id}
                or t is None
                or t.producer != key
                or t.shape.value != [1, 1, n]
                or t.role != "intermediate"
                or t.storage_dtype.value != ("BF16" if role in PACKED[:4] else None)
                or any(
                    f.value is not None
                    for f in (t.compute_dtype, t.accumulation_dtype, t.stored_shape)
                )
                or t.storage_id != sid
                or aliases[sid] != peers
                or sid not in stores
                or stores[sid].category != "activation"
                or stores[sid].capacity.status != "unknown"
            ):
                raise ValueError("unexpected KDA binding: " + key)
            check_charge(metrics, key, k, n, role)
            size = ROW if packed else 2 * n
            desc = "合并行，整行写归 q_proj" if packed else "独立输出行"
            info = note(f"{role} [{start}, {start + 2 * n}) B，整行 {size} B。{desc}。")
            pending.append((t, dest, n, info))
            # Replace the q placeholder in place. Its five siblings no longer own rows.
            replacements[sid] = (
                None
                if start
                else Storage(
                    id=dest,
                    category="activation",
                    capacity=Metric(
                        status="known",
                        value=size,
                        unit="B",
                        reason=None,
                        known_subtotal=None,
                        formula_ref="F-C-KDA-PROJ-1",
                        evidence=note(f"{desc}，整行 {size} B。"),
                    ),
                )
            )
    for tensor, dest, width, info in pending:
        tensor.storage_id = dest
        tensor.stored_shape = Shape(value=[1, width], reason=None)
        tensor.storage_dtype = KnownText(value="BF16", reason=None)
        tensor.evidence = [info, *tensor.evidence[1:]]
    for tensor, dest in redirects:
        tensor.storage_id = dest
    ir.storages = [v for s in ir.storages if (v := replacements.get(s.id, s)) is not None]
