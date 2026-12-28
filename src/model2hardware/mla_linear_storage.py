"""F09-H. Conditional split MLA outputs and their nested views."""

from collections import defaultdict
from pathlib import Path
from typing import Any

from model2hardware.attention_flow import plan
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
from model2hardware.runtime_profile import (
    MLA_LINEAR_SPEC,
    MLALinearProfile,
    load_runtime_baseline,
)
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

KIMI = "vllm/models/kimi_k3/nvidia/"
PROOFS = {
    KIMI + "mla.py": "19e9b73af1dc022dee7c888a8d13438fddcbc7f7343beadcf2eb70d507850eed",
    KIMI + "model.py": "80463c1ca0e306716e7d07f6dc6f1a906ea17ee86a2c213fa960d0773e191d72",
    KIMI
    + "low_latency_gemm.py": "78931fb34383537cc89bc6b91f772d1271a4ee3cd9169c18c5e544a00c98f041",
    "vllm/models/common/ops/fused_qk_rmsnorm.py": (
        "7506eec7bd133d93774ff3d8e49d106ffebf99d6e83fb113302f43874fe94e8c"
    ),
    "vllm/model_executor/kernels/linear/cute_dsl/skinny_gemm.py": (
        "f7056a5c64e669235dc025e438a4373f7eb0d259aaedc046f04efdedb98587a6"
    ),
    "vllm/model_executor/layers/linear.py": (
        "8d60067354890c880174f225d19f1b405bf86158587067f2fa86d8ee00cdd2f2"
    ),
}
LAYERS = (*range(3, 92, 4), 92)
# Input width, output width. Only Q and KV share an output row.
PROJECTIONS = {
    "q_a_proj": (7168, 1536),
    "kv_a_proj": (7168, 576),
    "g_proj": (7168, 12288),
    "q_b_proj": (1536, 18432),
    "o_proj": (12288, 7168),
}
# Parent, rows, BF16 elements per row, offset in bytes from allocation start.
SLICES = {
    "kv_latent": ("kv_a_proj", 1, 512, 3072),
    "kv_shared": ("kv_a_proj", 1, 64, 4096),
    "q_heads": ("q_b_proj", 96, 192, 0),
    "q_nope": ("q_heads", 96, 128, 0),
    "q_shared": ("q_heads", 96, 64, 256),
}
QKV = "fused_qkv_a_proj"
CAPACITY = {QKV: 4224, "g_proj": 24576, "q_b_proj": 36864, "o_proj": 14336}
USERS = {
    "q_a_proj": ["q_norm.square", "q_norm.normalize"],
    "kv_a_proj": ["kv_latent", "kv_shared"],
    "g_proj": ["output_sigmoid"],
    "q_b_proj": ["q_heads"],
    "kv_latent": ["kv_norm.square", "kv_norm.normalize"],
    "kv_shared": ["kv_concat"],
    "q_heads": ["q_nope", "q_shared"],
    "q_nope": ["q_absorb"],
    "q_shared": ["q_concat"],
}


def mla_linear_evidence(root: Path, profile: MLALinearProfile) -> Evidence:
    parent = load_runtime_baseline(
        Path(f"evals/m2/kimi3_runtime_expert_workspace_{profile.mode}.json")
    )
    for name, sha in PROOFS.items():
        _read_verified(root / "runtimes/vllm" / RUNTIME_COMMIT / name, sha, 1024**2)
    return Evidence(
        status="conditional",
        reference=MLA_LINEAR_SPEC,
        explanation="MLA 分开投影。Q 和 KV 共享一行，门独立输出，Q 扩展后按头切片。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            "F01 BF16 类型链，单行、未量化、辅助流事件已创建。门投影与 sigmoid 物化条件独立。",
            "Q/KV 的 CuTe、DSV3 或 F.linear 成功返回 BF16。归一化和门控保持 BF16。",
            "直接输出，无通信融合。未选择实际设备，内部计算与累加精度未知。",
            *(f"{name} SHA-256={sha}" for name, sha in PROOFS.items()),
        ],
    )


def verify_parameters(config: dict[str, Any], checkpoint: Checkpoint) -> None:
    if (
        config["linear_attn_config"]["full_attn_layers"] != [i + 1 for i in LAYERS]
        or config["mla_use_output_gate"] is not True
        or config["mla_use_nope"] is not True
        or [
            config[k]
            for k in (
                "hidden_size",
                "q_lora_rank",
                "kv_lora_rank",
                "qk_rope_head_dim",
                "qk_nope_head_dim",
                "num_attention_heads",
                "v_head_dim",
            )
        ]
        != [7168, 1536, 512, 64, 128, 96, 128]
    ):
        raise ValueError("unexpected MLA configuration")
    for i in LAYERS:
        for role, (k, n) in PROJECTIONS.items():
            ck = "kv_a_proj_with_mqa" if role == "kv_a_proj" else role
            base = f"language_model.model.layers.{i}.self_attn.{ck}"
            w = checkpoint.entries.get(base + ".weight")
            if (
                w is None
                or w.name != base + ".weight"
                or w.header not in checkpoint.files
                or w.dtype != "BF16"
                or w.shape != (n, k)
                or w.nbytes != 2 * n * k
                or any(
                    base + x in checkpoint.entries
                    for x in (".bias", ".weight_scale", ".weight_packed")
                )
            ):
                raise ValueError("unexpected MLA weight: " + base)


def layout(role: str) -> tuple[str, int, int, int, int]:
    if role in PROJECTIONS:
        rows, width, offset = 1, PROJECTIONS[role][1], 3072 if role == "kv_a_proj" else 0
        owner = QKV if role in ("q_a_proj", "kv_a_proj") else role
    else:
        _, rows, width, offset = SLICES[role]
        owner = QKV if role.startswith("kv_") else "q_b_proj"
    stride, remainder = divmod(CAPACITY[owner], rows)
    if remainder or offset < 0 or offset + 2 * width > stride:
        raise ValueError("MLA slice exceeds row")
    return owner, rows, width, offset, stride


def verify_partitions() -> None:
    # A parent and its slices are alternative descriptions of the same bytes.
    for group in (
        ("q_a_proj", "kv_a_proj"),
        ("q_a_proj", "kv_latent", "kv_shared"),
        ("q_heads",),
        ("q_nope", "q_shared"),
    ):
        cursor = 0
        owner, rows, _, _, stride = layout(group[0])
        for role in group:
            storage, count, width, start, step = layout(role)
            if (storage, count, start, step) != (owner, rows, cursor, stride):
                raise ValueError("invalid MLA slice order: " + role)
            cursor += 2 * width
        if cursor != stride:
            raise ValueError("incomplete MLA row: " + owner)


def note(text: str) -> Evidence:
    return Evidence(
        status="conditional",
        reference=MLA_LINEAR_SPEC,
        explanation=text,
        assumptions=["BF16 有效载荷，沿用既有写入归属。别名不另计，完整峰值未知。"],
    )


def apply_mla_linear(
    ir: WorkloadIR,
    analysis: AnalysisResult,
    phase: str,
    evidence: Evidence,
    config: dict[str, Any],
    checkpoint: Checkpoint,
    mode: str,
) -> None:
    if (
        evidence.reference != MLA_LINEAR_SPEC
        or evidence.status != "conditional"
        or mode not in ("fused", "materialized")
    ):
        raise ValueError("missing split MLA conditions")
    verify_parameters(config, checkpoint)
    verify_partitions()
    ops = {item["owner"]: item for item in plan(True, mode == "materialized")["operations"]}
    stores = {s.id: s for s in ir.storages}
    ts = {t.id: t for t in ir.tensors}
    nodes = {n.id: n.operator for n in ir.nodes}
    aliases: dict[str, set[str]] = defaultdict(set)
    inputs: dict[str, set[str]] = defaultdict(set)
    for item in ir.tensors:
        aliases[item.storage_id].add(item.id)
        for user in item.consumers:
            inputs[user].add(item.id)
    metrics: dict[tuple[str, str], Metric] = {
        (m.node_id, m.name): m.metric for m in analysis.metrics
    }

    def check(key: str, field: str, value: int | None) -> None:
        m = metrics.get((key, field))
        unit = {"macs": "MAC", "flops": "FLOPs"}.get(field, "B")
        status = "known" if unit != "B" else "unknown" if value is None else "incomplete"
        if (
            m is None
            or m.unit != unit
            or m.status != status
            or m.value != (value if unit != "B" else None)
            or m.known_subtotal != (value if unit == "B" else None)
        ):
            raise ValueError("unexpected MLA charge: " + key + " " + field)

    pending: list[tuple[Tensor, str, int, int, Evidence]] = []
    replacements: dict[str, Storage | None] = {}
    for i in LAYERS:
        layer = f"{phase}.layer.{i:03d}."
        p = layer + "attention."
        shared = p + QKV + ".out.storage"
        if shared in stores or shared in aliases:
            raise ValueError("MLA row collision: " + shared)
        for target, parents in {
            "gate_mul": ["flatten", "output_sigmoid"],
            "output_sigmoid": ["g_proj"],
            "kv_concat": ["kv_norm.affine", "kv_shared"],
        }.items():
            if inputs[p + target] != {p + x + ".out" for x in parents}:
                raise ValueError("unexpected MLA input: " + p + target)
        for name, extra in (
            ("q_norm.affine", 3072),
            ("kv_norm.affine", 1024),
            ("output_sigmoid", 0),
            ("gate_mul", 0),
        ):
            op = ops.get(name)
            check(p + name, "logical_read", op["read_bytes"] + extra if op else None)
            check(p + name, "logical_write", op["write_bytes"] if op else None)
        for role in (*PROJECTIONS, *SLICES):
            owner, rows, width, offset, stride = layout(role)
            key = p + role
            y = ts[key + ".out"]
            dest = p + owner + ".out.storage"
            sid = p + ("q_b_proj" if role == "q_heads" else role) + ".out.storage"
            peers = (
                {p + "q_heads.out", p + "q_b_proj.out"}
                if role in ("q_heads", "q_b_proj")
                else {y.id}
            )
            users = (
                [layer + "attention_prefix.add"]
                if role == "o_proj"
                else [p + u for u in USERS[role]]
            )
            if (
                y.producer != key
                or y.shape.value != [1, 1, *([rows] if rows > 1 else []), width]
                or y.consumers != users
                or y.storage_id != sid
                or aliases[sid] != peers
                or stores[sid].category != "activation"
                or stores[sid].capacity.status != "unknown"
                or y.stored_shape.value is not None
                or y.storage_dtype.value is not None
            ):
                raise ValueError("unexpected MLA output: " + key)
            if role in PROJECTIONS:
                k, n = PROJECTIONS[role]
                src = {"q_b_proj": p + "q_norm.affine", "o_proj": p + "gate_mul"}.get(
                    role, layer + "pre_attention.cast_back"
                )
                weight = ts[key + ".weight"]
                bank = role if role in ("q_b_proj", "o_proj") else "fused_qkv_a_g_proj"
                if (
                    nodes[key] != "matmul"
                    or inputs[key] != {src + ".out", weight.id}
                    or ts[src + ".out"].shape.value != [1, 1, k]
                    or y.compute_dtype.value is not None
                    or y.accumulation_dtype.value is not None
                    or weight.storage_id != p + bank + ".weight.storage"
                    or weight.shape.value != [k, n]
                    or weight.stored_shape.value != [n, k]
                    or weight.storage_dtype.value != "BF16"
                    or weight.role != "weight"
                ):
                    raise ValueError("unexpected MLA projection: " + key)
                check(key, "macs", k * n)
                check(key, "flops", 2 * k * n)
                check(key, "logical_read", 2 * k * n + (0 if role == "kv_a_proj" else 2 * k))
                check(key, "logical_write", None if role == "kv_a_proj" else CAPACITY[owner])
                if role != "kv_a_proj":
                    size = CAPACITY[owner]
                    replacements[sid] = Storage(
                        id=dest,
                        category="activation",
                        capacity=Metric(
                            status="known",
                            value=size,
                            unit="B",
                            reason=None,
                            known_subtotal=None,
                            formula_ref="F-C-MLA-LINEAR-1",
                            evidence=note(f"{owner} 有效容量 {size} B，写入归 {role}。"),
                        ),
                    )
            else:
                if nodes[key] != ("reshape" if role == "q_heads" else "slice") or inputs[key] != {
                    p + SLICES[role][0] + ".out"
                }:
                    raise ValueError("unexpected MLA slice: " + key)
                for field in ("logical_read", "logical_write"):
                    check(key, field, None)
            if role in ("kv_a_proj", "kv_latent", "kv_shared", "q_nope", "q_shared"):
                replacements[sid] = None
            last = offset + (rows - 1) * stride
            info = note(
                f"{role} 偏移 {offset} B，{rows} 行，行跨度 {stride} B，"
                f"有效 {rows * width * 2} B。首行 [{offset}, {offset + 2 * width}) B，"
                f"末行 [{last}, {last + 2 * width}) B。"
            )
            pending.append((y, dest, rows, width, info))
    for tensor, storage, count, columns, proof in pending:
        tensor.storage_id = storage
        tensor.stored_shape = Shape(value=[count, columns], reason=None)
        tensor.storage_dtype = KnownText(value="BF16", reason=None)
        tensor.evidence = [proof, *tensor.evidence[1:]]
    ir.storages = [v for s in ir.storages if (v := replacements.get(s.id, s)) is not None]
