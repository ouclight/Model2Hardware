"""F09-G. Bind GEMM1 views only during their live interval in Marlin workspace2."""

from collections import defaultdict
from pathlib import Path

from model2hardware.checkpoint import unique_json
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
from model2hardware.moe_activation import flow, workspace
from model2hardware.runtime_profile import (
    EXPERT_WORKSPACE_SPEC,
    ExpertWorkspaceProfile,
    load_runtime_baseline,
)
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

RECEIPTS = {
    "mla_memory_sources": "b3de16f5387d399a8c75c8d70bc39f6e6926152c5224a5ad0ea8273d7410b194",
    "marlin_native_sources": "4a9dd8e049daaf50b18be6df6ba391bce01488f26edc3d8ab7cfd6870321bb2f",
    "expert_compute_sources": "dc6d82d820d8e608024d1bb8bb867c3c2f44c188ca4b779b53f05bdced9918f4",
}


def expert_workspace_evidence(root: Path, profile: ExpertWorkspaceProfile) -> Evidence:
    parent = load_runtime_baseline(
        Path(f"evals/m2/kimi3_runtime_kda_projection_{profile.mode}.json")
    )
    for name, digest in RECEIPTS.items():
        receipt = unique_json(_read_verified(Path(f"evals/m2/{name}.json"), digest, 16384))
        if receipt["commit"] != RUNTIME_COMMIT:
            raise ValueError("wrong workspace revision")
        for item in receipt["files"]:
            path = root / "runtimes/vllm" / RUNTIME_COMMIT / item["path"]
            if len(_read_verified(path, item["sha256"], item["bytes"])) != item["bytes"]:
                raise ValueError("wrong workspace source size")
    return Evidence(
        status="conditional",
        reference=EXPERT_WORKSPACE_SPEC,
        explanation="选中专家 Gate/Up 按行交错，共享 GEMM1 的 BF16 输出。SiTU 读取后才复用。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            "F01 普通 eager、Marlin W4A16、NoDPEP Standard、单行单 chunk、"
            "16 个有效槽，直接归约至外部目标。",
            "无 LoRA、hook、输入路由加权、填充或额外转换。原生调用成功，非原子 FP32 归约。",
            *(f"evals/m2/{name}.json SHA-256={sha}" for name, sha in RECEIPTS.items()),
        ],
    )


def verify_workspace() -> None:
    sizes = workspace(1, 16, 3072, 3584)
    if (
        sizes["workspace13_bytes"] != 114688
        or sizes["workspace2_bytes"] != 196608
        or sizes["separate_output_bytes"] != 7168
        or sizes["workspace13_views"]["situ"] != 98304
        or sizes["workspace2_views"] != {"gate_up": 196608, "weighted_down": 114688}
        or flow(True)["workspace_uses"]
        != [
            ("gate_up", "workspace2", 0, 2),
            ("situ", "workspace13", 1, 3),
            ("weighted_down", "workspace2", 2, 4),
        ]
    ):
        raise ValueError("unexpected Marlin workspace reuse")


def note(text: str) -> Evidence:
    return Evidence(
        status="conditional",
        reference=EXPERT_WORKSPACE_SPEC,
        explanation=text,
        assumptions=[
            "workspace2 使用期 [0,2)。SiTU 消费后，带权 Down 在 [2,4) 复用前 114688 B。",
            "workspace13 另占 114688 B。单次 256 B 对齐请求共 311296 B。"
            "FP32 临时量和总峰值未知，不跨层求和。",
        ],
    )


def apply_expert_workspace(
    ir: WorkloadIR, analysis: AnalysisResult, phase: str, evidence: Evidence
) -> None:
    if evidence.reference != EXPERT_WORKSPACE_SPEC or evidence.status != "conditional":
        raise ValueError("missing expert workspace conditions")
    verify_workspace()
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

    def check(key: str, field: str, amount: int | None) -> None:
        m = metrics.get((key, field))
        mac = field == "macs"
        status = "known" if mac else "unknown" if amount is None else "incomplete"
        if (
            m is None
            or m.status != status
            or m.unit != ("MAC" if mac else "B")
            or m.value != (amount if mac else None)
            or m.known_subtotal != (None if mac else amount)
        ):
            raise ValueError("unexpected expert charge: " + key + " " + field)

    pending: list[tuple[Tensor, str, Evidence]] = []
    replace: dict[str, Storage | None] = {}
    # F05 and F08 have verified checkpoint banks, scales and the format boundary.
    for layer in range(1, 93):
        ffn = f"{phase}.layer.{layer:03d}.ffn."
        base = ffn + "selected_experts."
        shared = base + "gate_up_proj.out.storage"
        ids = ffn + "router.topk.out"
        if (
            shared in stores
            or shared in aliases
            or ts[ids].storage_dtype.value != "INT32"
            or ts[ids].shape.value != [1, 1, 16]
            or ts[ids].producer != ffn + "router.topk"
            or ts[base + "weight_view.out"].storage_dtype.value != "FP32"
            or inputs[base + "weighted"] != {base + "down_proj.out", base + "weight_view.out"}
            # top-k indices are a control dependency, not a second reduction operand.
            or inputs[base + "combine"] != {base + "weighted.out", ids}
        ):
            raise ValueError("unexpected route or workspace collision: " + base)
        for name, read, write in (
            ("gate_proj", 7168, 196608),
            ("up_proj", None, None),
            ("situ.cast_back", 196608, 98304),
            ("down_proj", 98304, 114688),
            ("weighted", None, None),
            ("combine", 114688, 7168),
        ):
            check(base + name, "logical_read", read)
            check(base + name, "logical_write", write)
            t = ts[base + name + ".out"]
            width = 3584 if name in ("weighted", "down_proj", "combine") else 3072
            shape = [1, 1, width] if name == "combine" else [1, 1, 16, width]
            if (
                t.shape.value != shape
                or t.producer != base + name
                or t.storage_dtype.value is not None
                or t.stored_shape.value is not None
                or t.storage_id != t.id + ".storage"
                or aliases[t.storage_id] != {t.id}
                or stores[t.storage_id].category != "activation"
                or stores[t.storage_id].capacity.status != "unknown"
            ):
                raise ValueError("unexpected workspace binding: " + t.id)
        for role in ("gate", "up", "down"):
            down = role == "down"
            key = base + role + "_proj"
            y = ts[key + ".out"]
            check(key, "macs", 16 * 3072 * 3584)
            gather = base + role + "_gather"
            check(gather, "logical_read", 16 * 3072 * 3584 * 17 // 32)
            bank = ts[base + role + "_bank"]
            if (
                nodes[key] != "expert_batched_matmul"
                or bank.storage_id != base + ("w2" if down else "w13") + "_weight.storage"
                or inputs[gather] != {ids, bank.id}
                or inputs[key]
                != {
                    base + role + "_format.out",
                    base + ("situ.cast_back.out" if down else "dispatch.out"),
                }
                or y.consumers != [base + ("weighted" if down else "situ." + role + "_float")]
                or y.role != "intermediate"
                or y.compute_dtype.value != "BF16"
                or y.accumulation_dtype.value != "FP32"
            ):
                raise ValueError("unexpected expert projection: " + key)
            if down:
                continue
            offset = 0 if role == "gate" else 6144
            info = note(
                f"{role} 非连续视图，相对 workspace2 偏移 {offset} B，16 行，"
                "行跨度 12288 B，每行 6144 B，有效 98304 B。"
                f"首行 [{offset}, {offset + 6144}) B，"
                f"末行 [{offset + 184320}, {offset + 190464}) B。"
            )
            pending.append((y, shared, info))
            replace[y.storage_id] = (
                None
                if offset
                else Storage(
                    id=shared,
                    category="activation",
                    capacity=Metric(
                        status="known",
                        value=196608,
                        unit="B",
                        reason=None,
                        known_subtotal=None,
                        formula_ref="F-C-EXPERT-PROJ-1",
                        evidence=note(
                            "Gate/Up 共享一份 [16,6144] BF16 激活，196608 B。合并写入归 gate_proj。"
                        ),
                    ),
                )
            )
    for tensor, dest, proof in pending:
        tensor.storage_id = dest
        tensor.storage_dtype = KnownText(value="BF16", reason=None)
        tensor.stored_shape = Shape(value=[16, 3072], reason=None)
        tensor.evidence = [proof, *tensor.evidence[1:]]
    ir.storages = [v for s in ir.storages if (v := replace.get(s.id, s)) is not None]
