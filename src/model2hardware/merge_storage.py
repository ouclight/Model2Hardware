"""F09-C: the eager MoE sum owns one activation. Existing F07 events pay for it."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from model2hardware.checkpoint import unique_json
from model2hardware.contracts import AnalysisResult, Evidence, KnownText, Metric, Shape, WorkloadIR
from model2hardware.runtime_profile import MERGE_SPEC, MergeProfile, load_runtime_baseline
from model2hardware.snapshots import DEFAULT_MANIFEST, _manifest_records, _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

TORCH_RECEIPT = "af8b8a2854e23a8236b5481597a466a5b1c489af59cdac5fba5819ff45a8de8b"
WIDTH = 7168
ROW = WIDTH * 2


def merge_evidence(root: Path, profile: MergeProfile) -> Evidence:
    parent = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_address_{profile.mode}.json"))
    manifest = unique_json(
        _read_verified(Path("evals/m2/torch_merge_sources.json"), TORCH_RECEIPT, 8192)
    )
    commit = manifest["commit"]
    for item in manifest["files"]:
        path = root / "runtimes/pytorch" / commit / item["path"]
        if len(_read_verified(path, item["sha256"], item["bytes"])) != item["bytes"]:
            raise ValueError("merge source size mismatch")
    path_name = "vllm/models/kimi_k3/nvidia/latent_moe_runner.py"
    _, records = _manifest_records(DEFAULT_MANIFEST)
    source = records["runtime/" + path_name]
    _read_verified(
        root / "runtimes/vllm" / RUNTIME_COMMIT / path_name, source["sha256"], source["bytes"]
    )
    return Evidence(
        status="conditional",
        reference=MERGE_SPEC,
        explanation="普通 eager 单分片 MoE 合并，独立 BF16 输出，切片与 view 共用存储。"
        "计算精度和全图峰值未知。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            f"PyTorch 2.14.0 {commit}，evals/m2/torch_merge_sources.json SHA-256={TORCH_RECEIPT}",
            f"{path_name} SHA-256={source['sha256']}",
            "F01 的 Marlin Standard 条件成立，非 MegaMoE，无 autocast、延迟 finalize 或编译融合。",
        ],
    )


def verify_stages(stages: list[dict[str, Any]]) -> None:
    order = (
        "pre_ffn",
        "latent_down",
        "prepare",
        "expert_gemm1_destination",
        "situ_destination",
        "expert_gemm2_destination",
        "moe_sum",
        "finalize",
        "latent_norm",
        "latent_up",
        "shared",
        "shared_routed_merge",
        "attnres_delta",
    )
    if tuple(s["stage"] for s in stages) != order or any(
        s["storage_dtype"] != "BF16" for s in stages
    ):
        raise ValueError("unverified F01 merge producers")


def apply_merge_storage(
    ir: WorkloadIR,
    analysis: AnalysisResult,
    phase: str,
    evidence: Evidence,
    *,
    projection: Evidence | None = None,
) -> None:
    """Check all owners before changing any field. Never schedule an extra access."""
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    aliases = Counter(t.storage_id for t in ir.tensors)
    inputs: dict[str, set[str]] = defaultdict(set)
    for tensor in ir.tensors:
        for user in tensor.consumers:
            inputs[user].add(tensor.id)
    metrics: dict[tuple[str, str], Metric] = {
        (m.node_id, m.name): m.metric for m in analysis.metrics
    }

    def credit(key: str, kind: str, amount: int | None) -> None:
        m = metrics.get((key, kind))
        status = "unknown" if amount is None else "incomplete"
        if m is None or m.status != status or m.unit != "B" or m.known_subtotal != amount:
            raise ValueError(f"unexpected F07 charge: {key} {kind}")

    targets = []
    keys = [f"{phase}.layer.{i:03d}.ffn.merge" for i in range(1, 93)]
    if (
        evidence.reference != MERGE_SPEC
        or evidence.status != "conditional"
        or set(keys) != {k for k in nodes if k.endswith(".ffn.merge")}
    ):
        raise ValueError("incomplete MoE merge coverage")
    for i, key in enumerate(keys, 1):
        base = key.removesuffix("ffn.merge")
        update = base + "residual.add"
        prefix = base + "attention_prefix." + ("reset.out" if i % 12 == 0 else "add.out")
        next_module = phase + (f".layer.{i + 1:03d}.pre_attention" if i < 92 else ".final_attnres")
        projections = [base + "ffn." + name for name in ("routed_up_proj", "shared.down_proj")]
        if (
            nodes[key].operator != "add"
            or any(p not in nodes or nodes[p].operator != "matmul" for p in projections)
            or inputs[key] != {p + ".out" for p in projections}
            or update not in nodes
            or nodes[update].operator != "elementwise_add"
            or inputs[update] != {prefix, key + ".out"}
            or update + ".out" not in inputs[next_module + ".sources"]
        ):
            raise ValueError("unexpected MoE merge path: " + key)
        for producer, consumer in [(p, key) for p in projections] + [(key, update)]:
            tid = producer + ".out"
            t = tensors.get(tid)
            sid = tid + ".storage"
            if (
                t is None
                or t.producer != producer
                or t.consumers != [consumer]
                or t.role != "intermediate"
                or t.shape.value != [1, 1, WIDTH]
                or t.storage_id != sid
                or aliases[sid] != 1
                or sid not in stores
                or stores[sid].category != "activation"
                or stores[sid].capacity.status != "unknown"
                or t.storage_dtype.value is not None
                or t.stored_shape.value is not None
            ):
                raise ValueError("unexpected merge storage: " + tid)
            credit(producer, "logical_write", ROW)
        result = tensors[key + ".out"]
        if result.compute_dtype.value is not None or result.accumulation_dtype.value is not None:
            raise ValueError("unexpected merge arithmetic type")
        credit(key, "logical_read", 2 * ROW)
        credit(update, "logical_read", None)
        credit(update, "logical_write", None)
        owner = next_module + ".cast_back"
        # The next AttnRes consumes prefix, delta and existing blocks, saving every 12th block.
        credit(owner, "logical_read", (i // 12 + 3) * ROW)
        credit(owner, "logical_write", (2 + int(i < 92 and (i + 1) % 12 == 0)) * ROW)
        targets.append(result)

    if projection is not None:
        from model2hardware.projection_storage import apply_projection_storage

        apply_projection_storage(phase, projection, tensors, stores, inputs, metrics)

    for result in targets:
        result.storage_dtype = KnownText(value="BF16", reason=None)
        result.stored_shape = Shape(value=[1, WIDTH], reason=None)
        item = Evidence(
            status="conditional",
            reference=MERGE_SPEC,
            explanation="共享与路由输出相加，单份有效载荷 1 × 7168 × 2 B。"
            "切片和 view 复用，非驻留或分配器容量。",
            assumptions=["沿用场景的 F09-C 条件，读写已由合并节点及后继 AttnRes 计入。"],
        )
        result.evidence = [item]
        stores[result.storage_id].capacity = Metric(
            value=ROW,
            unit="B",
            status="known",
            reason=None,
            known_subtotal=None,
            formula_ref="F-C-MERGE-1",
            evidence=item,
        )
