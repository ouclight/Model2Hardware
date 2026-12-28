"""F09-D: verified two-dimensional eager MoE projections before the shared sum."""

from pathlib import Path
from typing import Any

from model2hardware.checkpoint import Checkpoint, unique_json
from model2hardware.contracts import Evidence, KnownText, Metric, Shape, Storage, Tensor
from model2hardware.merge_storage import ROW, WIDTH
from model2hardware.runtime_profile import (
    PROJECTION_SPEC,
    FFNProfile,
    KDAProjectionProfile,
    MLALinearProfile,
    ProjectionProfile,
    load_runtime_baseline,
)
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

RECEIPTS = {
    "linear_path_sources": "84ab3de298c043515061a301c059fa1d9deaf6d885386ea773b9844d91254198",
    "torch_linear_sources": "b1a217fb7905eb7f0764d77b167b1a59ccf5205796f13701138447140601d79e",
    "torch_cuda_mm_sources": "cff325a8dddc4afe8ee60a2a224e183fe2ad6007e34de4a4bdc9cee70f54fdfb",
}
# Logical projection, incoming activation, checkpoint suffix, input width.
BRANCHES = (
    ("routed_up_proj", "routed_norm.affine", "routed_expert_up_proj", 3584),
    ("shared.down_proj", "shared.situ.cast_back", "shared_experts.down_proj", 6144),
)


def projection_evidence(root: Path, profile: ProjectionProfile) -> Evidence:
    from model2hardware.linear_path_analysis import plan_shapes
    from model2hardware.torch_linear_sources import COMMIT

    parent = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_merge_{profile.mode}.json"))
    plans = None
    for name, sha in RECEIPTS.items():
        receipt = unique_json(_read_verified(Path(f"evals/m2/{name}.json"), sha, 16384))
        runtime, commit = (
            ("pytorch", COMMIT) if name.startswith("torch_") else ("vllm", RUNTIME_COMMIT)
        )
        if receipt["commit"] != commit:
            raise ValueError("wrong projection source revision")
        for item in receipt["files"]:
            path = root / "runtimes" / runtime / commit / item["path"]
            data = _read_verified(path, item["sha256"], item["bytes"])
            if len(data) != item["bytes"]:
                raise ValueError("wrong projection source size")
            if path.name == "skinny_gemm_plans.py":
                plans = plan_shapes(data.decode())
            if (
                item["path"] == "requirements/cuda.txt"
                and b"torch==2.14.0" not in data.splitlines()
            ):
                raise ValueError("unexpected CUDA dependency")
    shapes = {(WIDTH, k) for *_, k in BRANCHES}
    if isinstance(profile, FFNProfile):
        shapes.update({(67584, WIDTH), (12288, WIDTH), (WIDTH, 33792), (3584, WIDTH)})
    if isinstance(profile, KDAProjectionProfile):
        shapes.update({(49376, WIDTH), (12288, 128), (WIDTH, 12288)})
    if isinstance(profile, MLALinearProfile):
        shapes.update({(2112, WIDTH), (12288, WIDTH), (18432, 1536), (WIDTH, 12288)})
    if not plans or not shapes.isdisjoint(plans):
        raise ValueError("unverified linear dispatch")
    return Evidence(
        status="conditional",
        reference=PROJECTION_SPEC,
        explanation="共享下投影与路由升维分别写入独立 BF16 结果。计算和累加精度未知。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            f"PyTorch 2.14.0 {COMMIT}",
            *(f"evals/m2/{name}.json SHA-256={sha}" for name, sha in RECEIPTS.items()),
            "普通 CUDA auto、eager BF16 二维无偏置 F.linear，原生 mm 成功，无编译或自定义覆盖。",
            "未启用 TunableOp 时，cuBLAS 或 cuBLASLt 请求 FP32，实际算法和归约策略未知。",
        ],
    )


def verify_parameters(config: dict[str, Any], checkpoint: Checkpoint) -> None:
    from model2hardware.loading_analysis import normalize_case
    from model2hardware.mlp_analysis import ignored

    q = config["quantization_config"]
    case = normalize_case(q, "KimiK3ForConditionalGeneration")
    if (
        config["hidden_size"] != WIDTH
        or config["routed_expert_hidden_size"] != 3584
        or config["num_shared_experts"] != 2
        or config["moe_intermediate_size"] != 3072
        or config["routed_scaling_factor"] != 1
        or not case["hook_applies"]
        or case["linear_method_under_conditions"] != "UnquantizedLinearMethod"
    ):
        raise ValueError("unexpected MoE projection conditions")
    for i in range(1, 93):
        for branch, _, suffix, k in BRANCHES:
            prefix = f"language_model.model.layers.{i}.block_sparse_moe." + suffix
            w = checkpoint.entries.get(prefix + ".weight")
            if (
                w is None
                or w.name != prefix + ".weight"
                or w.header not in checkpoint.files
                or w.shape != (WIDTH, k)
                or w.dtype != "BF16"
                or w.nbytes != ROW * k
                or any(
                    prefix + s in checkpoint.entries
                    for s in (".bias", ".weight_packed", ".weight_scale")
                )
                or (branch == "shared.down_proj" and not ignored(prefix, q["ignore"]))
            ):
                raise ValueError("unexpected projection parameter: " + prefix)


def apply_projection_storage(
    phase: str,
    evidence: Evidence,
    tensors: dict[str, Tensor],
    stores: dict[str, Storage],
    inputs: dict[str, set[str]],
    metrics: dict[tuple[str, str], Metric],
) -> None:
    """Called after F09-C verifies all consumers, aliases and F07 write/read credits."""
    if evidence.reference != PROJECTION_SPEC or evidence.status != "conditional":
        raise ValueError("missing projection conditions")
    pending = []
    for i in range(1, 93):
        scope = f"{phase}.layer.{i:03d}.ffn."
        for branch, source, _, k in BRANCHES:
            key = scope + branch
            x = tensors.get(scope + source + ".out")
            w = tensors.get(key + ".weight")
            result = tensors[key + ".out"]
            if (
                x is None
                or x.producer != scope + source
                or x.shape.value != [1, 1, k]
                or w is None
                or w.role != "weight"
                or w.shape.value != [k, WIDTH]
                or w.stored_shape.value != [WIDTH, k]
                or w.storage_dtype.value != "BF16"
                or inputs[key] != {x.id, w.id}
                or result.compute_dtype.value is not None
                or result.accumulation_dtype.value is not None
            ):
                raise ValueError("unverified projection input or precision: " + key)
            for field, unit, value in (
                ("macs", "MAC", WIDTH * k),
                ("flops", "FLOPs", 2 * WIDTH * k),
                ("resident_capacity", "B", ROW * k),
                ("logical_read", "B", ROW * k + 2 * k),
            ):
                m = metrics.get((key, field))
                if (
                    m is None
                    or m.unit != unit
                    or (
                        (m.status, m.known_subtotal) != ("incomplete", value)
                        if unit == "B"
                        else (m.status, m.value) != ("known", value)
                    )
                ):
                    raise ValueError("unexpected projection charge: " + key + " " + field)
            pending.append(result)
    for result in pending:
        note = Evidence(
            status="conditional",
            reference=PROJECTION_SPEC,
            explanation="BF16 操作数，二维无偏置投影的独立有效载荷 1 × 7168 × 2 B。"
            "写入与合并读取已计入，不增加常驻或全图峰值估计。",
            assumptions=[
                "F09-D 普通 CUDA mm，未启用 TunableOp 时库请求 FP32。实际乘法和内部归约精度未知。"
            ],
        )
        result.storage_dtype = KnownText(value="BF16", reason=None)
        result.stored_shape = Shape(value=[1, WIDTH], reason=None)
        result.evidence = [note]
        stores[result.storage_id].capacity = Metric(
            value=ROW,
            status="known",
            unit="B",
            reason=None,
            known_subtotal=None,
            formula_ref="F-C-MOE-PROJ-1",
            evidence=note,
        )
