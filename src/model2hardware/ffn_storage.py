"""F09-E: conditional FFN payloads. Preserve all F07 access owners."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from model2hardware.checkpoint import Checkpoint, unique_json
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
from model2hardware.runtime_profile import FFN_SPEC, FFNProfile, load_runtime_baseline
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import RUNTIME_COMMIT

SITU = "b1ab213741c35ad1b2a320c1aa7a3fece70d470427511b215773ce9c7d5cddbd"


def ffn_evidence(root: Path, profile: FFNProfile) -> Evidence:
    parent = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_projection_{profile.mode}.json"))
    receipt = unique_json(_read_verified(Path("evals/m2/ffn_situ_sources.json"), SITU, 4096))
    if receipt["commit"] != RUNTIME_COMMIT:
        raise ValueError("wrong SiTU revision")
    for item in receipt["files"]:
        path = root / "runtimes/vllm" / RUNTIME_COMMIT / item["path"]
        if len(_read_verified(path, item["sha256"], item["bytes"])) != item["bytes"]:
            raise ValueError("wrong SiTU source size")
    return Evidence(
        status="conditional",
        reference=FFN_SPEC,
        explanation="普通 SiTU 按 Gate、Up 顺序读取同一行的两个连续半区。独立下投影不共用该行。",
        assumptions=[
            f"{parent.profile_id} SHA-256={parent.sha256}",
            f"evals/m2/ffn_situ_sources.json SHA-256={SITU}",
            "继承 F01 类型链和普通 CUDA eager 二维 BF16 F.linear，无偏置或覆盖。"
            "计算与累加精度未知。",
        ],
    )


def verify_ffn_parameters(config: dict[str, Any], checkpoint: Checkpoint) -> None:
    # F01 producer chain and v11 normalization/linear dispatch are checked upstream.
    from model2hardware.mlp_analysis import ignored

    if any(
        config.get(k) != v
        for k, v in dict(
            hidden_size=7168,
            intermediate_size=33792,
            moe_intermediate_size=3072,
            num_shared_experts=2,
            routed_expert_hidden_size=3584,
            hidden_act="situ",
            activation_situ_beta=4,
            activation_situ_linear_beta=25,
            first_k_dense_replace=1,
        ).items()
    ):
        raise ValueError("unexpected FFN configuration")
    for i in range(93):
        d = 6144 if i else 33792
        base = f"language_model.model.layers.{i}." + ("block_sparse_moe." if i else "mlp.")
        pair = base + ("shared_experts." if i else "")
        down = (
            (base + "routed_expert_down_proj", 3584, 7168) if i else (base + "down_proj", 7168, d)
        )
        for prefix, n, k in ((pair + "gate_proj", d, 7168), (pair + "up_proj", d, 7168), down):
            name = prefix + ".weight"
            w = checkpoint.entries.get(name)
            if (
                w is None
                or w.name != name
                or w.header not in checkpoint.files
                or w.shape != (n, k)
                or w.dtype != "BF16"
                or w.nbytes != 2 * n * k
                or any(
                    prefix + s in checkpoint.entries
                    for s in (".bias", ".weight_scale", ".weight_packed")
                )
                or (
                    not prefix.endswith("routed_expert_down_proj")
                    and not ignored(prefix, config["quantization_config"]["ignore"])
                )
            ):
                raise ValueError("unexpected FFN parameter: " + name)


def note(text: str) -> Evidence:
    return Evidence(
        status="conditional",
        reference=FFN_SPEC,
        explanation=text,
        assumptions=["BF16 有效载荷，计算与累加精度未知。沿用既有访问，不推算峰值。"],
    )


def apply_ffn_storage(
    ir: WorkloadIR, analysis: AnalysisResult, phase: str, evidence: Evidence
) -> None:
    if evidence.reference != FFN_SPEC or evidence.status != "conditional":
        raise ValueError("missing FFN conditions")
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    stores = {s.id: s for s in ir.storages}
    aliases = Counter(t.storage_id for t in ir.tensors)
    inputs: dict[str, set[str]] = defaultdict(set)
    for t in ir.tensors:
        for user in t.consumers:
            inputs[user].add(t.id)
    metrics: dict[tuple[str, str], Metric] = {
        (m.node_id, m.name): m.metric for m in analysis.metrics
    }

    def charge(key: str, field: str, amount: int | None) -> None:
        m = metrics.get((key, field))
        unit = {"macs": "MAC", "flops": "FLOPs"}.get(field, "B")
        state = "unknown" if amount is None else ("incomplete" if unit == "B" else "known")
        if (
            m is None
            or m.unit != unit
            or m.status != state
            or m.known_subtotal != (amount if unit == "B" else None)
            or m.value != (None if unit == "B" else amount)
        ):
            raise ValueError("unexpected FFN charge: " + key + " " + field)

    def check(
        key: str, src: str, user: str, k: int, n: int, base: str, paired: bool, up: bool = False
    ) -> Tensor:
        x, w, y = (tensors.get(a) for a in (src + ".out", key + ".weight", key + ".out"))
        wid = base + ".weight.storage"
        sid = key + ".out.storage"
        count = 2 if paired else 1
        if (
            key not in nodes
            or nodes[key].operator != "matmul"
            or nodes[key].support != "represented"
            or x is None
            or x.producer != src
            or x.shape.value != [1, 1, k]
            or w is None
            or w.role != "weight"
            or w.consumers != [key]
            or inputs[key] != {x.id, w.id}
            or w.shape.value != [k, n]
            or w.stored_shape.value != [n, k]
            or w.storage_dtype.value != "BF16"
            or w.storage_id != wid
            or aliases[wid] != count
            or wid not in stores
            or stores[wid].capacity.value != 2 * k * n * count
            or y is None
            or y.role != "intermediate"
            or y.producer != key
            or y.consumers != [user]
            or y.shape.value != [1, 1, n]
            or any(
                a.value is not None
                for a in (y.storage_dtype, y.stored_shape, y.compute_dtype, y.accumulation_dtype)
            )
            or y.storage_id != sid
            or aliases[sid] != 1
            or sid not in stores
            or stores[sid].category != "activation"
            or stores[sid].capacity.status != "unknown"
        ):
            raise ValueError("unexpected FFN binding: " + key)
        charge(key, "macs", k * n)
        charge(key, "flops", 2 * k * n)
        charge(key, "resident_capacity", 2 * k * n * count)
        charge(key, "logical_read", 2 * k * n + (0 if up else 2 * k))
        charge(key, "logical_write", None if up else 2 * n * count)
        return y

    # Stage all replacements before changing any tensor or removing old IDs.
    pending: list[tuple[Tensor, str, int, Evidence]] = []
    replacement: dict[str, Storage | None] = {}
    for i in range(93):
        layer = f"{phase}.layer.{i:03d}."
        ffn = layer + "ffn."
        pair = ffn + ("shared." if i else "")
        src = layer + "pre_ffn.cast_back"
        d = 6144 if i else 33792
        base = pair + "gate_up_proj"
        sid = base + ".out.storage"
        if sid in stores or aliases[sid]:
            raise ValueError("FFN storage collision: " + sid)
        gate = check(pair + "gate_proj", src, pair + "situ.gate_float", 7168, d, base, True)
        up = check(pair + "up_proj", src, pair + "situ.up_float", 7168, d, base, True, True)
        charge(pair + "situ.cast_back", "logical_read", 4 * d)
        charge(pair + "situ.cast_back", "logical_write", 2 * d)
        key = ffn + ("routed_down_proj" if i else "down_proj")
        n = 3584 if i else 7168
        down = check(
            key,
            src if i else pair + "situ.cast_back",
            ffn + "selected_experts.dispatch" if i else layer + "residual.add",
            7168 if i else d,
            n,
            key,
            False,
        )
        if i:
            charge(ffn + "selected_experts.gate_proj", "logical_read", 2 * n)
            if inputs[ffn + "selected_experts.dispatch"] != {down.id, ffn + "router.topk.out"}:
                raise ValueError("unexpected FFN dispatch")
        else:
            charge(phase + ".layer.001.pre_attention.cast_back", "logical_read", 43008)
            if layer + "residual.add.out" not in inputs[phase + ".layer.001.pre_attention.sources"]:
                raise ValueError("unexpected dense delta")
        for label, y, start in (("Gate 前半区", gate, 0), ("Up 后半区", up, 2 * d)):
            pending.append(
                (
                    y,
                    sid,
                    d,
                    note(f"{label} [{start}, {start + 2 * d}) B，整行 {4 * d} B，只由 Gate 记写。"),
                )
            )
        pending.append(
            (down, down.storage_id, n, note(f"独立下投影 [0, {2 * n}) B，整行 {2 * n} B。"))
        )
        replacement[up.storage_id] = None
        for old, new, size, text in (
            (gate.storage_id, sid, 4 * d, "Gate/Up 共享，整行写归 Gate"),
            (down.storage_id, down.storage_id, 2 * n, "独立下投影"),
        ):
            replacement[old] = Storage(
                id=new,
                category="activation",
                capacity=Metric(
                    status="known",
                    value=size,
                    unit="B",
                    known_subtotal=None,
                    reason=None,
                    formula_ref="F-C-FFN-1",
                    evidence=note(f"{text}，整行 {size} B。"),
                ),
            )
    for y, storage_id, width, info in pending:
        y.storage_dtype = KnownText(value="BF16", reason=None)
        y.stored_shape = Shape(value=[1, width], reason=None)
        y.storage_id = storage_id
        y.evidence = [info]
    ir.storages = [v for s in ir.storages if (v := replacement.get(s.id, s)) is not None]
