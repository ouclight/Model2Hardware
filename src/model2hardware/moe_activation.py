"""F07-C conditional MoE buffer and access audit, independent of v6 charges."""

from pathlib import Path

from model2hardware.activation_liveness import Row, load_reference
from model2hardware.contracts import Artifact
from model2hardware.dispatch_sources import run as dispatch_sources
from model2hardware.expert_sources import run as expert_sources
from model2hardware.linear_path_sources import expert_layout_sources
from model2hardware.mlp_sources import run as mlp_sources
from model2hardware.moe_flow import access_plan, trace_moe
from model2hardware.prepare_finalize_sources import run as prepare_sources
from model2hardware.reduction_sources import run as reduction_sources
from model2hardware.remaining_expert_sources import run as marlin_sources
from model2hardware.snapshots import DEFAULT_MANIFEST, _manifest_records, _read_verified
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

LAYERS = "vllm/model_executor/layers/"
MOE = LAYERS + "fused_moe/"
PROOFS = {
    "vllm/models/kimi_k3/nvidia/model.py": [
        (291, 305),
        (319, 343),
        (452, 518),
        (550, 578),
        (615, 688),
    ],
    LAYERS + "activation.py": [(184, 202)],
    "vllm/kernels/vllm_c.py": [(15, 44)],
    MOE + "runner/moe_runner.py": [(396, 428), (773, 813)],
    MOE + "experts/marlin_moe.py": [(90, 194), (286, 363), (599, 668), (690, 739), (849, 858)],
    MOE + "activation.py": [(361, 379)],
    MOE + "modular_kernel.py": [
        (247, 259),
        (924, 931),
        (1207, 1281),
        (1414, 1474),
        (1506, 1517),
        (1596, 1663),
    ],
    MOE + "prepare_finalize/no_dp_ep.py": [(41, 104)],
    MOE + "topk_weight_and_reduce.py": [(43, 74)],
    MOE + "utils.py": [(302, 309)],
    LAYERS + "quantization/utils/marlin_utils.py": [(30, 30), (399, 437)],
}


def evidence(root: Path) -> list[Row]:
    _, original = _manifest_records(DEFAULT_MANIFEST)
    records = {
        k.removeprefix("runtime/"): r for k, r in original.items() if k.startswith("runtime/")
    }
    for loader in (
        dispatch_sources,
        expert_sources,
        expert_layout_sources,
        mlp_sources,
        prepare_sources,
        reduction_sources,
        marlin_sources,
    ):
        for r in loader(root)["files"]:
            records[r["path"]] = r
    result = []
    for name, ranges in PROOFS.items():
        record = records[name]
        raw = _read_verified(
            root / "runtimes/vllm" / RUNTIME_COMMIT / name, record["sha256"], record["bytes"]
        )
        if len(raw.splitlines()) < max(b for _, b in ranges):
            raise ValueError("truncated MoE evidence")
        result.append(dict(path=name, sha256=record["sha256"], lines=ranges))
    return result


def workspace(m: int, top: int, n: int, k: int) -> Row:
    """Standard gated Marlin, BF16, one chunk. Shape arithmetic only."""
    if any(type(v) is not int or v < 1 for v in (m, top, n, k)):
        raise ValueError("expected positive expert dimensions")
    rows = m * top
    common = 2 * rows * max(n, k)
    second = 2 * rows * max(2 * n, k)
    return dict(
        workspace13_bytes=common,
        workspace2_bytes=second,
        simultaneous_payload_bytes=common + second,
        workspace13_views=dict(situ=2 * rows * n, fallback_reduction=2 * m * k),
        workspace2_views=dict(gate_up=4 * rows * n, weighted_down=2 * rows * k),
        separate_output_bytes=2 * m * k,
        lock_bytes_per_sm_per_stream_lane=16,
        actual_reservation_bytes=None,
        temporary_peak_bytes=None,
    )


def flow(alias: bool) -> Row:
    """Data dependencies only. Shared and routed branches may overlap."""
    entries = access_plan(alias)
    paths = [
        (["hidden"], "logits"),
        (["hidden"], "latent"),
        (["latent"], "gate_up"),
        (["gate_up"], "situ"),
        (["situ"], "weighted_down"),
        (["weighted_down"], "reduced" if alias else "staged"),
        (["reduced"], "normalized"),
        (["normalized"], "projected"),
        (["hidden"], "shared_gate_up"),
        (["shared_gate_up"], "shared_situ"),
        (["shared_situ"], "shared_output"),
        (["projected", "shared_output"], "merged"),
    ]
    if not alias:
        paths.insert(6, (["staged"], "reduced"))
    sizes = {"hidden": 14336}
    buffers = []
    for entry, (reads, output) in zip(entries, paths, strict=True):
        if output in sizes or sum(sizes[x] for x in reads) != entry["read_bytes"]:
            raise ValueError("inconsistent activation boundaries")
        sizes[output] = entry["write_bytes"]
        buffers.append(dict(**entry, inputs=reads, output=output))
    # Local stage order: gate/up, activation, down, sum, optional copy.
    windows = [
        ("gate_up", "workspace2", 0, 2),
        ("situ", "workspace13", 1, 3),
        ("weighted_down", "workspace2", 2, 4),
    ]
    if not alias:
        windows.append(("staged", "workspace13", 3, 5))
    storage = workspace(1, 16, 3072, 3584)
    occupied: set[tuple[str, int]] = set()
    for name, sid, start, end in windows:
        slots = {(sid, i) for i in range(start, end)}
        if not slots or slots & occupied:
            raise ValueError("overlapping or empty cache use")
        occupied.update(slots)
        if sizes[name] > storage[sid + "_bytes"]:
            raise ValueError("view exceeds workspace")
    return dict(
        output_alias=alias,
        selected=False,
        operations=buffers,
        workspace_uses=windows,
        merge_live_payload_bytes=sum(sizes[k] for k in ("projected", "shared_output", "merged")),
    )


def regions(data: Artifact) -> list[Row]:
    assert data.analysis is not None
    base = data.scenario.id + ".decode.layer."
    metrics = {(r.node_id, r.name): r.metric for r in data.analysis.metrics}
    rows = []
    for i, (p, leaves) in enumerate(trace_moe(data.ir, data.scenario.id + ".decode").items(), 1):
        layer = p.removesuffix("ffn.")
        weights = {}
        routed = {}
        for name in leaves:
            read = metrics[p + name, "logical_read"]
            write = metrics[p + name, "logical_write"]
            if read.status == write.status == "known" and name.startswith("router."):
                routed[name] = [read.value, write.value]
            elif read.status == "incomplete" and read.known_subtotal and write.status == "unknown":
                weights[name] = read.known_subtotal
            elif (read.status, write.status) != ("unknown", "unknown"):
                raise ValueError("unexpected existing charge")
        if (
            len(weights) != 10
            or len(routed) != 9
            or routed["router.sigmoid"] != [3584, 0]
            or routed["router.topk"] != [0, 64]
            or routed["router.runtime_routing"] != [0, 64]
        ):
            raise ValueError("unexpected v6 weights or routing")
        rows.append(
            dict(
                module=p[:-1],
                members=leaves,
                existing_weight_reads=weights,
                existing_router_read_write=routed,
                input=layer + "pre_ffn.cast_back",
                output=p + "merge",
                next_attnres=base + f"{i + 1:03d}.pre_attention"
                if i < 92
                else data.scenario.id + ".decode.final_attnres",
            )
        )
    return rows


def audit(path: Path, root: Path = Path("sources")) -> Row:
    data, digest, config = load_reference(path, root)
    expected = dict(
        num_hidden_layers=93,
        hidden_size=7168,
        hidden_act="situ",
        num_experts=896,
        num_experts_per_token=16,
        moe_intermediate_size=3072,
        routed_expert_hidden_size=3584,
        num_shared_experts=2,
        routed_scaling_factor=1.0,
    )
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("unexpected MoE configuration")
    layers = regions(data)
    cases = []
    for alias in (True, False):
        trace = flow(alias)
        entries = trace["operations"]
        cases.append(
            dict(
                **trace,
                activation_read_bytes=sum(r["read_bytes"] for r in entries) * len(layers),
                activation_write_bytes=sum(r["write_bytes"] for r in entries) * len(layers),
            )
        )
    return dict(
        scope="F07-C",
        artifact_sha256=digest,
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        sources=evidence(root),
        dimensions=expected,
        profile_sha256=data.scenario.formats_and_conditions["runtime_profile_sha256"].value,
        assumptions=[
            "单行 BF16、普通 eager CUDA、Marlin W4A16 Standard、NoDPEP 同步完成。",
            "无 LoRA、hook、额外量化或 padding，融合 SiTU、vllm_c RMSNorm，普通共享分支。",
            "每个外部激活边界只计一次，排除已有权重与路由、索引排序、锁、内部重复加载。",
            "CUDA 同形同型同设备连续目标直接复用。另列目标不同且可复制的条件对照。",
        ],
        summary=dict(
            layers=len(layers),
            unsupported=sum(
                n.kind == "operator"
                and ".ffn." in n.id
                and ".layer.000." not in n.id
                and n.support == "unsupported"
                for n in data.ir.nodes
            ),
            members=sum(len(r["members"]) for r in layers),
            existing_weight_read_bytes=sum(
                sum(r["existing_weight_reads"].values()) for r in layers
            ),
            existing_router_read_bytes=sum(
                v[0] for r in layers for v in r["existing_router_read_write"].values()
            ),
            existing_router_write_bytes=sum(
                v[1] for r in layers for v in r["existing_router_read_write"].values()
            ),
            complete_traffic_bytes=None,
            temporary_peak_bytes=None,
        ),
        workspace=workspace(1, 16, 3072, 3584),
        cases=cases,
        layers=layers,
    )
