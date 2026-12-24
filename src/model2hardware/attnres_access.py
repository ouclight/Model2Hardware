"""F07-B: conditional AttnRes boundary traffic. Never updates the v6 access plan."""

from pathlib import Path

from model2hardware.activation_liveness import Row, load_reference
from model2hardware.activation_sources import run as activation_sources
from model2hardware.attnres_flow import VECTOR, boundary, trace
from model2hardware.contracts import Artifact
from model2hardware.snapshots import DEFAULT_MANIFEST, _manifest_records, _read_verified
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT


def evidence(root: Path) -> list[Row]:
    _, original = _manifest_records(DEFAULT_MANIFEST)
    extra = {r["path"]: r for r in activation_sources(root)["files"]}
    result = []
    for name, lines in (
        (
            "vllm/models/kimi_k3/nvidia/model.py",
            [(822, 829), (874, 888), (902, 921), (1241, 1265), (1292, 1305)],
        ),
        (
            "vllm/models/kimi_k3/nvidia/ops/attn_res.py",
            [(67, 94), (99, 135), (157, 166), (182, 244)],
        ),
        ("vllm/_custom_ops.py", [(2949, 2975)]),
        (
            "csrc/kimi_k3/attn_res_kernel.cu",
            [(39, 47), (327, 361), (378, 409), (456, 474), (499, 516), (761, 879), (968, 1027)],
        ),
    ):
        record = extra.get(name) or original["runtime/" + name]
        raw = _read_verified(
            root / "runtimes/vllm" / RUNTIME_COMMIT / name, record["sha256"], record["bytes"]
        )
        if max(end for _, end in lines) > len(raw.splitlines()):
            raise ValueError("incomplete AttnRes evidence")
        result.append(dict(path=name, sha256=record["sha256"], lines=lines))
    return result


def regions(data: Artifact) -> list[Row]:
    assert data.analysis is not None
    phase = data.scenario.id + ".decode"
    calls = trace(data.ir, phase)
    metrics = {(m.node_id, m.name): m.metric for m in data.analysis.metrics}
    for call in calls:
        members, weights = call["members"], call["weight_owners"]
        for leaf in members:
            read = metrics[leaf, "logical_read"]
            write = metrics[leaf, "logical_write"]
            expected = ("incomplete", VECTOR) if leaf in weights else ("unknown", None)
            if (read.status, read.known_subtotal) != expected or write.status != "unknown":
                raise ValueError("unexpected v6 charge")
    norm_read = metrics[phase + ".output.final_norm.square", "logical_read"]
    if (norm_read.status, norm_read.known_subtotal) != ("incomplete", VECTOR):
        raise ValueError("invalid final boundary")
    return calls


def windows(calls: list[Row]) -> Row:
    """Half-open usage in AttnRes call order. No claim about allocator lifetimes."""
    prefixes: list[Row] = []
    slots: list[Row] = []
    for i, call in enumerate(calls):
        source = call["prefix_backing"]
        if not prefixes or prefixes[-1]["source"] != source:
            prefixes.append(dict(source=source, start=i, end_exclusive=i + 1))
        prefixes[-1]["end_exclusive"] = i + 1
        if call["saved_block"]:
            slots.append(
                dict(source=call["saved_block"], slot=len(slots), start=i, end_exclusive=len(calls))
            )
    return dict(prefix_uses=prefixes, block_contents=slots)


def audit(path: Path, root: Path = Path("sources")) -> Row:
    data, digest, config = load_reference(path, root)
    if [config[k] for k in ("num_hidden_layers", "attn_res_block_size", "hidden_size")] != [
        93,
        12,
        7168,
    ]:
        raise ValueError("unexpected AttnRes dimensions")
    calls = regions(data)
    totals = {
        k: sum(c[k] for c in calls)
        for k in (*boundary(0, False, False), "existing_weight_read_bytes")
    }
    return dict(
        scope="F07-B",
        selected=False,
        artifact_sha256=digest,
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        sources=evidence(root),
        profile_sha256=data.scenario.formats_and_conditions["runtime_profile_sha256"].value,
        assumptions=[
            "v6 F01 eager Marlin BF16 条件，单行普通 forward，无辅助采集、PP 切分或 SP。",
            "有效布局且调用成功。未选择 native 或 Triton。激活不含内部重读或权重。",
            "reset 为引用替换，写块使用更新后的 prefix。调用序号不代表物理时间。",
        ],
        summary=dict(
            **totals,
            activation_read_bytes=sum(v for k, v in totals.items() if k.endswith("_read")),
            activation_write_bytes=sum(v for k, v in totals.items() if k.endswith("_write")),
            calls=len(calls),
            members=sum(len(c["members"]) for c in calls),
            block_buffer_payload_bytes=8 * VECTOR,
            temporary_peak_bytes=None,
            physical_traffic_bytes=None,
        ),
        exclusions=dict(
            final_norm_existing_read_bytes=VECTOR,
            first_call_score_weights=dict(
                triton_skips_score=True,
                native_source_loads_present=True,
                actual_native_read_bytes=None,
                v6_score_owners=[],
            ),
        ),
        usage=windows(calls),
        calls=calls,
    )
