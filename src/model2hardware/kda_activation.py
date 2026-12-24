"""F07-D: reconcile conditional KDA activation traffic with the pinned v6 plan."""

from collections import defaultdict
from pathlib import Path

from model2hardware.activation_liveness import Row, load_reference, peak
from model2hardware.attention_flow import additions
from model2hardware.contracts import Artifact, Metric
from model2hardware.gated_norm_conditions import check_graph
from model2hardware.kimi3 import _layer_kinds
from model2hardware.linear_path_sources import gated_norm_sources
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_CONV,
    RUNTIME_KDA,
    RUNTIME_RECURRENCE,
    _manifest_records,
    _read_verified,
)
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

METADATA = "vllm/models/kimi_k3/nvidia/kda_metadata.py"
FLA = "vllm/third_party/flash_linear_attention/ops/kda.py"
PROOFS = {
    RUNTIME_KDA: [
        (616, 678),
        (930, 992),
        (1110, 1129),
        (1163, 1172),
        (1221, 1249),
        (1310, 1317),
        (1501, 1554),
    ],
    METADATA: [(330, 358), (445, 458), (627, 635)],
    RUNTIME_CONV: [(1167, 1196), (1218, 1236), (1282, 1295)],
    RUNTIME_RECURRENCE: [(524, 580), (582, 671)],
    FLA: [(337, 374), (417, 449), (510, 527)],
}


def evidence(root: Path) -> list[Row]:
    _, records = _manifest_records(DEFAULT_MANIFEST)
    records["runtime/" + FLA] = gated_norm_sources(root)["files"][-1]
    result = []
    for name, lines in PROOFS.items():
        record = records["runtime/" + name]
        raw = _read_verified(
            root / "runtimes/vllm" / RUNTIME_COMMIT / name, record["sha256"], record["bytes"]
        )
        if max(end for _, end in lines) > len(raw.splitlines()):
            raise ValueError("incomplete KDA source")
        result.append(dict(path=name, sha256=record["sha256"], lines=lines))
    return result


def split_layout(heads: int, width: int) -> Row:
    """BF16 regular merged projection. Offsets are byte offsets into one row."""
    if any(type(v) is not int or v < 1 for v in (heads, width)):
        raise ValueError("invalid KDA projection")
    offsets = {}
    start = 0
    for name, count in zip(
        ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj"),
        (heads * width,) * 4 + (width, heads),
        strict=True,
    ):
        offsets[name] = dict(offset_bytes=start, size_bytes=2 * count)
        start += 2 * count
    padding = (-start) % 32
    return dict(slices=offsets, padding_bytes=padding, row_bytes=start + padding)


def usage() -> Row:
    """Explicit local buffers, from allocation through last required use only."""
    windows = [
        ("merged", 0, 7, 98752),
        ("raw_gate", 1, 5, 24576),
        ("core", 2, 8, 24576),
        ("conv_out", 3, 5, 73728),
        ("recurrent_tmp", 4, 6, 24576),
        ("rstd", 6, 7, 384),
        ("projected", 7, 8, 14336),
    ]
    return dict(
        steps=[
            "in_proj_qkvgfab",
            "f_b_proj",
            "allocate_core",
            "conv",
            "recurrence",
            "copy_to_core",
            "gated_norm",
            "o_proj",
        ],
        intervals=windows,
        local=peak(
            [(name, start, end) for name, start, end, _ in windows],
            {name: size for name, _, _, size in windows},
        ),
    )


def regions(data: Artifact, indices: list[int]) -> list[Row]:
    assert data.analysis is not None
    base = data.scenario.id + ".decode.layer."
    roots = [base + f"{i:03d}.attention" for i in indices]
    check_graph(data.ir, roots, selected=True)
    operators: dict[str, list[str]] = defaultdict(list)
    for n in data.ir.nodes:
        if n.kind == "operator" and n.id.startswith(base) and ".attention." in n.id:
            layer, leaf = n.id.split(".attention.", 1)
            operators[layer + ".attention"].append(leaf)
    tensors = {t.producer: t for t in data.ir.tensors if t.producer is not None}
    inputs: dict[str, set[str]] = defaultdict(set)
    for producer, t in tensors.items():
        for c in t.consumers:
            inputs[c].add(producer)
    metrics: dict[tuple[str, str], Metric] = {
        (m.node_id, m.name): m.metric for m in data.analysis.metrics
    }
    projected = split_layout(96, 128)["slices"]
    rows = []
    for i, root in zip(indices, roots, strict=True):
        p = root + "."
        layer = root.removesuffix("attention")
        source = layer + "pre_attention.cast_back"
        sink = layer + "attention_prefix." + ("reset" if i % 12 == 0 else "add")
        leaves = operators[root]
        if len(leaves) != 64 or tensors[p + "o_proj"].consumers != [sink]:
            raise ValueError("unexpected KDA boundaries")
        for name, part in projected.items():
            if inputs[p + name] != {source} or tensors[p + name].shape.value != [
                1,
                1,
                part["size_bytes"] // 2,
            ]:
                raise ValueError("unexpected merged projection slice")
        for name, parents in {
            "convolution.qkv_stack": ["q_proj", "k_proj", "v_proj"],
            "convolution.input_cast": ["convolution.qkv_stack"],
            "f_b_proj": ["f_a_proj"],
            "gate_heads": ["f_b_proj"],
            "recurrence.gate_bias": ["gate_heads"],
            "recurrence.beta_sigmoid": ["b_proj"],
            "recurrence.cast_back": ["recurrence.readout"],
            "flatten": ["output_gated"],
            "o_proj": ["flatten"],
        }.items():
            if inputs[p + name] != {p + q for q in parents}:
                raise ValueError("unexpected KDA dataflow: " + name)
        for names in (
            ("f_b_proj", "gate_heads"),
            ("g_proj", "output_gate_heads"),
            ("recurrence.cast_back", "output_gated", "flatten"),
        ):
            if len({tensors[p + name].storage_id for name in names}) != 1:
                raise ValueError("unexpected KDA alias")
        old = {}
        for name in leaves:
            read = metrics[p + name, "logical_read"]
            write = metrics[p + name, "logical_write"]
            if read.unit != "B" or write.unit != "B":
                raise ValueError("unexpected KDA unit")
            old[name] = [
                read.value if read.status == "known" else read.known_subtotal,
                write.value if write.status == "known" else write.known_subtotal,
            ]
        for name, pair in {
            "convolution.qkv_stack": [73728, 0],
            "convolution.input_cast": [0, 0],
            "recurrence.gate_bias": [49152, 0],
            "recurrence.beta_sigmoid": [0, 0],
            "recurrence.cast_back": [0, 0],
            "output_norm.square": [24576, 0],
            "output_sigmoid": [24576, 0],
            "output_gated": [0, 24576],
            "output_norm.rsqrt": [0, 384],
            "flatten": [None, None],
            "gate_heads": [None, None],
        }.items():
            if old[name] != pair:
                raise ValueError("changed v6 charge: " + name)
        # The kernel's zero internal read remains valid. The subsequent wrapper
        # copy is a separate event, with no corresponding leaf in the v6 IR.
        if metrics[p + "recurrence.cast_back", "logical_read"].status != "known":
            raise ValueError("changed recurrence boundary")
        for item in additions():
            if item["operation"] == "copy_to_core":
                if p + item["owner"] in tensors:
                    raise ValueError("copy already represented")
                continue
            owner = p + item["owner"]
            for direction in ("read", "write"):
                if (
                    item[direction + "_bytes"]
                    and metrics[owner, "logical_" + direction].status == "known"
                ):
                    raise ValueError("overlapping KDA charge")
        rows.append(
            dict(
                module=root,
                input=source,
                output=p + "o_proj",
                consumer=sink,
                existing_read_write_subtotals=old,
            )
        )
    return rows


def audit(path: Path, root: Path = Path("sources")) -> Row:
    data, digest, config = load_reference(path, root)
    linear = config["linear_attn_config"]
    indices = [i for i, (kind, _) in enumerate(_layer_kinds(config)) if kind == "KDA"]
    if (
        len(indices),
        config["hidden_size"],
        linear["num_heads"],
        linear["head_dim"],
        linear["short_conv_kernel_size"],
        linear["use_full_rank_gate"],
    ) != (69, 7168, 96, 128, 4, True):
        raise ValueError("unexpected KDA dimensions")
    layers = regions(data, indices)
    plan = additions()
    summary: Row = dict(
        layers=len(layers),
        operators=sum(len(r["existing_read_write_subtotals"]) for r in layers),
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
    )
    for i, direction in enumerate(("read", "write")):
        old = sum(
            pair[i] or 0 for r in layers for pair in r["existing_read_write_subtotals"].values()
        )
        added = len(layers) * sum(item[direction + "_bytes"] for item in plan)
        summary["existing_" + direction + "_subtotal_bytes"] = old
        summary["additional_" + direction + "_bytes"] = added
        summary["conditional_" + direction + "_subtotal_bytes"] = old + added
    return dict(
        scope="F07-D",
        selected=False,
        artifact_sha256=digest,
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        profile_sha256=data.scenario.formats_and_conditions["runtime_profile_sha256"].value,
        sources=evidence(root),
        layers=layers,
        summary=summary,
        projection=split_layout(96, 128),
        usage=usage(),
        additional_per_layer=plan,
        assumptions=[
            "单有效行、有效状态槽、无投机或 Prefill、普通 eager BF16，禁用捕获重叠路径。",
            "Triton 卷积、递推和连续原位 FLA 门控 Norm。无独立拼接、同型转换或 Norm 自拷贝。",
            "递推输出与 core 分配独立，结果复制一次。runtime.copy_to_core 仅为审计事件。",
            "保留 IR 别名和原有递推内部零读取，物理流量未知。",
            "局部区间只跟踪显式缓冲区至最后必要使用。S=0 仅按纯 Decode 假设核算。",
        ],
    )
