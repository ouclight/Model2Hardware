"""F07-E: conditional NoPE MLA activation boundaries, independent of product charges."""

from collections import defaultdict
from pathlib import Path

from model2hardware.activation_liveness import Row, load_reference, peak, workspace_example
from model2hardware.attention_flow import plan
from model2hardware.contracts import Artifact
from model2hardware.kimi3 import _layer_kinds
from model2hardware.linear_path_sources import (
    mla_activation_sources,
    mla_memory_sources,
    mla_sources,
)
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_MLA,
    RUNTIME_MLA_INSERT,
    RUNTIME_MODEL,
    _manifest_records,
    _read_verified,
)
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

PROOFS = {
    RUNTIME_MODEL: [(745, 788), (1023, 1023), (1050, 1057)],
    RUNTIME_MLA: [
        (119, 127),
        (143, 169),
        (216, 243),
        (492, 498),
        (520, 596),
        (623, 639),
        (670, 678),
        (702, 751),
        (802, 811),
    ],
    RUNTIME_MLA_INSERT: [(241, 278), (313, 326)],
    "vllm/models/kimi_k3/nvidia/low_latency_gemm.py": [(936, 938)],
    "vllm/models/common/ops/__init__.py": [(5, 9)],
    "vllm/models/common/ops/fused_qk_rmsnorm.py": [(35, 90), (195, 221)],
    "vllm/v1/attention/backends/mla/triton_mla.py": [(47, 55), (286, 320), (365, 378)],
    "vllm/v1/attention/ops/triton_decode_attention.py": [(338, 356), (384, 479), (619, 658)],
}


def evidence(root: Path) -> list[Row]:
    _, records = _manifest_records(DEFAULT_MANIFEST)
    for loader in (mla_activation_sources, mla_sources, mla_memory_sources):
        for r in loader(root)["files"]:
            records["runtime/" + r["path"]] = r
    result = []
    for name, lines in PROOFS.items():
        record = records["runtime/" + name]
        raw = _read_verified(
            root / "runtimes/vllm" / RUNTIME_COMMIT / name, record["sha256"], record["bytes"]
        )
        if max(end for _, end in lines) > len(raw.splitlines()):
            raise ValueError("incomplete MLA evidence")
        result.append(dict(path=name, sha256=record["sha256"], lines=lines))
    return result


def scratch(tokens: int) -> Row:
    """One unsaturated split-KV example. Keep scratch traffic separate from region traffic."""
    example = workspace_example(tokens)
    call = example["call"]
    # Local stages: initialize output/LSE, stage 1, stage 2, value expansion.
    return dict(
        selected=False,
        visible_tokens=tokens,
        minimum_sms=example["minimum_sms"],
        splits=call["splits"],
        nonempty_splits=call["nonempty_splits"],
        mid_read_bytes=call["mid_read_B"],
        mid_write_bytes=call["mid_write_B"],
        request_aligned_bytes=call["manager_aligned_request_B"],
        buffers=[
            ("query", 0, 2, 110592),
            ("attn_out", 0, 4, 24576),
            ("latent_out", 0, 4, 98304),
            ("lse", 0, 3, 192),
            ("mid", 1, 3, call["logits_B"]),
        ],
        three_buffer_payload_bytes=example["three_buffers"]["peak_bytes"],
        initialization_payload_bytes=example["zeros_payload_bytes"],
        initialization_traffic_bytes=None,
        actual_reservation_bytes=None,
    )


def merged_usage(work: Row, materialized: bool) -> Row:
    """Last required use in the serial projection case, not physical deallocation."""
    # The gate keeps the entire merged row live, including the latent K slice.
    steps = [
        "project",
        "q_kv_norm",
        "q_b",
        "allocate_attention",
        "absorb",
        "concat_insert",
        "initialize",
        "stage1",
        "stage2",
        "expand",
        "sigmoid_or_fused_gate",
        "multiply",
        "o_proj",
    ]
    windows = [
        ("qkv_gate", 0, 11, 28800),
        ("q_norm", 1, 3, 3072),
        ("kv_norm", 1, 6, 1024),
        ("q_heads", 2, 6, 36864),
        ("attn_out", 3, 12 if materialized else 11, 24576),
        ("absorbed", 4, 6, 98304),
        ("query", 5, 8, 110592),
        ("latent_out", 6, 10, 98304),
        ("lse", 6, 9, 192),
        ("mid", 7, 9, work["splits"] * 96 * 513 * 4),
        ("gated", 11 if materialized else 10, 13, 24576),
        ("output", 12, 13, 14336),
    ]
    if materialized:
        windows.append(("sigmoid", 10, 12, 24576))
    else:
        steps[11] = "no_separate_multiply"
    payload = [sum(size for _, a, b, size in windows if a <= i < b) for i in range(len(steps))]
    return dict(
        first_payload_peak_step=payload.index(max(payload)),
        steps=steps,
        intervals=windows,
        local=peak(
            [(name, a, b) for name, a, b, _ in windows],
            {name: size for name, _, _, size in windows},
        ),
    )


def regions(data: Artifact, indices: list[int]) -> list[Row]:
    assert data.analysis is not None
    base = data.scenario.id + ".decode.layer."
    tokens = data.scenario.history_tokens + 1
    pages = (tokens + 5759) // 5760
    groups: dict[str, list[str]] = defaultdict(list)
    for n in data.ir.nodes:
        if n.kind == "operator" and n.id.startswith(base) and ".attention." in n.id:
            layer, name = n.id.split(".attention.", 1)
            groups[layer + ".attention"].append(name)
    outputs = {t.producer: t for t in data.ir.tensors if t.producer}
    incoming: dict[str, set[str]] = defaultdict(set)
    for key, t in outputs.items():
        for c in t.consumers:
            incoming[c].add(key)
    metrics = {(r.node_id, r.name): r.metric for r in data.analysis.metrics}
    rows = []
    for i in indices:
        layer = base + f"{i:03d}."
        module = layer + "attention"
        p = module + "."
        source = layer + "pre_attention.cast_back"
        sink = layer + "attention_prefix.add"
        leaves = groups[module]
        if len(leaves) != 46 or outputs[p + "o_proj"].consumers != [sink]:
            raise ValueError("unexpected MLA boundary")
        for name, dims in {
            "q_a_proj": [1536],
            "kv_a_proj": [576],
            "q_b_proj": [18432],
            "q_heads": [96, 192],
            "q_nope": [96, 128],
            "q_shared": [96, 64],
            "kv_shared": [64],
            "kv_latent": [512],
            "q_absorb": [96, 512],
            "q_concat": [96, 576],
            "pv": [96, 512],
            "v_expand": [96, 128],
            "g_proj": [12288],
            "o_proj": [7168],
        }.items():
            if outputs[p + name].shape.value != [1, 1, *dims]:
                raise ValueError("unexpected MLA shape: " + name)
        for name in ("q_a_proj", "kv_a_proj", "g_proj"):
            if incoming[p + name] != {source}:
                raise ValueError("unexpected projection source")
        for name, parents in {
            "q_norm.square": ["q_a_proj"],
            "kv_norm.square": ["kv_latent"],
            "q_b_proj": ["q_norm.affine"],
            "q_heads": ["q_b_proj"],
            "q_shared": ["q_heads"],
            "q_nope": ["q_heads"],
            "kv_shared": ["kv_a_proj"],
            "kv_latent": ["kv_a_proj"],
            "q_absorb": ["q_nope", "w_uk"],
            "q_concat": ["q_absorb", "q_shared"],
            "kv_concat": ["kv_norm.affine", "kv_shared"],
            "v_expand": ["pv", "w_uv"],
            "flatten": ["v_expand"],
            "output_sigmoid": ["g_proj"],
            "gate_mul": ["flatten", "output_sigmoid"],
            "o_proj": ["gate_mul"],
        }.items():
            if incoming[p + name] != {p + parent for parent in parents}:
                raise ValueError("unexpected MLA edge: " + name)
        old = {}
        for name in leaves:
            read = metrics[p + name, "logical_read"]
            write = metrics[p + name, "logical_write"]
            if read.unit != "B" or write.unit != "B":
                raise ValueError("unexpected MLA unit")
            old[name] = [
                read.value if read.status == "known" else read.known_subtotal,
                write.value if write.status == "known" else write.known_subtotal,
            ]
        for owner in plan(True, True)["operations"]:
            key = p + owner["owner"]
            if (
                metrics[key, "logical_read"].status == "known"
                or metrics[key, "logical_write"].status != "unknown"
            ):
                raise ValueError("unexpected prior activation charge")
        for name, pair in {
            "w_uk": [0, 0],
            "w_uv": [0, 0],
            "q_absorb": [12607488, 98304],
            "q_concat": [110592, 110592],
            "kv_concat": [1152, 0],
            "cache_format": [0, 0],
            "cache_append": [8, 0],
            "latent_kv_write": [0, 1152],
            "query_format": [0, 0],
            "cache_read": [tokens * 1152 + 4 * pages + 4, 0],
            "qk": [110592, 0],
            "pv": [0, 98496],
            "v_expand": [12681216, 24576],
            "q_norm.affine": [3072, None],
            "kv_norm.affine": [1024, None],
        }.items():
            if old[name] != pair:
                raise ValueError("changed v6 MLA charge: " + name)
        rows.append(
            dict(
                module=module,
                input=source,
                output=p + "o_proj",
                consumer=sink,
                existing_read_write_subtotals=old,
            )
        )
    return rows


def audit(path: Path, root: Path = Path("sources")) -> Row:
    data, digest, config = load_reference(path, root)
    indices = [i for i, (kind, _) in enumerate(_layer_kinds(config)) if kind == "MLA"]
    expected = dict(
        hidden_size=7168,
        num_attention_heads=96,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
    )
    if (
        len(indices) != 24
        or config.get("dsa_config")
        or config.get("mla_use_nope") is not True
        or config.get("mla_use_output_gate") is not True
        or any(config[k] != v for k, v in expected.items())
    ):
        raise ValueError("unexpected MLA configuration")
    layers = regions(data, indices)
    mla_layers = {r["module"].removesuffix(".attention") for r in layers}
    summary: Row = dict(
        layers=len(layers),
        operators=sum(len(r["existing_read_write_subtotals"]) for r in layers),
        unsupported=sum(
            n.kind == "operator"
            and n.support == "unsupported"
            and n.id.partition(".attention.")[0] in mla_layers
            for n in data.ir.nodes
        ),
        rope_applied=False,
        shared_width=64,
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
    )
    for j, direction in enumerate(("read", "write")):
        summary["existing_" + direction + "_subtotal_bytes"] = sum(
            pair[j] or 0
            for layer in layers
            for pair in layer["existing_read_write_subtotals"].values()
        )
    work = scratch(data.scenario.history_tokens + 1)
    cases = []
    for split in (False, True):
        for temp in (False, True):
            case = plan(split, temp)
            for direction in ("read", "write"):
                case["additional_" + direction + "_bytes"] = (
                    len(layers) * case[direction + "_per_layer"]
                )
            case["ordered_usage"] = None if split else merged_usage(work, temp)
            cases.append(case)
    return dict(
        scope="F07-E",
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        artifact_sha256=digest,
        profile_sha256=data.scenario.formats_and_conditions["runtime_profile_sha256"].value,
        sources=evidence(root),
        layers=layers,
        summary=summary,
        cases=cases,
        scratch=work,
        assumptions=[
            "单行 BF16、普通 NoPE、Q-LoRA、无 DSA、有效 slot、单 rank Triton MLA。",
            "辅助流分投影与合并投影互斥。门控编译结果未知，分别列出物化和融合条件。",
            "已有投影吸收、缓存、归约输出及后续 AttnRes 读取不重复计。",
            "局部 Mid_O 样例沿用 F07-A 的 M=N、无滑窗、非 batch-invariant、SM 不截断条件。",
            "只列局部必要使用区间。初始化和工作区流量分列，不计入激活增量。",
        ],
    )
