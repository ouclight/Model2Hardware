"""Read-only C6 convolution evidence audit; never adds values to product metrics.

Rules describe the pinned ordinary Decode call, not a generic kernel simulator.
The logical boundary excludes input conversion and repeated internal loads.
"""

from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact, GraphNode, Storage, Tensor
from model2hardware.kimi3 import _check_scenario, _layer_kinds
from model2hardware.runtime_profile import (
    DEFAULT_PROFILE,
    KDA_ANALYSIS_PLAN,
    load_runtime_baseline,
)
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_CONV,
    RUNTIME_KDA,
    load_kimi3_runtime_baseline_evidence,
    load_kimi3_sources,
)

SPEC = "docs/M2_MODEL_ANALYSIS_SPEC.md#c6kda-卷积边界与物化核验"
OUTPUT_UNKNOWN = "输出保留原投影 dtype；输入转 BF16 不证明输出为 BF16，投影格式仍待核验"
INDEX_UNKNOWN = "普通 Decode index 生产端存储宽度未知；注释 int32/to(int64) 不是存储证据"


def _total(accesses: list[dict[str, Any]]) -> dict[str, Any]:
    known = sum(a["bytes"] for a in accesses if a["bytes"] is not None)
    missing = list(dict.fromkeys(a["buffer"] for a in accesses if a["bytes"] is None))
    return {
        "value": None if missing else known,
        "known_subtotal": known,
        "unknown_buffers": missing,
    }


def convolution_boundary(
    heads: int, dim: int, width: int, *, weight_verified: bool = False
) -> dict[str, Any]:
    """One active slot, one token; BF16 input/state, conditionally verified FP32 weight."""
    if (
        any(type(x) is not int or x <= 0 for x in (heads, dim, width))
        or not 2 <= width <= 7
        or type(weight_verified) is not bool
    ):
        raise ValueError("unsupported convolution dimensions/evidence flag")
    channels = 3 * heads * dim

    def access(
        name: str,
        elements: int,
        size: int | None,
        dtype: str | None,
        formula: str,
        reason: str = "",
    ) -> dict[str, Any]:
        return {
            "buffer": name,
            "elements": elements,
            "storage_dtype": dtype,
            "bytes_per_element": size,
            "bytes": None if size is None else elements * size,
            "formula": formula,
            "formula_ref": SPEC,
            "reason": reason or None,
        }

    reads = [
        access("kernel_input_after_cast", channels, 2, "BF16", "3*H*D*2"),
        access("conv_history", channels * (width - 1), 2, "BF16", "3*H*D*(W-1)*2"),
        access(
            "conv_weight",
            channels * width,
            4 if weight_verified else None,
            "FP32" if weight_verified else None,
            "3*H*D*W*4 (requires all three parameter headers)",
            "" if weight_verified else "q/k/v 卷积参数头部未全部核验；不从逻辑 shape 补造字节",
        ),
        access("state_index", 1, None, None, "1*index_storage_bytes", INDEX_UNKNOWN),
    ]
    writes = [
        access("conv_history", channels * (width - 1), 2, "BF16", "3*H*D*(W-1)*2"),
        access(
            "packed_conv_out",
            channels,
            None,
            None,
            "3*H*D*projection_storage_bytes",
            OUTPUT_UNKNOWN,
        ),
    ]
    return {
        "dimensions": {"B": 1, "T": 1, "H": heads, "D": dim, "W": width, "C": channels},
        "reads": reads,
        "writes": writes,
        "read_total": _total(reads),
        "write_total": _total(writes),
        "scope": "一次 kernel 调用的唯一逻辑边界 payload；非实际 HBM/事务或全部卷积流量",
        "excluded": [
            "边界外输入 dtype 转换的条件读写",
            "kernel 内重复 load、通道 block 重复 index 加载、padding lane 与缓存行为",
            "无 bias/varlen/投机分支下不存在的 bias/query_start_loc/accepted_tokens 输入",
            "完整状态池容量、缓冲区生命周期与临时峰值",
        ],
        "internal_logical_steps": ["window", "product", "sum", "sigmoid", "silu", "history_shift"],
    }


def _check_targets(
    attn: str,
    h: int,
    d: int,
    w: int,
    nodes: dict[str, GraphNode],
    tensors: dict[str, Tensor],
    storages: dict[str, Storage],
    refs: dict[str, set[str]],
    inputs: dict[str, set[str]],
) -> dict[str, Any]:
    """Bind audited facts to existing logical IDs, without claiming runtime allocation aliases."""
    conv = attn + ".convolution"
    phase = attn.rsplit(".layer.", 1)[0]
    if (
        attn not in nodes
        or nodes[attn].kind != "module"
        or nodes[attn].parent_id != attn.removesuffix(".attention")
        or conv not in nodes
        or nodes[conv].kind != "module"
        or nodes[conv].parent_id != attn
    ):
        raise ValueError("missing KDA convolution module")
    for name, operator in (
        ("qkv_stack", "stack"),
        ("input_cast", "cast"),
        ("window", "concat"),
        ("product", "multiply"),
        ("sum", "reduce_sum"),
        ("sigmoid", "sigmoid"),
        ("silu", "multiply"),
        ("history_shift", "slice"),
    ):
        node = nodes.get(conv + "." + name)
        if (
            node is None
            or node.kind != "operator"
            or node.operator != operator
            or node.parent_id != conv
        ):
            raise ValueError("KDA convolution logical operator differs from audit target")
    for suffix, shape in (
        ("qkv_stack.out", [1, 3, h, d, 1]),
        ("input_cast.out", [1, 3, h, d, 1]),
        ("window.out", [1, 3, h, d, w]),
        ("product.out", [1, 3, h, d, w]),
        ("sum.out", [1, 3, h, d]),
        ("sigmoid.out", [1, 3, h, d]),
        ("silu.out", [1, 3, h, d]),
        ("history_shift.out", [1, 3, h, d, w - 1]),
        ("weight", [3, h, d, w]),
    ):
        tensor = tensors.get(conv + "." + suffix)
        if (
            tensor is None
            or tensor.shape.value != shape
            or tensor.producer != (None if suffix == "weight" else tensor.id.removesuffix(".out"))
            or tensor.storage_id not in storages
        ):
            raise ValueError("KDA convolution tensor shape/producer differs from audit target")
    weight = tensors[conv + ".weight"]
    if weight.role != "weight" or storages[weight.storage_id].category != "weight":
        raise ValueError("KDA convolution weight category differs from audit target")
    expected_inputs = {
        conv + ".qkv_stack": {attn + f".{channel}_proj.out" for channel in "qkv"},
        conv + ".input_cast": {conv + ".qkv_stack.out"},
        conv + ".window": {
            attn + ".conv_history.before",
            conv + ".input_cast.out",
            phase + ".metadata.addressing.out",
        },
        conv + ".product": {conv + ".window.out", weight.id},
        conv + ".sum": {conv + ".product.out"},
        conv + ".sigmoid": {conv + ".sum.out"},
        conv + ".silu": {conv + ".sum.out", conv + ".sigmoid.out"},
        conv + ".history_shift": {conv + ".window.out"},
        attn + ".conv_history_write": {conv + ".history_shift.out"},
    }
    if any(inputs.get(node_id) != expected for node_id, expected in expected_inputs.items()):
        raise ValueError("KDA convolution input wiring differs from audit target")
    before_id, after_id = attn + ".conv_history.before", attn + ".conv_history_write.out"
    sid, write_id = attn + ".conv_history.storage", attn + ".conv_history_write"
    before, after, write = tensors.get(before_id), tensors.get(after_id), nodes.get(write_id)
    if (
        before is None
        or after is None
        or before.shape.value != [1, 3, h, d, w - 1]
        or after.shape.value != before.shape.value
        or before.role != "state_input"
        or after.role != "state_output"
        or before.storage_id != sid
        or after.storage_id != sid
        or sid not in storages
        or storages[sid].category != "persistent_state"
        or refs.get(sid) != {before_id, after_id}
        or before.producer is not None
        or before.consumers != [conv + ".window"]
        or after.producer != write_id
        or after.consumers
        or write is None
        or write.kind != "operator"
        or write.operator != "state_write"
        or write.parent_id != attn
        or write_id not in tensors[conv + ".history_shift.out"].consumers
        or any(
            t.storage_dtype.value != "BF16" or t.stored_shape.value != [w - 1, 3 * h * d]
            for t in (before, after)
        )
    ):
        raise ValueError("KDA convolution state format/shape/alias differs from selected baseline")
    return {
        "input_cast_tensor": conv + ".input_cast.out",
        "output_logical_tensor": conv + ".silu.out",
        "weight_tensor": weight.id,
        "state_tensor_ids": [before_id, after_id],
        "state_storage_id": sid,
        "state_write_node": write_id,
        "mapping_note": "对应逻辑 ID 仅作核对，不把逻辑 activation storage 当成已核验运行时分配",
    }


def audit_kimi3_convolution(
    artifact: Artifact,
    *,
    sources_root: Path = Path("sources"),
    manifest_path: Path = DEFAULT_MANIFEST,
    profile_path: Path = DEFAULT_PROFILE,
) -> dict[str, Any]:
    """Verify pinned evidence and selected C5 input; return a separate, deterministic report."""
    if artifact.purpose != "model_analysis" or artifact.scenario.analysis_plan != KDA_ANALYSIS_PLAN:
        raise ValueError("convolution audit requires the explicit KDA product plan")
    profile = load_runtime_baseline(profile_path)
    _check_scenario(artifact.scenario, sources_root, runtime_profile=profile)
    sources = load_kimi3_sources(sources_root, manifest_path)
    sources.snapshot.code_sources[0].files.extend(
        load_kimi3_runtime_baseline_evidence(sources_root, manifest_path)
    )
    if artifact.snapshot != sources.snapshot:
        raise ValueError("convolution audit requires the current fixed model/source inventory")
    config = sources.text_config
    kinds = _layer_kinds(config)
    linear = config["linear_attn_config"]
    h, d, w = linear["num_heads"], linear["head_dim"], linear["short_conv_kernel_size"]
    convolution_boundary(h, d, w)  # Fail unsupported dimensions even before visiting layers.
    phases = [n.id for n in artifact.ir.nodes if n.kind == "phase"]
    if phases != [artifact.scenario.id + ".decode"]:
        raise ValueError("convolution audit requires one matching Decode phase")
    nodes = {n.id: n for n in artifact.ir.nodes}
    tensors = {t.id: t for t in artifact.ir.tensors}
    storages = {s.id: s for s in artifact.ir.storages}
    if (len(nodes), len(tensors), len(storages)) != (
        len(artifact.ir.nodes),
        len(artifact.ir.tensors),
        len(artifact.ir.storages),
    ):
        raise ValueError("duplicate IR IDs in convolution audit input")
    refs: dict[str, set[str]] = {}
    inputs: dict[str, set[str]] = {}
    for t in artifact.ir.tensors:
        refs.setdefault(t.storage_id, set()).add(t.id)
        for consumer in t.consumers:
            inputs.setdefault(consumer, set()).add(t.id)
    files = {f.path: f for f in sources.snapshot.code_sources[0].files}

    def evidence(path: str, first: int, last: int, statement: str) -> dict[str, Any]:
        return {
            "source_file": files[path].model_dump(mode="json"),
            "lines": [first, last],
            "statement": statement,
        }

    boundaries: list[dict[str, Any]] = []
    for i, (kind, _) in enumerate(kinds):
        if kind != "KDA":
            continue
        attn = phases[0] + f".layer.{i:03d}.attention"
        ids = _check_targets(attn, h, d, w, nodes, tensors, storages, refs, inputs)
        headers: list[dict[str, Any]] = []
        for part in "qkv":
            name = f"language_model.model.layers.{i}.self_attn.{part}_conv1d.weight"
            entry = sources.checkpoint.entries.get(name) if sources.checkpoint else None
            if entry is not None and (entry.dtype != "F32" or entry.shape != (h * d, 1, w)):
                raise ValueError("KDA convolution parameter header differs from approved binding")
            headers.append(
                {
                    "checkpoint_name": name,
                    "verified": entry is not None,
                    "shape": list(entry.shape) if entry else None,
                    "dtype": entry.dtype if entry else None,
                    "source_file": (
                        sources.checkpoint.files[entry.header].model_dump(mode="json")
                        if entry and sources.checkpoint
                        else None
                    ),
                }
            )
        boundary = convolution_boundary(
            h, d, w, weight_verified=all(x["verified"] for x in headers)
        )
        boundary.update(
            node_id=attn + ".convolution",
            layer_index=i,
            status="conditional",
            selection_scope="developer_audit_only",
            applied_to_product_metrics=False,
            related_ir=ids,
            checkpoint_parameters=headers,
            evidence_keys=["caller", "parameter", "wrapper", "kernel"],
        )
        boundaries.append(boundary)
    reads = [a for b in boundaries for a in b["reads"]]
    writes = [a for b in boundaries for a in b["writes"]]
    return {
        "purpose": "developer_kda_convolution_audit",
        "report_version": "m2c6-convolution-audit-1",
        "access_unit": "B per single-request Decode token",
        "formula_ref": SPEC,
        "profile": profile.as_dict(),
        "profile_sha256": profile.sha256,
        "product_metrics_modified": False,
        "complete_runtime_analysis": False,
        "input_scenario_unchanged": artifact.scenario.model_dump(mode="json"),
        "input_snapshot": sources.snapshot.model_dump(mode="json"),
        "evidence": {
            "caller": evidence(
                RUNTIME_KDA, 1490, 1535, "普通 Decode：预分配 packed_conv_out，再调用卷积"
            ),
            "parameter": evidence(
                RUNTIME_KDA, 670, 691, "无 bias 的 FP32 卷积基础权重；核对三个头部"
            ),
            "wrapper": evidence(RUNTIME_CONV, 1176, 1295, "输入转状态 dtype，out 保留原输入 dtype"),
            "kernel": evidence(
                RUNTIME_CONV, 815, 1118, "非 varlen/非投机，读取历史并原地写回，SiLU 后写 out"
            ),
        },
        "materialization": {
            "input_conversion": {
                "condition": "原投影 dtype 不同于 conv_state BF16 时才需要 dtype 转换",
                "allocated": None,
                "logical_read_bytes": None,
                "logical_write_bytes": None,
                "scope": "位于本 kernel 边界之外；未证明无转换，不默认零流量",
                "evidence_keys": ["wrapper"],
            },
            "packed_output": {
                "allocated": True,
                "storage_dtype": None,
                "storage_dtype_relation": "same_as_original_projection",
                "payload_bytes": None,
                "reason": OUTPUT_UNKNOWN,
                "evidence_keys": ["caller", "wrapper"],
            },
            "state_update": {
                "in_place": True,
                "additional_state_allocation": False,
                "scope": "同一活动 slot 的前后状态；不重新计容量，不代表完整池已知",
                "evidence_keys": ["kernel"],
            },
            "internal_steps": {
                "independent_buffers": False,
                "scope": "只指本 kernel 内 window/product/sum/sigmoid/silu/history_shift；"
                "非整个 KDA",
                "evidence_keys": ["kernel"],
            },
        },
        "convolution_boundaries": boundaries,
        "summary": {
            "kda_layers": len(boundaries),
            "convolution_read": _total(reads),
            "convolution_write": _total(writes),
            "conv_weight_read_known_bytes": sum(
                a["bytes"] for a in reads if a["buffer"] == "conv_weight" and a["bytes"] is not None
            ),
            "non_weight_read_known_bytes": sum(
                a["bytes"] for a in reads if a["buffer"] != "conv_weight" and a["bytes"] is not None
            ),
            "allocated_state_pool_bytes": None,
            "temporary_peak_bytes": None,
            "aggregation_warning": "卷积权重读取已在产品参数计划中；本审计不可直接叠加到产品小计",
        },
        "open_technical_questions": {
            "projection_output_dtype": OUTPUT_UNKNOWN,
            "state_index_dtype": INDEX_UNKNOWN,
            "input_conversion": "物化与转换流量需投影生产端精度证据；不从 model_dtype 一概推定",
            "pool_and_lifetimes": "完整状态池、其他 workspace 和临时峰值未核验",
            "product_integration": "需区域唯一归属、旧权重读取替换与新报告核验；本批只读审计",
        },
    }
