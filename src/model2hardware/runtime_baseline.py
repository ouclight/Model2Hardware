"""Accepted runtime choices and read-only KDA audits, not a product contract.

This deliberately does not change Scenario, build-kimi3, or existing IR metrics.
The shared profile loader also serves explicit product plans; this audit stays read-only.
"""

from math import prod
from pathlib import Path
from typing import Any

from model2hardware.contracts import Artifact
from model2hardware.kimi3 import _check_scenario, _layer_kinds
from model2hardware.runtime_layout import kda_recurrence_boundary
from model2hardware.runtime_profile import APPROVED_SETTINGS as APPROVED_SETTINGS
from model2hardware.runtime_profile import DEFAULT_PROFILE as DEFAULT_PROFILE
from model2hardware.runtime_profile import PROFILE_ID as PROFILE_ID
from model2hardware.runtime_profile import RuntimeBaseline as RuntimeBaseline
from model2hardware.runtime_profile import load_runtime_baseline as load_runtime_baseline
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    RUNTIME_KDA,
    RUNTIME_RECURRENCE,
    RUNTIME_STATES,
    load_kimi3_runtime_baseline_evidence,
    load_kimi3_sources,
)

SPEC = "docs/M2_RUNTIME_BASELINE_SPEC.md"


def _total(accesses: list[dict[str, Any]]) -> dict[str, Any]:
    known = sum(a["bytes"] for a in accesses if a["bytes"] is not None)
    missing = list(dict.fromkeys(a["buffer"] for a in accesses if a["bytes"] is None))
    return {
        "value": None if missing else known,
        "known_subtotal": known,
        "unknown_buffers": missing,
    }


def audit_kimi3_baseline(
    artifact: Artifact,
    *,
    sources_root: Path = Path("sources"),
    manifest_path: Path = DEFAULT_MANIFEST,
    profile_path: Path = DEFAULT_PROFILE,
) -> dict[str, Any]:
    """Read-only audit: recheck evidence/scenario and bind finite payloads to existing IDs."""
    profile = load_runtime_baseline(profile_path)
    if profile.is_conv:
        raise ValueError("C4 audit requires the original KDA baseline")
    sources = load_kimi3_sources(sources_root, manifest_path)
    additional = load_kimi3_runtime_baseline_evidence(sources_root, manifest_path)
    if artifact.purpose != "model_analysis" or artifact.snapshot != sources.snapshot:
        raise ValueError("baseline audit requires the current fixed model/source inventory")
    _check_scenario(artifact.scenario, sources_root)
    config = sources.text_config
    kinds = _layer_kinds(config)
    linear = config["linear_attn_config"]
    h, d, w = linear["num_heads"], linear["head_dim"], linear["short_conv_kernel_size"]
    if any(type(x) is not int or x <= 0 for x in (h, d, w)) or w < 2:
        raise ValueError("unsupported KDA state dimensions")
    phases = [n.id for n in artifact.ir.nodes if n.kind == "phase"]
    if phases != [artifact.scenario.id + ".decode"]:
        raise ValueError("baseline audit requires one matching Decode phase")
    nodes = {n.id: n for n in artifact.ir.nodes}
    tensors = {t.id: t for t in artifact.ir.tensors}
    storages = {s.id: s for s in artifact.ir.storages}
    files = [*sources.snapshot.code_sources[0].files, *additional]
    urls = {f.path: f.url for f in files}
    states: list[dict[str, Any]] = []
    copies: list[dict[str, Any]] = []
    boundaries: list[dict[str, Any]] = []
    state_storages: set[str] = set()
    for i, (kind, _) in enumerate(kinds):
        if kind != "KDA":
            continue
        attn = phases[0] + f".layer.{i:03d}.attention"
        if attn not in nodes or attn + ".recurrence" not in nodes:
            raise ValueError("missing KDA module in baseline input")
        for name, logical, stored, dtype, width, formula in (
            ("conv_history", [1, 3, h, d, w - 1], [w - 1, 3 * h * d], "BF16", 2, "3*H*D*(W-1)*2"),
            ("recurrent", [1, h, d, d], [h, d, d], "FP32", 4, "H*D*D*4"),
        ):
            before = tensors.get(attn + f".{name}.before")
            after = tensors.get(attn + f".{name}_write.out")
            if (
                before is None
                or after is None
                or before.shape.value != logical
                or after.shape.value != logical
                or before.role != "state_input"
                or after.role != "state_output"
                or before.storage_id != after.storage_id
            ):
                raise ValueError("KDA state shape/alias differs from baseline")
            storage = storages[before.storage_id]
            if storage.category != "persistent_state" or storage.id in state_storages:
                raise ValueError("KDA state storage category/ownership differs from baseline")
            state_storages.add(storage.id)
            states.append(
                {
                    "node_id": attn,
                    "state": name,
                    "tensor_ids": [before.id, after.id],
                    "storage_id": storage.id,
                    "logical_shape": logical,
                    "per_active_slot_shape": stored,
                    "storage_dtype": dtype,
                    "active_payload_bytes": prod(stored) * width,
                    "formula": formula,
                    "formula_ref": SPEC + "#核算口径",
                    "source": urls[RUNTIME_STATES],
                    "status": "conditional",
                    "scope": "一个活动请求的有效状态；步前/步后同一 storage 只计一次",
                    "allocated_pool_bytes": None,
                    "pool_unknown_reason": "Q03: null slot、池槽数、分配粒度及 padding 未核验",
                }
            )
        for module, buffer in (
            ("convolution", "decode_conv1d_weight"),
            ("output_norm", "decode_norm_weight"),
        ):
            legacy_storage_id = attn + f".{module}.runtime.decode_weight"
            if attn + "." + module not in nodes or legacy_storage_id not in storages:
                raise ValueError("missing C3 conditional copy target in baseline input")
            copies.append(
                {
                    "node_id": attn + "." + module,
                    "buffer": buffer,
                    "legacy_storage_id": legacy_storage_id,
                    "allocated": False,
                    "payload_bytes": 0,
                    "status": "conditional",
                    "condition": (
                        "kda_decode_backend != triton OR kda_spec_decode_backend == flashinfer"
                    ),
                    "condition_value": False,
                    "source": urls[RUNTIME_KDA],
                    "scope": "只关闭指定的额外副本；原权重、其他 workspace 与旧 IR 不变",
                }
            )
        boundary = kda_recurrence_boundary(h, d, state_bytes=4)
        boundary.update(
            {
                "node_id": attn + ".recurrence",
                "selected": True,
                "selection_scope": "developer_audit_only",
                "applied_to_product_metrics": False,
                "source": urls[RUNTIME_RECURRENCE],
                "status": "conditional",
                "formula_ref": "docs/M1_ANALYSIS_SPEC.md#4-已采纳的单位与公式口径",
            }
        )
        # Recheck the two parameter headers; never trust editable artifact capacity values.
        for access in boundary["reads"]:
            if access["buffer"] not in ("A_log", "dt_bias"):
                continue
            name = access["buffer"]
            ck = f"language_model.model.layers.{i}.self_attn.{name}"
            entry = sources.checkpoint.entries.get(ck) if sources.checkpoint else None
            if entry is None:
                access.update(bytes=None, reason="所需 checkpoint 参数头部缺失；不补造参数容量")
            elif (
                entry.dtype != "F32"
                or len(entry.shape) != 1
                or (entry.shape[0] < h if name == "A_log" else entry.shape[0] != h * d)
            ):
                raise ValueError("KDA parameter header differs from approved binding")
            access["checkpoint_name"] = ck
            access["source"] = urls[RUNTIME_KDA]
        for access in [*boundary["reads"], *boundary["writes"]]:
            if access["bytes"] is None and access["reason"] == "runtime dtype 未指定":
                access["reason"] = (
                    "普通 Decode index 生产端的存储宽度尚未核验；to(int64) 不是存储证据"
                    if access["buffer"] == "state_index"
                    else "R03 是通用 dtype 条件；"
                    "Q05 投影/卷积输出及 gate/beta 的实际格式尚待逐项核验"
                )
        boundary["read_total"] = _total(boundary["reads"])
        boundary["write_total"] = _total(boundary["writes"])
        boundaries.append(boundary)
    reads = [a for b in boundaries for a in b["reads"]]
    writes = [a for b in boundaries for a in b["writes"]]
    return {
        "purpose": "developer_runtime_baseline_audit",
        "report_version": "m2c4-audit-1",
        "profile": profile.as_dict(),
        "profile_sha256": profile.sha256,
        "accepted_decisions": [f"R{i:02d}" for i in range(1, 14)],
        "product_metrics_modified": False,
        "complete_runtime_analysis": False,
        "input_scenario_unchanged": artifact.scenario.model_dump(mode="json"),
        "input_snapshot": sources.snapshot.model_dump(mode="json"),
        "runtime_source_files": [f.model_dump(mode="json") for f in files],
        "states": states,
        "optional_copies": copies,
        "recurrence_boundaries": boundaries,
        "summary": {
            "kda_layers": len(boundaries),
            "active_state_storage_count": len(state_storages),
            "active_state_payload_bytes": sum(s["active_payload_bytes"] for s in states),
            "optional_copies_not_allocated": len(copies),
            "recurrence_read": _total(reads),
            "recurrence_write": _total(writes),
            "allocated_state_pool_bytes": None,
            "temporary_peak_bytes": None,
            "scope": "仅 KDA 状态 payload、两类可选副本和 recurrence 边界；非完整模型容量/流量",
            "aggregation_warning": "不可加到 C3 参数小计：边界已含 A_log/dt_bias，不得重复收费",
        },
        "open_technical_questions": {
            "Q01": "MLA 具体 backend、分页与 scratch 未核验",
            "Q02": "MXFP4 专家后端、重排与激活格式未核验",
            "Q03": "状态池/null slot、页大小、padding 与 index 生产端待核验",
            "Q04": "外部 Norm eps、路由极值/tie 与 logits 处理待核验",
            "Q05": "投影/gate/beta 实际格式、物化、临时生命周期与峰值待核验",
        },
    }
