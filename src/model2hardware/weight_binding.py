"""Reviewed checkpoint-to-IR mappings, separate from runtime storage formats.

Audit dictionaries are developer reports, not additions to the product contract.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Any

from model2hardware.checkpoint import INDEX, Checkpoint, WeightEntry
from model2hardware.contracts import Evidence, KnownText, Metric, Shape, WorkloadIR
from model2hardware.resource_rules import grouped_storage_bytes
from model2hardware.snapshots import RUNTIME_KDA, RUNTIME_MODEL

SPEC = "docs/M2_MODEL_ANALYSIS_SPEC.md#M2-C-第二批权重元数据与存储核验"
UNKNOWN = "checkpoint 已核验；运行时融合/padding/重排、dtype 或副本未闭合，不能由文件字节推定。"


@dataclass(frozen=True)
class Part:
    name: str
    shape: tuple[int, ...]
    dtype: str | None = None
    experts: int = 0
    narrow: bool = False

    def names(self) -> list[str]:
        return (
            [self.name.format(expert=i) for i in range(self.experts)]
            if self.experts
            else [self.name]
        )


@dataclass(frozen=True)
class Binding:
    tensor: str | None
    logical_shape: tuple[int, ...]
    parts: tuple[Part, ...]
    transform: str
    runtime_shape: tuple[int, ...] | None = None
    runtime_source: str = RUNTIME_MODEL


def weight_bindings(config: dict[str, Any], phase: str) -> list[Binding]:
    """Explicit semantic IDs, never inferred from labels or matching element counts."""
    h, v = config["hidden_size"], config["vocab_size"]
    linear = config["linear_attn_config"]
    kh, kd, width = linear["num_heads"], linear["head_dim"], linear["short_conv_kernel_size"]
    heads, q, rank = config["num_attention_heads"], config["q_lora_rank"], config["kv_lora_rank"]
    nope, extra, vd = config["qk_nope_head_dim"], config["qk_rope_head_dim"], config["v_head_dim"]
    e, latent, inter = (
        config["num_experts"],
        config["routed_expert_hidden_size"],
        config["moe_intermediate_size"],
    )
    model = "language_model.model."
    result: list[Binding] = []

    def single(
        tensor: str | None,
        name: str,
        logical: tuple[int, ...],
        stored: tuple[int, ...],
        transform: str = "identity",
        *,
        fp32: bool = False,
        source: str = RUNTIME_MODEL,
        narrow: bool = False,
    ) -> None:
        result.append(
            Binding(
                tensor,
                logical,
                (Part(name, stored, "F32" if fp32 else None, narrow=narrow),),
                transform,
                stored if fp32 else None,
                source,
            )
        )

    def projection(tensor: str, name: str, inputs: int, outputs: int) -> None:
        single(
            tensor,
            name,
            (inputs, outputs),
            (outputs, inputs),
            "checkpoint[out,in] → logical[in,out]",
        )

    single(phase + ".embedding.weight", model + "embed_tokens.weight", (v, h), (v, h))
    projection(phase + ".lm_head.projection.weight", "language_model.lm_head.weight", h, v)
    single(phase + ".output.final_norm.weight", model + "norm.weight", (h,), (h,))
    single(
        phase + ".final_attnres.score_norm.weight",
        model + "output_attn_res_norm.weight",
        (h,),
        (h,),
    )
    single(
        phase + ".final_attnres.score_weight",
        model + "output_attn_res_proj.weight",
        (h,),
        (1, h),
        "squeeze score row",
    )
    for i in range(config["num_hidden_layers"]):
        layer, prefix = phase + f".layer.{i:03d}", model + f"layers.{i}."
        for ir_name, checkpoint_name, norm_name in (
            ("pre_attention", "self_attention", "input_layernorm"),
            ("pre_ffn", "mlp", "post_attention_layernorm"),
        ):
            skip = i == 0 and ir_name == "pre_attention"
            single(
                None if skip else layer + f".{ir_name}.score_norm.weight",
                prefix + checkpoint_name + "_res_norm.weight",
                (h,),
                (h,),
                "unused: no historical AttnRes blocks" if skip else "identity",
            )
            single(
                None if skip else layer + f".{ir_name}.score_weight",
                prefix + checkpoint_name + "_res_proj.weight",
                (h,),
                (1, h),
                "unused: no historical AttnRes blocks" if skip else "squeeze score row",
            )
            single(
                layer + f".{ir_name}.output_norm.weight", prefix + norm_name + ".weight", (h,), (h,)
            )
        attn, ck = layer + ".attention.", prefix + "self_attn."
        if i + 1 in linear["kda_layers"]:
            for name in ("q", "k", "v", "g"):
                projection(attn + name + "_proj.weight", ck + name + "_proj.weight", h, kh * kd)
            for name, inputs, outputs in (
                ("f_a", h, kd),
                ("f_b", kd, kh * kd),
                ("b", h, kh),
                ("o", kh * kd, h),
            ):
                projection(
                    attn + name + "_proj.weight", ck + name + "_proj.weight", inputs, outputs
                )
            result.append(
                Binding(
                    attn + "convolution.weight",
                    (3, kh, kd, width),
                    tuple(
                        Part(ck + name + "_conv1d.weight", (kh * kd, 1, width))
                        for name in ("q", "k", "v")
                    ),
                    "stack Q/K/V channels; runtime may retain extra decode copy",
                    runtime_shape=(3 * kh * kd, 1, width),
                    runtime_source=RUNTIME_KDA,
                )
            )
            single(attn + "output_norm.weight", ck + "o_norm.weight", (kd,), (kd,))
            single(
                attn + "recurrence.dt_bias",
                ck + "dt_bias",
                (kh, kd),
                (kh * kd,),
                "view flat bias as heads × dim",
                fp32=True,
                source=RUNTIME_KDA,
            )
            single(
                attn + "recurrence.A_log",
                ck + "A_log",
                (kh,),
                (kh,),
                "narrow checkpoint head axis to configured heads",
                fp32=True,
                source=RUNTIME_KDA,
                narrow=True,
            )
        else:
            for name, ckname, inputs, outputs in (
                ("q_a_proj", "q_a_proj", h, q),
                ("q_b_proj", "q_b_proj", q, heads * (nope + extra)),
                ("kv_a_proj", "kv_a_proj_with_mqa", h, rank + extra),
                ("g_proj", "g_proj", h, heads * vd),
                ("o_proj", "o_proj", heads * vd, h),
            ):
                projection(attn + name + ".weight", ck + ckname + ".weight", inputs, outputs)
            for name, ckname, dim in (
                ("q_norm", "q_a_layernorm", q),
                ("kv_norm", "kv_a_layernorm", rank),
            ):
                single(attn + name + ".weight", ck + ckname + ".weight", (dim,), (dim,))
            single(
                attn + "kv_b_weight",
                ck + "kv_b_proj.weight",
                (rank, heads, nope + vd),
                (heads * (nope + vd), rank),
                "transpose/reshape; W_UK/W_UV share logical kv_b; physical copies unknown",
            )
        ffn = layer + ".ffn."
        moe = i >= config["first_k_dense_replace"] and i % config["moe_layer_freq"] == 0
        if moe:
            ck = prefix + "block_sparse_moe."
            projection(ffn + "router.projection.weight", ck + "gate.weight", h, e)
            single(
                ffn + "router.correction_bias",
                ck + "gate.e_score_correction_bias",
                (e,),
                (e,),
                fp32=True,
            )
            projection(
                ffn + "routed_down_proj.weight", ck + "routed_expert_down_proj.weight", h, latent
            )
            projection(
                ffn + "routed_up_proj.weight", ck + "routed_expert_up_proj.weight", latent, h
            )
            single(
                ffn + "routed_norm.weight", ck + "routed_expert_norm.weight", (latent,), (latent,)
            )
            for name, wn, rows, cols in (
                ("gate", "w1", inter, latent),
                ("up", "w3", inter, latent),
                ("down", "w2", latent, inter),
            ):
                name_prefix = ck + "experts.{expert}." + wn
                result.append(
                    Binding(
                        ffn + "selected_experts." + name + "_bank",
                        (e, cols, rows),
                        (
                            Part(name_prefix + ".weight_packed", (rows, cols // 2), "U8", e),
                            Part(name_prefix + ".weight_scale", (rows, cols // 32), "U8", e),
                        ),
                        "all experts: 4-bit values + 8-bit scale per 32; transpose each matrix; "
                        "not selected top-k bytes",
                    )
                )
            ck, ffn, inner = (
                ck + "shared_experts.",
                ffn + "shared.",
                inter * config["num_shared_experts"],
            )
        else:
            ck, inner = prefix + "mlp.", config["intermediate_size"]
        for name, inputs, outputs in (("gate", h, inner), ("up", h, inner), ("down", inner, h)):
            projection(ffn + name + "_proj.weight", ck + name + "_proj.weight", inputs, outputs)
    return result


def _validate_entry(entry: WeightEntry, part: Part) -> None:
    valid_shape = (
        (len(entry.shape) == 1 and entry.shape[0] >= part.shape[0])
        if part.narrow
        else entry.shape == part.shape
    )
    if not valid_shape or (part.dtype is not None and entry.dtype != part.dtype):
        raise ValueError(f"checkpoint binding shape/dtype mismatch: {entry.name}")
    if part.dtype is None and entry.dtype not in {"BF16", "F16", "F32"}:
        raise ValueError(f"unsupported nonexpert checkpoint format: {entry.name}")


def bind_checkpoint(
    ir: WorkloadIR, config: dict[str, Any], checkpoint: Checkpoint, runtime_urls: dict[str, str]
) -> dict[str, Any]:
    phases = [node for node in ir.nodes if node.kind == "phase"]
    if len(phases) != 1:
        raise ValueError("weight binding requires a single Decode phase")
    tensors, storages = {t.id: t for t in ir.tensors}, {s.id: s for s in ir.storages}
    bindings = weight_bindings(config, phases[0].id)
    claimed: set[str] = set()
    bound_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    for binding in bindings:
        tensor = tensors.get(binding.tensor) if binding.tensor is not None else None
        if binding.tensor is not None and (
            tensor is None
            or tensor.role != "weight"
            or tuple(tensor.shape.value or []) != binding.logical_shape
        ):
            raise ValueError(f"IR weight shape/role mismatch: {binding.tensor}")
        members: list[WeightEntry] = []
        missing: list[str] = []
        parts: list[dict[str, Any]] = []
        for part in binding.parts:
            part_members = []
            for name in part.names():
                if name in claimed:
                    raise ValueError("checkpoint weight mapped more than once")
                claimed.add(name)
                entry = checkpoint.entries.get(name)
                if entry is None:
                    missing.append(name)
                    continue
                _validate_entry(entry, part)
                part_members.append(entry)
            members.extend(part_members)
            formats = sorted({(entry.shape, entry.dtype, entry.nbytes) for entry in part_members})
            parts.append(
                {
                    "name_template": part.name,
                    "expert_count": part.experts,
                    "observed_count": len(part_members),
                    "formats": [
                        {"shape": list(s), "dtype": d, "bytes_per_tensor": n} for s, d, n in formats
                    ],
                }
            )
        if binding.parts[0].experts and not missing:
            e, cols, rows_ = binding.logical_shape
            expected = e * grouped_storage_bytes(
                [rows_, cols], value_bits=4, group_elements=32, scale_bits=8
            )
            if sum(entry.nbytes for entry in members) != expected:
                raise ValueError("expert packed/scale byte formula mismatch")
            quant = config.get("quantization_config", {})
            groups = list(quant.get("config_groups", {}).values())
            expected_weights = {
                "num_bits": 4,
                "group_size": 32,
                "scale_dtype": "torch.uint8",
                "strategy": "group",
                "symmetric": True,
                "type": "float",
            }
            if (
                quant.get("format") != "mxfp4-pack-quantized"
                or len(groups) != 1
                or any(
                    groups[0].get("weights", {}).get(k) != v for k, v in expected_weights.items()
                )
            ):
                raise ValueError("unsupported expert checkpoint quantization config")
        headers = sorted({entry.header for entry in members})
        total = sum(entry.nbytes for entry in members)
        row = {
            "tensor_id": binding.tensor,
            "logical_shape": list(binding.logical_shape),
            "status": "missing_checkpoint"
            if missing
            else "unused_in_decode"
            if tensor is None
            else "mapped",
            "transform": binding.transform,
            "parts": parts,
            "checkpoint_bytes": None if missing else total,
            "checkpoint_known_bytes": total,
            "missing_names": missing,
            "header_paths": headers,
            "runtime_capacity_bytes": None,
            "runtime_reason": UNKNOWN,
        }
        rows.append(row)
        if tensor is None:
            continue
        if tensor.id in bound_ids:
            raise ValueError("IR weight mapped more than once")
        bound_ids.add(tensor.id)
        source = checkpoint.files[headers[0] if headers else INDEX]
        evidence = Evidence(
            status="unknown" if missing else "fact",
            reference=source.url,
            explanation=f"Checkpoint mapping: {parts}; "
            f"payload_bytes={'unknown' if missing else total}; "
            f"transform={binding.transform}; header_paths={headers}. "
            + (f"Missing names: {missing}. " if missing else "")
            + "哈希见 snapshot.files；仅头部元数据，不是 runtime 存储格式或实际读取量。",
            assumptions=[],
        )
        if evidence not in tensor.evidence:
            tensor.evidence.append(evidence)
        storage = storages[tensor.storage_id]
        reason = "权重元数据缺失，见 Tensor evidence。" if missing else UNKNOWN
        storage.capacity = Metric(
            value=None,
            unit="B",
            status="unknown",
            reason=reason,
            known_subtotal=None,
            formula_ref=None,
            evidence=evidence,
        )
        tensor.stored_shape = Shape(value=None, reason=reason)
        tensor.storage_dtype = KnownText(value=None, reason=reason)
        if not missing and binding.runtime_shape is not None:
            runtime_evidence = Evidence(
                status="conditional",
                reference=runtime_urls[binding.runtime_source],
                explanation="显式 FP32 参数分配与加载；按未分片参数 payload 计容量，"
                "非 checkpoint 字节复制。",
                assumptions=[
                    "固定 NVIDIA vLLM 路径，未分片逻辑参数一份；"
                    "不含分布式复制、额外缓存和分配器开销。"
                ],
            )
            tensor.stored_shape = Shape(value=list(binding.runtime_shape), reason=None)
            tensor.storage_dtype = KnownText(value="FP32", reason=None)
            if runtime_evidence not in tensor.evidence:
                tensor.evidence.append(runtime_evidence)
            nbytes = 4
            for dim in binding.runtime_shape:
                nbytes *= dim
            storage.capacity = Metric(
                value=nbytes,
                unit="B",
                status="known",
                reason=None,
                known_subtotal=None,
                formula_ref=SPEC + "/F-C-RUNTIME-WEIGHT-1",
                evidence=runtime_evidence,
            )
            row["runtime_capacity_bytes"] = nbytes
            row["runtime_reason"] = None
    text_names = {name for name in checkpoint.entries if name.startswith("language_model.")}
    unmatched = sorted(text_names - claimed)
    outside = sorted(set(checkpoint.entries) - text_names)
    unbound = sorted(t.id for t in ir.tensors if t.role == "weight" and t.id not in bound_ids)
    by_dtype: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    for name in sorted(text_names):
        entry = checkpoint.entries[name]
        by_dtype[entry.dtype] += entry.nbytes
        category = (
            (
                "expert_packed"
                if name.endswith(".weight_packed")
                else "expert_scale"
                if name.endswith(".weight_scale")
                else "unrecognized_expert"
            )
            if ".block_sparse_moe.experts." in name
            else "nonexpert"
        )
        by_category[category] += entry.nbytes
    for tensor_id in unbound:
        tensors[tensor_id].evidence.append(
            Evidence(
                status="unknown",
                reference=SPEC,
                explanation="该逻辑权重尚无 checkpoint 映射。",
                assumptions=[],
            )
        )
    summary = {
        "checkpoint_text_bytes": sum(checkpoint.entries[n].nbytes for n in text_names),
        "checkpoint_total_bytes": checkpoint.total_bytes,
        "checkpoint_out_of_scope_bytes": sum(checkpoint.entries[n].nbytes for n in outside),
        "checkpoint_text_tensor_count": len(text_names),
        "checkpoint_text_bytes_by_dtype": dict(sorted(by_dtype.items())),
        "checkpoint_text_bytes_by_category": dict(sorted(by_category.items())),
        "mapped_checkpoint_bytes": sum(
            int(row["checkpoint_known_bytes"]) for row in rows if row["tensor_id"] is not None
        ),
        "unmapped_checkpoint_bytes": sum(checkpoint.entries[n].nbytes for n in unmatched),
        "mapped_ir_weights": sum(row["status"] == "mapped" for row in rows),
        "missing_bindings": sum(row["status"] == "missing_checkpoint" for row in rows),
        "unused_checkpoint_bytes": sum(
            int(row["checkpoint_known_bytes"]) for row in rows if row["tensor_id"] is None
        ),
        "runtime_weight_known_subtotal": sum(
            int(row["runtime_capacity_bytes"] or 0) for row in rows
        ),
        "unmapped_checkpoint_names": unmatched,
        "unmapped_ir_weights": unbound,
    }
    summary_evidence = Evidence(
        status="conditional",
        reference=SPEC,
        explanation=f"Checkpoint binding audit: {summary}. "
        "未使用参数不等于不驻留；checkpoint 与运行容量分开，整体仍 partial。",
        assumptions=[
            "checkpoint 元数据对账不代表权重 payload 或完整运行时语义已核验。"
            "开发审计汇总不新增产品指标。"
        ],
    )
    if summary_evidence not in phases[0].evidence:
        phases[0].evidence.append(summary_evidence)
    return {
        "report_kind": "development_checkpoint_storage_audit",
        "product_schema_changed": False,
        "summary": summary,
        "bindings": rows,
        "out_of_scope_names": outside,
        "sources": [
            source.model_dump(mode="json") for _, source in sorted(checkpoint.files.items())
        ],
    }
