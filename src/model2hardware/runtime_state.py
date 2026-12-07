"""RI state/copy rules, applied only after explicit profile and source validation.

This is not an Artifact migration or an access plan. Capacity is recomputed from
the verified config, never taken from an existing capacity or the C4 report.
"""

from math import prod
from typing import Any

from model2hardware.contracts import Evidence, KnownText, Metric, Shape, SourceFile, WorkloadIR
from model2hardware.runtime_profile import APPROVED_SETTINGS, INTEGRATION_SPEC, RuntimeBaseline
from model2hardware.snapshots import RUNTIME_KDA, RUNTIME_STATES

FORMULA_VERSION = "m2-resource-2-kda-baseline"
STATE_SCOPE = "小计含一个活动请求的状态有效数据；完整池容量仍未知，不含临时峰值。"
POOL_UNKNOWN = "仅核验一个活动请求的有效状态数据；完整池槽数、保留槽和分配开销尚未核验。"
STATE_FORMULA = INTEGRATION_SPEC + "#kda-状态与容量范围"


def apply_kda_state_capacity(
    ir: WorkloadIR,
    config: dict[str, Any],
    profile: RuntimeBaseline,
    runtime_files: list[SourceFile],
    resident_extras: dict[str, set[str]],
) -> dict[str, str]:
    """Validate every target before mutating; return per-storage rollup scope notes."""
    settings = dict(profile.settings)
    if (
        len(settings) != len(profile.settings)
        or set(settings) != set(APPROVED_SETTINGS)
        or any(
            type(settings[key]) is not type(value) or settings[key] != value
            for key, value in APPROVED_SETTINGS.items()
        )
    ):
        raise ValueError("KDA state rules require the approved explicit profile")
    linear = config["linear_attn_config"]
    h, d, w = linear["num_heads"], linear["head_dim"], linear["short_conv_kernel_size"]
    count, layers = config["num_hidden_layers"], linear["kda_layers"]
    if (
        any(type(x) is not int or x <= 0 for x in (h, d, w, count))
        or w < 2
        or not layers
        or any(type(x) is not int or not 1 <= x <= count for x in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ValueError("unsupported KDA state dimensions/layers")
    files = {f.path: f for f in runtime_files}
    if len(files) != len(runtime_files) or not {RUNTIME_KDA, RUNTIME_STATES} <= files.keys():
        raise ValueError("KDA capacity rules require verified runtime sources")
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    storages = {s.id: s for s in ir.storages}
    phases = [n.id for n in ir.nodes if n.kind == "phase"]
    if len(phases) != 1:
        raise ValueError("KDA capacity rules require one Decode phase")
    refs: dict[str, set[str]] = {sid: set() for sid in storages}
    for tensor in ir.tensors:
        refs[tensor.storage_id].add(tensor.id)
    owners: dict[str, set[str]] = {}
    for owner, ids in resident_extras.items():
        for sid in ids:
            owners.setdefault(sid, set()).add(owner)

    states: list[tuple[str, str, str, list[int], str, int, str]] = []
    copies: list[tuple[str, str]] = []
    for index in sorted(layers):
        layer = phases[0] + f".layer.{index - 1:03d}"
        attn = layer + ".attention"
        if (
            layer not in nodes
            or nodes[layer].kind != "layer_group"
            or nodes[layer].layer_indices != [index - 1]
            or attn not in nodes
            or nodes[attn].kind != "module"
            or nodes[attn].parent_id != layer
        ):
            raise ValueError("missing or invalid KDA module for capacity rule")
        for name, logical, stored, dtype, width, reader, writer_input in (
            (
                "conv_history",
                [1, 3, h, d, w - 1],
                [w - 1, 3 * h * d],
                "BF16",
                2,
                "convolution.window",
                "convolution.history_shift.out",
            ),
            (
                "recurrent",
                [1, h, d, d],
                [h, d, d],
                "FP32",
                4,
                "recurrence.state_float",
                "recurrence.update.out",
            ),
        ):
            before_id, after_id = attn + f".{name}.before", attn + f".{name}_write.out"
            before, after = tensors.get(before_id), tensors.get(after_id)
            sid, write_id = attn + f".{name}.storage", attn + f".{name}_write"
            write = nodes.get(write_id)
            value = tensors.get(attn + "." + writer_input)
            if (
                before is None
                or after is None
                or sid not in storages
                or before.shape.value != logical
                or after.shape.value != logical
                or before.role != "state_input"
                or after.role != "state_output"
                or before.storage_id != sid
                or after.storage_id != sid
                or storages[sid].category != "persistent_state"
                or refs[sid] != {before_id, after_id}
                or before.producer is not None
                or before.consumers != [attn + "." + reader]
                or after.producer != write_id
                or after.consumers
                or write is None
                or write.operator != "state_write"
                or write.parent_id != attn
                or value is None
                or value.shape.value != logical
                or write_id not in value.consumers
            ):
                raise ValueError("KDA state shape/alias/ownership differs from verified rule")
            if any(
                t.storage_dtype.value not in (None, dtype)
                or t.stored_shape.value not in (None, stored)
                for t in (before, after)
            ):
                raise ValueError("KDA state format conflicts with explicit profile")
            states.append((attn, before_id, after_id, stored, dtype, prod(stored) * width, sid))
        for module in ("convolution", "output_norm"):
            owner = attn + "." + module
            sid = owner + ".runtime.decode_weight"
            if (
                owner not in nodes
                or nodes[owner].kind != "module"
                or nodes[owner].parent_id != attn
                or sid not in storages
                or storages[sid].category != "weight"
                or refs[sid]
                or owners.get(sid) != {owner}
            ):
                raise ValueError("KDA optional copy ownership differs from verified rule")
            if module == "convolution" and (
                owner + ".input_cast" not in nodes
                or nodes[owner + ".input_cast"].operator != "cast"
            ):
                raise ValueError("missing KDA convolution input cast")
            copies.append((owner, sid))

    def evidence(path: str, explanation: str) -> Evidence:
        source = files[path]
        return Evidence(
            status="conditional",
            reference=source.url,
            explanation=explanation,
            assumptions=[
                "显式固定 profile；B=1、TP=1、单步非投机 Decode、有效正状态槽。",
                f"profile SHA-256={profile.sha256}",
                f"固定来源 {source.path} SHA-256={source.sha256}；摘要见 snapshot.code_sources。",
            ],
        )

    def clarify_node(node_id: str, old_text: str, new_text: str) -> None:
        node = nodes[node_id]
        if node.label == old_text:
            node.label = new_text
        for item in node.evidence:
            if item.explanation == old_text:
                item.explanation = new_text

    for attn, before_id, after_id, stored, dtype, payload, sid in states:
        axes = "SD=[W-1,3HD]" if dtype == "BF16" else "H/V/K=[H,D,D]"
        proof = evidence(
            RUNTIME_STATES,
            f"{axes}，{dtype}；stored_shape 仅为一个活动 slot 视图，不是 backing pool shape。"
            f"有效 payload={payload} B；before/after 共用同一 storage，只计一次。{STATE_SCOPE}",
        )
        for tid in (before_id, after_id):
            tensor = tensors[tid]
            tensor.stored_shape = Shape(value=stored.copy(), reason=None)
            tensor.storage_dtype = KnownText(value=dtype, reason=None)
            for old in tensor.evidence:
                if old.explanation == "逻辑维度来自配置/调用边界；物理格式仍待核验。":
                    old.explanation = (
                        "逻辑维度来自配置/调用边界；活动 slot 存储格式见运行时证据，完整池未知。"
                    )
            if proof not in tensor.evidence:
                tensor.evidence.append(proof.model_copy(deep=True))
        if proof not in nodes[attn].evidence:
            nodes[attn].evidence.append(proof.model_copy(deep=True))
        writer_id = after_id.removesuffix(".out")
        clarify_node(
            writer_id,
            "写回跨步状态；物理存储格式待核验",
            "写回跨步状态；活动 slot 存储格式已核验，完整池未知",
        )
        if proof not in nodes[writer_id].evidence:
            nodes[writer_id].evidence.append(proof.model_copy(deep=True))
        storages[sid].capacity = Metric(
            value=None,
            unit="B",
            status="incomplete",
            reason=POOL_UNKNOWN,
            known_subtotal=payload,
            formula_ref=STATE_FORMULA,
            evidence=proof,
        )
    for owner, sid in copies:
        proof = evidence(
            RUNTIME_KDA,
            "kda_decode_backend != triton OR kda_spec_decode_backend == flashinfer 为 false"
            "（triton/native）；不分配该额外副本。基础权重仍保留，其他 workspace 未核验。",
        )
        storages[sid].capacity = Metric(
            value=0,
            unit="B",
            status="known",
            reason=None,
            known_subtotal=None,
            formula_ref=INTEGRATION_SPEC + "#两类可选副本",
            evidence=proof,
        )
        if proof not in nodes[owner].evidence:
            nodes[owner].evidence.append(proof.model_copy(deep=True))
        if owner.endswith(".convolution"):
            clarify_node(
                owner + ".input_cast",
                "当前投影转 conv_state dtype；该格式待场景核验，不能默认 BF16",
                "当前投影转 conv_state dtype；基线选择 BF16，实际物化仍待核验",
            )
    return {state[-1]: STATE_SCOPE for state in states}
