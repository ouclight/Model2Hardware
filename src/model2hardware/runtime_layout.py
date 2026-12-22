"""Pinned, static layout evidence and conservative logical boundary plans.

The report is a developer audit, not a product schema or a selected runtime backend.
No upstream code is imported. Unknown conditions must not select an implementation.
"""

from dataclasses import asdict, dataclass
from math import prod
from typing import Any

from model2hardware.contracts import Evidence, Storage, WorkloadIR
from model2hardware.resource_analysis import Access, AccessPlan, metric
from model2hardware.snapshots import (
    RUNTIME_ACTIVATION,
    RUNTIME_ATTNRES,
    RUNTIME_KDA,
    RUNTIME_MLA,
    RUNTIME_MODEL,
    RUNTIME_RECURRENCE,
    RUNTIME_STATES,
)

SPEC = "docs/M2_MODEL_ANALYSIS_SPEC.md#M2-C-第三批运行时布局物化与访问计划"
POLICY = (
    "F-C-MANDATORY-READ-1: 单请求单步、未分片逻辑参数 payload 消费一次；"
    "卷积基础参数/Decode 副本只选一份消费；不计 kernel 分块重复加载。"
    "其余访问/物化未知，非完整流量。"
)
UNRESOLVED = "后端/格式未选择；该逻辑中间量可能在融合区域内，不推定独立读写。"


@dataclass
class RuntimePlan:
    access_plans: dict[str, AccessPlan]
    resident_extras: dict[str, set[str]]
    report: dict[str, Any]


def kda_recurrence_boundary(
    heads: int,
    dim: int,
    *,
    activation_bytes: int | None = None,
    state_bytes: int | None = None,
    index_bytes: int | None = None,
) -> dict[str, Any]:
    """Conditional per-slot boundary payload, NOT per-tile load instruction counts.

    Byte widths are intentionally unresolved in production. Explicit values are useful
    for independent tiny tests; this helper does not choose Scenario runtime formats.
    """
    if any(type(n) is not int or n <= 0 for n in (heads, dim)):
        raise ValueError("positive integer KDA dimensions required")
    if any(
        w is not None and (type(w) is not int or w not in (2, 4, 8))
        for w in (activation_bytes, state_bytes, index_bytes)
    ):
        raise ValueError("unsupported explicit boundary byte width")
    reads: list[dict[str, Any]] = []
    writes: list[dict[str, Any]] = []
    for direction, name, elements, width, formula in (
        (reads, "packed_qkv", 3 * heads * dim, activation_bytes, "3*H*D*a"),
        (reads, "raw_gate", heads * dim, activation_bytes, "H*D*a"),
        (reads, "raw_beta", heads, activation_bytes, "H*a"),
        (reads, "A_log", heads, 4, "H*4"),
        (reads, "dt_bias", heads * dim, 4, "H*D*4"),
        (reads, "state", heads * dim * dim, state_bytes, "H*D*D*s"),
        (reads, "state_index", 1, index_bytes, "i"),
        (writes, "output", heads * dim, activation_bytes, "H*D*a"),
        (writes, "state", heads * dim * dim, state_bytes, "H*D*D*s"),
    ):
        direction.append(
            {
                "buffer": name,
                "elements": elements,
                "bytes_per_element": width,
                "bytes": None if width is None else elements * width,
                "formula": formula,
                "reason": "runtime dtype 未指定" if width is None else None,
            }
        )
    return {
        "condition": "TP=1; B=1; pure non-spec decode; "
        "kda_decode_backend=triton; valid state_index>0",
        "selected": False,
        "scope": "每个融合区域边界 payload 一次；非分块加载次数，非 HBM；不含卷积及输出 norm",
        "reads": reads,
        "writes": writes,
        "non_materialized": [
            "q/k L2 norm",
            "gate/decay",
            "state decay",
            "outer",
            "updated state temporary",
        ],
    }


def plan_kimi3_runtime(
    ir: WorkloadIR,
    config: dict[str, Any],
    runtime_urls: dict[str, str],
    *,
    configuration_selected: bool = False,
    conv_configuration: bool = False,
    mla_configuration: bool = False,
) -> RuntimePlan:
    """Attach evidence, retain conditional copies, and register only justified plans."""
    # Capacity rules are applied separately after this plan; accesses stay conservative.
    unresolved = (
        "KDA 基线条件已选择；区域外激活格式/物化仍待核验，recurrence 另由区域校验器计费。"
        if configuration_selected
        else UNRESOLVED
    )
    nodes = {n.id: n for n in ir.nodes}
    tensors = {t.id: t for t in ir.tensors}
    storages = {s.id: s for s in ir.storages}
    phases = [n.id for n in ir.nodes if n.kind == "phase"]
    if len(phases) != 1:
        raise ValueError("runtime layout audit requires one Decode phase")
    phase = phases[0]
    plans: dict[str, AccessPlan] = {}
    extras: dict[str, set[str]] = {}
    layouts: list[dict[str, Any]] = []
    boundaries: list[dict[str, Any]] = []

    def layout(
        node: str,
        key: str,
        description: str,
        condition: str,
        path: str,
        *,
        tensor: str | None = None,
        shape: list[int] | None = None,
        dtype: str | None = None,
        payload: int | None = None,
        storage: str | None = None,
    ) -> None:
        if node not in nodes or (tensor is not None and tensor not in tensors):
            raise ValueError("layout rule references missing IR target")
        evidence = Evidence(
            status="conditional",
            reference=runtime_urls[path],
            explanation=f"{key}: {description}",
            assumptions=[condition],
        )
        target = tensors[tensor] if tensor is not None else nodes[node]
        if evidence not in target.evidence:
            target.evidence.append(evidence)
        layouts.append(
            {
                "node_id": node,
                "rule": key,
                "tensor_id": tensor,
                "storage_id": storage,
                "description": description,
                "condition": condition,
                "conditional_shape": shape,
                "conditional_dtype": dtype,
                "conditional_payload_bytes": payload,
                "source": runtime_urls[path],
            }
        )

    def extra(node: str, suffix: str, shape: list[int], description: str) -> None:
        storage_id = node + ".runtime." + suffix
        reason = (
            "Decode=triton/spec=native 已选择；由独立状态/副本规则核算容量，原参数仍保留。"
            if configuration_selected
            else "未指定 Decode/spec backend，额外副本是否分配未知；原参数仍保留。"
        )
        capacity = metric(None, "B", "F-C-CONV-COPY-1", reason)
        capacity.formula_ref = SPEC + "/F-C-CONV-COPY-1"
        capacity.evidence.reference = runtime_urls[RUNTIME_KDA]
        storage = Storage(id=storage_id, category="weight", capacity=capacity)
        if storage_id in storages:
            if storages[storage_id] != storage:
                raise ValueError("conflicting runtime copy storage")
        else:
            ir.storages.append(storage)
            storages[storage_id] = storage
        extras.setdefault(node, set()).add(storage_id)
        layout(
            node,
            "conditional_load_time_copy",
            description,
            "未分片 payload；decode_backend != triton OR spec_decode_backend == flashinfer；"
            "启动配置决定驻留，不以本步无投机请求推定无副本",
            RUNTIME_KDA,
            shape=shape,
            dtype="FP32",
            payload=prod(shape) * 4,
            storage=storage_id,
        )

    def parameter_read(node: str, weight: str, expected: list[int]) -> None:
        tensor = tensors[weight]
        if tensor.shape.value != expected or node not in tensor.consumers:
            raise ValueError("runtime parameter rule disagrees with IR shape/consumer")
        storage = storages[tensor.storage_id]
        known = storage.capacity.status == "known" and tensor.storage_dtype.value == "FP32"
        if known and storage.capacity.value != prod(expected) * 4:
            raise ValueError("runtime FP32 parameter payload mismatch")
        reads = [
            Access(weight, prod(expected) * 4)
            if known
            else Access(weight, None, "checkpoint 绑定/显式 FP32 runtime 参数尚未核验")
        ]
        reads.extend(
            Access(t.id, None, unresolved)
            for t in ir.tensors
            if node in t.consumers and t.id != weight
        )
        outputs = [t.id for t in ir.tensors if t.producer == node]
        if len(outputs) != 1:
            raise ValueError("runtime parameter rule expects one logical output")
        plans[node] = AccessPlan(
            POLICY,
            runtime_urls[RUNTIME_KDA],
            tuple(reads),
            (Access(outputs[0], None, unresolved),),
        )

    h = config["linear_attn_config"]["num_heads"]
    d = config["linear_attn_config"]["head_dim"]
    w = config["linear_attn_config"]["short_conv_kernel_size"]
    kda_layers = set(config["linear_attn_config"]["kda_layers"])
    for i in range(config["num_hidden_layers"]):
        layer = phase + f".layer.{i:03d}"
        attn = layer + ".attention"
        if i + 1 in kda_layers:
            conv = attn + ".convolution"
            weight = tensors[conv + ".weight"]
            layout(
                conv,
                "conv_base",
                "合并 FP32 基础参数；与额外 width-major 副本独立驻留。",
                "未分片逻辑参数一份，三个 checkpoint 分量均核验后才填实际 capacity",
                RUNTIME_KDA,
                tensor=weight.id,
                shape=[3 * h * d, 1, w],
                dtype="FP32",
                payload=3 * h * d * w * 4,
                storage=weight.storage_id,
            )
            extra(conv, "decode_weight", [3, w, h * d], "width-major Decode 卷积权重；加载时复制。")
            extra(
                attn + ".output_norm",
                "decode_weight",
                [d],
                "Decode norm 的 FP32 副本；加载时转换。",
            )
            parameter_read(conv + ".product", conv + ".weight", [3, h, d, w])
            parameter_read(attn + ".recurrence.a_exp", attn + ".recurrence.A_log", [h])
            parameter_read(attn + ".recurrence.gate_bias", attn + ".recurrence.dt_bias", [h, d])
            layout(
                conv,
                "conv_materialization",
                "Triton 分配 packed_conv_out；x.to(conv_state.dtype) 可能复制；"
                "窗口/SiLU 内部量不各自收费。"
                "融合 CUDA/FlashInfer 路径不经过该独立卷积输出，不能跨分支假定相同物化。",
                (
                    "BF16 投影与状态同型，转换不复制；packed 输出为 BF16"
                    if conv_configuration
                    else "Decode=triton、conv=BF16、有效正 slot 已选择；激活格式/转换物化仍待核验"
                    if configuration_selected
                    else "具体 decode backend、激活/conv dtype、有效 slot 未指定"
                ),
                RUNTIME_KDA,
            )
            layout(
                attn,
                "kda_state_layout",
                "recurrent 每 slot [local_H,D,D]、内部轴连续；conv 每 slot DS=[3*local_H*D,W-1]"
                "或 SD=[W-1,3*local_H*D]。pool 大小不等于 B；"
                "auto recurrence FP32 不等于已选择 auto。",
                (
                    "TP=1、conv=SD/BF16、SSM=FP32、有效正 slot 已选择；"
                    "活动 slot 布局/容量由独立状态规则核算，完整池分配仍未知"
                    if configuration_selected
                    else "TP、conv layout、mamba cache/SSM dtype、pool/slot 分配待指定；无投机步"
                ),
                RUNTIME_STATES,
            )
            layout(
                attn + ".recurrence",
                "conditional_fusion",
                "Triton packed recurrence 在单 kernel 内归一化、门控、递推并原地更新 state；"
                "FP32 运算中间量不独立写回。输出 norm 在该区域外，可能原地或非原地。",
                (
                    "Triton、单步非投机 Decode、有效正 slot 已选择；"
                    "仅在区域覆盖校验通过后按融合边界计费；唯一归属及未知项见叶节点指标"
                    if configuration_selected
                    else "仅 kda_decode_backend=triton、纯单步非投机 Decode、"
                    "有效正 slot 时适用；尚未选择"
                ),
                RUNTIME_RECURRENCE,
            )
            boundary = kda_recurrence_boundary(h, d)
            boundary.update(node_id=attn + ".recurrence", source=runtime_urls[RUNTIME_RECURRENCE])
            boundaries.append(boundary)
        else:
            for suffix in ("w_uk", "w_uv"):
                node = attn + "." + suffix
                if nodes[node].operator != "weight_view":
                    raise ValueError("load-time rule requires weight_view")
                plans[node] = AccessPlan(
                    "F-C-LOAD-ONLY-1: 加载后权重变换不在每 token 执行；消费 GEMM 仍需读取权重，"
                    "不证明物理共享 storage，也不免除加载成本。",
                    runtime_urls[RUNTIME_MLA],
                    (),
                    (),
                )
                layout(
                    node,
                    "load_time_weight_transform",
                    "BF16 冷加载，W_UK_T/W_UV 共享 kv_b，DCP=1，无额外 gather；重载未核验。"
                    if mla_configuration
                    else "W_UK/W_UV 在 process_weights_after_loading 生成；"
                    "split 的物理副本、dtype 和 DCP all_gather 尚未闭合。",
                    "固定潜空间 MLA Decode；仅每 token 转换流量为 0",
                    RUNTIME_MLA,
                )
            layout(
                attn,
                "mla_cache_and_query",
                "融合 q-concat/cache-insert 写当前 token，不复制整个 S+1 缓存；"
                "query 可能 quantize 后再转回。fp8_ds_mla 的 state_content_bytes=656 是特殊布局，"
                "不可套用 latent 元素数乘统一 dtype；普通 fp8 cache view 也不等于一次复制。",
                (
                    "Triton MLA、BF16、TP/DCP=1 和有效 INT64 slot 为显式条件；"
                    "已计有效 KV 和逻辑边界，实际分页、完整池、分片数和工作区仍未知。"
                    if mla_configuration
                    else "MLA cache=BF16、TP/DCP=1 已选择；"
                    "attention backend、block_size、pool/slot/scale 和实际布局仍待核验"
                    if configuration_selected
                    else "cache dtype、attention backend、TP/DCP、"
                    "block_size、pool/slot/scale 待指定"
                ),
                RUNTIME_MLA,
            )
        moe = i >= config["first_k_dense_replace"] and i % config["moe_layer_freq"] == 0
        if moe:
            layout(
                layer + ".ffn",
                "moe_materialization",
                "router 与 latent down projection 可重叠；"
                "MegaMoE/其他后端的路由、专家 packed/scale "
                "重排、padding 和合并不同；不能将动态 gather 看作全 bank 复制。",
                (
                    "F02 显式假设 Marlin，专家重排和分发布局仍待核验"
                    if conv_configuration
                    else "TP=1、EP=false 和专家量化条件已选择；MoE backend/融合与分发布局待核验"
                    if configuration_selected
                    else "moe_backend、EP/TP、量化方法、融合/分发实现未指定"
                ),
                RUNTIME_MODEL,
            )
        layout(
            layer + ".ffn",
            "situ_materialization",
            "SituAndMul.forward_cuda 只输出结果、不写 FP32 中间缓冲区；forward_native 分解不同。"
            "该证据不自动覆盖 MoE 专家后端自身实现。",
            "须确认 CustomOp 路径和专家融合后端；本批不选择",
            RUNTIME_ACTIVATION,
        )
        for suffix in ("pre_attention", "pre_ffn"):
            layout(
                layer + "." + suffix,
                "attnres_materialization",
                "打分/softmax/加权和融合；prefix 延迟相加及 block_write 可能额外写入，"
                "不能将语义 stack 当作独立缓存，也不能直接将全部中间边标为零访问。",
                "需对齐 prefix/delta、block_write、native/Triton 分支及 dtype",
                RUNTIME_ATTNRES,
            )
    layout(
        phase + ".final_attnres",
        "attnres_materialization",
        "最终 AttnRes 同样需核验 prefix/block 写入边界。",
        "暂未注册访问计划，不从 FP32 逻辑运算推断 FP32 物化",
        RUNTIME_ATTNRES,
    )
    report = {
        "report_kind": "development_runtime_layout_audit",
        "product_schema_changed": False,
        "scenario_phase": phase,
        "scope": "单请求 Decode 未分片逻辑 payload；非 HBM/实测/临时峰值",
        "summary": {
            "layout_records": len(layouts),
            "active_access_plans": len(plans),
            "conditional_unselected_regions": len(boundaries),
            "conditional_copy_storages": sum(len(ids) for ids in extras.values()),
            "mandatory_read_known_subtotal": sum(
                a.bytes or 0 for p in plans.values() for a in p.reads
            ),
            "full_runtime_layout_verified": False,
            "full_logical_traffic_verified": False,
        },
        "layouts": layouts,
        "access_plans": [{"node_id": node, **asdict(plan)} for node, plan in sorted(plans.items())],
        "conditional_boundaries": boundaries,
        "resident_extra_owners": {node: sorted(ids) for node, ids in sorted(extras.items())},
        "remaining": [
            (
                "已选择 KDA profile；状态/副本与 recurrence 访问由独立规则及区域校验器核算"
                if configuration_selected
                else "未选择 backend/dtype/TP/EP，不自动激活条件计划"
            ),
            "投影/专家权重实际布局与激活格式，外部 norm eps 和输出处理仍待核验",
            "cache/state pool、寻址、临时物化生命周期和完整读写未闭合",
        ],
    }
    return RuntimePlan(plans, extras, report)
