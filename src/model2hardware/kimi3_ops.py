"""Logical KIMI Decode expansions, not kernel execution or physical materialization.

All source references belong to the hashed allowlist. Dynamic experts are a
selected-expert batch, never fabricated checkpoint expert IDs.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from model2hardware.contracts import KnownText
from model2hardware.gated_norm_conditions import EPS
from model2hardware.snapshots import (
    MODEL_LINEAR,
    RUNTIME_ACTIVATION,
    RUNTIME_ATTNRES,
    RUNTIME_CONV,
    RUNTIME_KDA,
    RUNTIME_MLA,
    RUNTIME_MODEL,
    RUNTIME_RECURRENCE,
)

if TYPE_CHECKING:
    from model2hardware.kimi3 import _Graph


class Ops:
    """Private construction helpers; the serialized M1 contract is unchanged."""

    def __init__(self, graph: _Graph, module: str, source: str):
        self.g = graph
        self.module = module
        self.source = source

    def shape(self, tensor: str) -> list[int]:
        shape = self.g.tensors[tensor].shape.value
        if shape is None:
            raise ValueError("logical expansion requires known input dimensions")
        return list(shape)

    def op(
        self,
        name: str,
        operator: str,
        inputs: list[str],
        shape: list[int],
        formula: str,
        *,
        fp32: bool = False,
        reason: str | None = None,
        contraction: str | None = None,
        reduction_axes: tuple[int, ...] | None = None,
        integer: bool = False,
        parameter_independent: bool = False,
    ) -> str:
        result = self.g.op(
            self.module,
            name,
            formula,
            operator,
            inputs,
            shape,
            source=self.source,
            reason=reason,
            contraction=contraction,
            reduction_axes=reduction_axes,
            integer=integer,
            parameter_independent=parameter_independent,
        )
        if fp32:
            tensor = self.g.tensors[result]
            tensor.compute_dtype = KnownText(value="FP32", reason=None)
            if operator in {"reduce_sum", "reduce_mean", "reduce_max"}:
                tensor.accumulation_dtype = KnownText(value="FP32", reason=None)
            tensor.evidence.append(
                self.g.evidence(
                    "该逻辑步骤的 FP32 运算由所引源码显式转换/归约支持；"
                    "不据此声明独立存储、硬件指令或整个模块的精度。",
                    self.source,
                )
            )
        return result

    def unary(self, name: str, operator: str, x: str, formula: str, *, fp32: bool = False) -> str:
        return self.op(name, operator, [x], self.shape(x), formula, fp32=fp32)

    def weight(self, name: str, shape: list[int]) -> str:
        return self.g.tensor(
            self.module + "." + name,
            shape,
            None,
            role="weight",
            category="weight",
            source=self.source,
        )

    def alias(self, result: str, x: str) -> None:
        """Bind a fresh result to its input storage before recording any users."""
        old = self.g.tensors[result].storage_id
        self.g.tensors[result].storage_id = self.g.tensors[x].storage_id
        del self.g.storages[old]

    def view(self, name: str, x: str, shape: list[int]) -> str:
        if math.prod(self.shape(x)) != math.prod(shape):
            raise ValueError("view must preserve logical element count")
        result = self.op(name, "reshape", [x], shape, f"逻辑 reshape {self.shape(x)} → {shape}")
        # Logical view shares its input storage; this does not assert contiguity.
        self.alias(result, x)
        return result

    def boundary(self, name: str, x: str, reason: str) -> str:
        return self.op(name, "unexpanded." + name, [x], self.shape(x), reason, reason=reason)

    def control(self, metadata: str, output: str) -> None:
        """Index metadata is a dependency, never an arithmetic/concat operand."""
        producer = self.g.tensors[output].producer
        assert producer is not None
        self.g.tensors[metadata].consumers.append(producer)

    def projection(self, name: str, x: str, n: int) -> str:
        return self.g.matmul(self.module, name, x, self.shape(x)[-1], n, source=self.source)


def norm(
    ops: Ops,
    name: str,
    x: str,
    eps: float | None,
    *,
    weighted: bool = True,
    mean: bool = True,
    fp32: bool = False,
) -> str:
    child = ops.g.module(ops.module, name, "RMSNorm" if mean else "Q/K L2 norm")
    p = Ops(ops.g, child, ops.source)
    shape = p.shape(x)
    reduced = [*shape[:-1], 1]
    values = p.unary("cast", "cast", x, "归约输入转 FP32", fp32=True) if fp32 else x
    square = p.op("square", "multiply", [values], shape, "x * x", fp32=fp32)
    variance = p.op(
        "reduce",
        "reduce_mean" if mean else "reduce_sum",
        [square],
        reduced,
        "最后一维 mean(x*x)" if mean else "最后一维 sum(x*x)",
        fp32=fp32,
        reduction_axes=(-1,),
    )
    epsilon = p.op(
        "epsilon",
        "add_scalar",
        [variance],
        reduced,
        f"归约值 + eps={eps}",
        fp32=fp32,
        parameter_independent=True,
        reason=(
            "固定 vLLM 的外部 RMSNorm 默认 eps 尚未采集，不以 HF 配置替代。"
            if eps is None
            else None
        ),
    )
    inverse = p.unary("rsqrt", "rsqrt", epsilon, "1 / sqrt(归约值 + eps)", fp32=fp32)
    result = p.op("normalize", "multiply", [values, inverse], shape, "x * reciprocal", fp32=fp32)
    if weighted:
        weight = p.weight("weight", [shape[-1]])
        result = p.op("affine", "multiply", [result, weight], shape, "归一化值 * weight", fp32=fp32)
    return result


def softmax(ops: Ops, name: str, x: str, *, fp32: bool = False) -> str:
    p = Ops(ops.g, ops.g.module(ops.module, name, "Softmax（最后一维）"), ops.source)
    shape = p.shape(x)
    reduced = [*shape[:-1], 1]
    maximum = p.op(
        "max", "reduce_max", [x], reduced, "max(x, axis=-1)", fp32=fp32, reduction_axes=(-1,)
    )
    shifted = p.op("shift", "subtract", [x, maximum], shape, "x - max(x)", fp32=fp32)
    exp = p.unary("exp", "exp", shifted, "exp(x - max)", fp32=fp32)
    total = p.op(
        "sum", "reduce_sum", [exp], reduced, "sum(exp, axis=-1)", fp32=fp32, reduction_axes=(-1,)
    )
    return p.op("divide", "divide", [exp, total], shape, "exp / sum(exp)", fp32=fp32)


def situ(ops: Ops, gate: str, up: str, config: dict[str, Any]) -> str:
    p = Ops(ops.g, ops.g.module(ops.module, "situ", "SiTU"), RUNTIME_ACTIVATION)
    beta, linear = config["activation_situ_beta"], config["activation_situ_linear_beta"]
    shape = p.shape(gate)
    if shape != p.shape(up):
        raise ValueError("SiTU gate/up shape mismatch")
    gate = p.unary("gate_float", "cast", gate, "gate → FP32", fp32=True)
    up = p.unary("up_float", "cast", up, "up → FP32", fp32=True)
    divided = p.unary("gate_scale_in", "scale", gate, f"gate / {beta}", fp32=True)
    tangent = p.unary("gate_tanh", "tanh", divided, "tanh(gate / beta)", fp32=True)
    clipped = p.unary("gate_scale_out", "scale", tangent, f"{beta} * tanh(gate / beta)", fp32=True)
    sigmoid = p.unary("gate_sigmoid", "sigmoid", gate, "sigmoid(gate)", fp32=True)
    activated = p.op(
        "gate_mul", "multiply", [clipped, sigmoid], shape, "clipped_gate * sigmoid", fp32=True
    )
    divided_up = p.unary("up_scale_in", "scale", up, f"up / {linear}", fp32=True)
    tangent_up = p.unary("up_tanh", "tanh", divided_up, "tanh(up / linear_beta)", fp32=True)
    clipped_up = p.unary(
        "up_scale_out", "scale", tangent_up, f"{linear} * tanh(up / linear_beta)", fp32=True
    )
    result = p.op(
        "multiply", "multiply", [activated, clipped_up], shape, "SiTU(gate) * clipped_up", fp32=True
    )
    return p.unary("cast_back", "cast", result, "转回调用方格式（格式待核验）")


def dense(ops: Ops, x: str, intermediate: int, config: dict[str, Any]) -> str:
    gate = ops.projection("gate_proj", x, intermediate)
    up = ops.projection("up_proj", x, intermediate)
    return ops.projection("down_proj", situ(ops, gate, up, config), ops.shape(x)[-1])


def attnres(
    graph: _Graph,
    parent: str,
    name: str,
    prefix: str,
    blocks: list[str],
    config: dict[str, Any],
    *,
    output_norm: bool = True,
) -> str:
    p = Ops(graph, graph.module(parent, name, "AttnRes"), RUNTIME_ATTNRES)
    hidden = config["hidden_size"]
    if blocks:
        values = p.op(
            "sources",
            "stack",
            [*blocks, prefix],
            [1, 1, len(blocks) + 1, hidden],
            "已有跨层块与当前 prefix 按 source 维堆叠",
        )
        fpvalues = p.unary("values_float", "cast", values, "values → FP32", fp32=True)
        normalized = norm(p, "score_norm", fpvalues, config["rms_norm_eps"], fp32=True)
        query = p.weight("score_weight", [hidden])
        product = p.op(
            "score_product",
            "multiply",
            [normalized, query],
            p.shape(normalized),
            "RMSNorm(values) * learned score vector",
            fp32=True,
        )
        scores = p.op(
            "scores",
            "reduce_sum",
            [product],
            [1, 1, len(blocks) + 1],
            "沿 hidden 维求和，保留 source 维",
            fp32=True,
            reduction_axes=(-1,),
        )
        probs = softmax(p, "softmax", scores, fp32=True)
        broadcast = p.view("weights_view", probs, [1, 1, len(blocks) + 1, 1])
        weighted = p.op(
            "weighted_values",
            "multiply",
            [fpvalues, broadcast],
            p.shape(fpvalues),
            "softmax 权重乘原始 values（不是归一化 values）",
            fp32=True,
        )
        mixed = p.op(
            "mix",
            "reduce_sum",
            [weighted],
            [1, 1, hidden],
            "沿 source 维归约",
            fp32=True,
            reduction_axes=(-2,),
        )
    else:
        mixed = p.unary(
            "prefix_only", "identity", prefix, "无历史块：跳过打分与 softmax，取 prefix"
        )
    if output_norm:
        # Fixed vLLM fuses this norm before the mixed value is rounded to output dtype.
        mixed = norm(p, "output_norm", mixed, config["rms_norm_eps"], fp32=True)
    return p.unary("cast_back", "cast", mixed, "转回输出格式；不假定独立物化")


def state_input(ops: Ops, name: str, shape: list[int]) -> str:
    return ops.g.tensor(
        ops.module + "." + name + ".before",
        shape,
        None,
        role="state_input",
        category="persistent_state",
        storage_id=ops.module + "." + name + ".storage",
        source=ops.source,
    )


def state_output(ops: Ops, name: str, before: str, value: str) -> str:
    result = ops.unary(name + "_write", "state_write", value, "写回跨步状态；物理存储格式待核验")
    old = ops.g.tensors[result].storage_id
    ops.g.tensors[result].storage_id = ops.g.tensors[before].storage_id
    ops.g.tensors[result].role = "state_output"
    del ops.g.storages[old]
    return result


def kda(
    graph: _Graph,
    parent: str,
    x: str,
    metadata: str,
    config: dict[str, Any],
    *,
    triton_norm: bool = False,
) -> str:
    p = Ops(graph, graph.module(parent, "attention", "KDA"), RUNTIME_KDA)
    linear = config["linear_attn_config"]
    h, d, width = linear["num_heads"], linear["head_dim"], linear["short_conv_kernel_size"]
    packed = h * d
    shape = [1, 1, h, d]
    history = state_input(p, "conv_history", [1, 3, h, d, width - 1])
    conv = Ops(graph, graph.module(p.module, "convolution", "逐通道短卷积与 SiLU"), RUNTIME_CONV)
    qkv = [p.projection(name + "_proj", x, packed) for name in ("q", "k", "v")]
    current = conv.op("qkv_stack", "stack", qkv, [1, 3, h, d, 1], "Q/K/V 投影按通道重排为当前输入")
    current = conv.unary(
        "input_cast",
        "cast",
        current,
        "当前投影转 conv_state dtype；该格式待场景核验，不能默认 BF16",
    )
    window = conv.op(
        "window",
        "concat",
        [history, current],
        [1, 3, h, d, width],
        "历史在前、当前在后，形成宽度 K 的卷积窗口",
    )
    conv.control(metadata, window)
    convweight = conv.weight("weight", [3, h, d, width])
    products = conv.op(
        "product",
        "multiply",
        [window, convweight],
        conv.shape(window),
        "逐通道 window * conv_weight",
    )
    summed = conv.op(
        "sum",
        "reduce_sum",
        [products],
        [1, 3, h, d],
        "沿卷积窗口归约；无 bias",
        reduction_axes=(-1,),
    )
    sig = conv.unary("sigmoid", "sigmoid", summed, "sigmoid(conv)")
    activated = conv.op(
        "silu", "multiply", [summed, sig], conv.shape(summed), "SiLU(conv) = conv * sigmoid(conv)"
    )
    shifted = conv.op(
        "history_shift",
        "slice",
        [window],
        [1, 3, h, d, width - 1],
        "保留最近 K-1 个原始投影输入，不缓存 SiLU 输出",
    )
    state_output(p, "conv_history", history, shifted)
    q, k, v = [
        conv.op(name, "slice", [activated], shape, f"取 {name} 通道并恢复 B/T/H/D")
        for name in ("q", "k", "v")
    ]
    r = Ops(graph, graph.module(p.module, "recurrence", "门控 Delta 递推"), RUNTIME_RECURRENCE)
    q = norm(r, "q_l2", q, 1e-6, mean=False, weighted=False, fp32=True)
    k = norm(r, "k_l2", k, 1e-6, mean=False, weighted=False, fp32=True)
    q = r.unary("q_scale", "scale", q, f"q * {d}**(-0.5)", fp32=True)
    fa = p.projection("f_a_proj", x, d)
    fb = p.projection("f_b_proj", fa, packed)
    raw_gate = p.view("gate_heads", fb, shape)
    bias = r.weight("dt_bias", [h, d])
    a_log = r.weight("A_log", [h])
    graph.tensors[a_log].evidence.append(
        graph.evidence(
            "A_log 逻辑长度为配置头数；checkpoint 可能含填充尾部，"
            "加载器按头数 narrow。checkpoint 原始 shape 见后续绑定证据，不改为 128 头。",
            RUNTIME_KDA,
        )
    )
    shifted_gate = r.op(
        "gate_bias", "add", [raw_gate, bias], shape, "raw_gate + dt_bias", fp32=True
    )
    a = r.unary("a_exp", "exp", a_log, "exp(A_log)", fp32=True)
    a = r.view("a_broadcast", a, [1, 1, h, 1])
    scaled = r.op(
        "gate_product",
        "multiply",
        [a, shifted_gate],
        shape,
        "exp(A_log) * (raw_gate + bias)",
        fp32=True,
    )
    sigmoid_gate = r.unary("gate_sigmoid", "sigmoid", scaled, "sigmoid(衰减门输入)", fp32=True)
    gate = r.unary(
        "gate_lower_bound",
        "scale",
        sigmoid_gate,
        f"{linear['gate_lower_bound']} * sigmoid",
        fp32=True,
    )
    decay = r.unary("decay", "exp", gate, "exp(log_decay)", fp32=True)
    beta = p.projection("b_proj", x, h)
    beta = r.unary("beta_sigmoid", "sigmoid", beta, "sigmoid(raw_beta)，FP32", fp32=True)
    beta = r.view("beta_heads", beta, [1, 1, h, 1])
    state = state_input(p, "recurrent", [1, h, d, d])
    state_float = r.unary("state_float", "cast", state, "读取递推状态并转 FP32 运算", fp32=True)
    decay = r.view("decay_keys", decay, [1, h, 1, d])
    decayed = r.op(
        "state_decay",
        "multiply",
        [state_float, decay],
        [1, h, d, d],
        "state[V,K] * decay[K]",
        fp32=True,
    )
    predicted = r.op(
        "prediction",
        "state_matvec",
        [decayed, k],
        shape,
        "每头 state[V,K] @ k[K]",
        fp32=True,
        contraction="bhvk,bthk->bthv",
    )
    error = r.op("error", "subtract", [v, predicted], shape, "v - decayed_state @ k", fp32=True)
    delta = r.op("delta", "multiply", [error, beta], shape, "beta * prediction_error", fp32=True)
    outer = r.op(
        "outer", "outer_product", [delta, k], [1, h, d, d], "delta[V] outer k[K]", fp32=True
    )
    updated = r.op(
        "update", "add", [decayed, outer], [1, h, d, d], "decayed_state + outer", fp32=True
    )
    state_output(p, "recurrent", state, updated)
    result = r.op(
        "readout",
        "state_matvec",
        [updated, q],
        shape,
        "updated_state[V,K] @ scaled_q[K]",
        fp32=True,
        contraction="bhvk,bthk->bthv",
    )
    result = r.unary("cast_back", "cast", result, "递推输出转调用方格式，写回状态的格式独立")
    output_gate = p.projection("g_proj", x, packed)
    output_gate = p.view("output_gate_heads", output_gate, shape)
    output_gate = p.unary("output_sigmoid", "sigmoid", output_gate, "sigmoid(output_gate)")
    norm_input = result
    result = norm(p, "output_norm", result, EPS if triton_norm else None)
    result = p.op(
        "output_gated",
        "multiply",
        [result, output_gate],
        shape,
        "per-head RMSNorm(result) * sigmoid(g)",
    )
    if triton_norm:
        p.alias(result, norm_input)
    result = p.view("flatten", result, [1, 1, packed])
    return p.projection("o_proj", result, config["hidden_size"])


def mla(
    graph: _Graph,
    parent: str,
    x: str,
    metadata: str,
    history: int,
    config: dict[str, Any],
    *,
    triton_mla: bool = False,
) -> str:
    p = Ops(graph, graph.module(parent, "attention", "潜空间 NoPE MLA"), RUNTIME_MLA)
    h, qrank, rank = config["num_attention_heads"], config["q_lora_rank"], config["kv_lora_rank"]
    nope, shared, vdim = (
        config["qk_nope_head_dim"],
        config["qk_rope_head_dim"],
        config["v_head_dim"],
    )
    qlow = p.projection("q_a_proj", x, qrank)
    qlow = norm(p, "q_norm", qlow, config["rms_norm_eps"])
    q = p.projection("q_b_proj", qlow, h * (nope + shared))
    q = p.view("q_heads", q, [1, 1, h, nope + shared])
    q_nope = p.op("q_nope", "slice", [q], [1, 1, h, nope], "q[..., :nope]")
    q_shared = p.op("q_shared", "slice", [q], [1, 1, h, shared], "q[..., nope:]；无旋转")
    # W_UK and W_UV are non-overlapping logical views of the same kv_b parameter.
    bank = p.weight("kv_b_weight", [rank, h, nope + vdim])
    uk = p.op(
        "w_uk",
        "weight_view",
        [bank],
        [h, nope, rank],
        "kv_b 的 K 部分转置；加载期视图，非本步 GEMM",
    )
    uv = p.op(
        "w_uv", "weight_view", [bank], [h, rank, vdim], "kv_b 的 V 部分重排；不另分配完整权重容量"
    )
    for view in (uk, uv):
        old = graph.tensors[view].storage_id
        graph.tensors[view].storage_id = graph.tensors[bank].storage_id
        del graph.storages[old]
    qlatent = p.op(
        "q_absorb",
        "batched_matmul",
        [q_nope, uk],
        [1, 1, h, rank],
        "逐头 q_nope @ W_UK；NoPE → latent",
        contraction="bthk,hkn->bthn",
    )
    query = p.op(
        "q_concat",
        "concat",
        [qlatent, q_shared],
        [1, 1, h, rank + shared],
        "concat(latent_q, shared_q)",
    )
    kv = p.projection("kv_a_proj", x, rank + shared)
    kvlow = p.op("kv_latent", "slice", [kv], [1, 1, rank], "kv[..., :rank]")
    kvshared = p.op("kv_shared", "slice", [kv], [1, 1, shared], "kv[..., rank:]；无旋转")
    kvlow = norm(p, "kv_norm", kvlow, config["rms_norm_eps"])
    current = p.op(
        "kv_concat",
        "concat",
        [kvlow, kvshared],
        [1, 1, rank + shared],
        "concat(normalized_latent, shared_k)",
    )
    old = state_input(p, "latent_kv", [1, history, rank + shared])
    current = p.boundary(
        "cache_format",
        current,
        "Triton MLA 按 BF16 同类型插入，无独立转换访问；格式转换算术尚未展开。"
        if triton_mla
        else "cache dtype、量化 scale 与 query 转换条件未指定；保留条件化转换边界。",
    )
    cache = p.op(
        "cache_append",
        "cache_append",
        [old, current],
        [1, history + 1, rank + shared],
        "逻辑追加当前位置，长度 S → S+1；非完整缓存复制",
    )
    p.control(metadata, cache)
    state_output(p, "latent_kv", old, cache)
    query = p.boundary(
        "query_format",
        query,
        "Triton MLA 按 BF16 同类型查询，无独立转换访问；转换算术尚未展开。"
        if triton_mla
        else "所选 cache/backend 决定 query 量化或反量化；运行条件未核验。",
    )
    readable = p.boundary(
        "cache_read",
        cache,
        "Triton MLA 已计 BF16 有效 KV 读取；分页寻址和元数据开销仍未知。"
        if triton_mla
        else "历史 cache 读取/反量化格式待核验；不以逻辑读取替代 HBM 流量。",
    )
    scores = p.op(
        "qk",
        "batched_matmul",
        [query, readable],
        [1, 1, h, history + 1],
        "每头 latent query @ cache^T；全部 S+1 个有效位置",
        contraction="bthd,bsd->bths",
    )
    scores = p.unary(
        "score_scale", "scale", scores, f"scores * ({nope}+{shared})**(-0.5)，不是 latent 维缩放"
    )
    scores = p.unary(
        "valid_positions",
        "valid_prefix_mask",
        scores,
        "单 token、无 padding 的逻辑域 [0,S] 全有效；不构造稠密 causal mask",
    )
    probs = softmax(p, "softmax", scores)
    values = p.op(
        "latent_values",
        "slice",
        [readable],
        [1, history + 1, rank],
        "只取缓存 latent 部分作为 V，共享 K 分量不参与 PV",
    )
    context = p.op(
        "pv",
        "batched_matmul",
        [probs, values],
        [1, 1, h, rank],
        "softmax(scores) @ latent_values",
        contraction="bths,bsr->bthr",
    )
    result = p.op(
        "v_expand",
        "batched_matmul",
        [context, uv],
        [1, 1, h, vdim],
        "逐头 latent_context @ W_UV",
        contraction="bthk,hkn->bthn",
    )
    result = p.view("flatten", result, [1, 1, h * vdim])
    gate = p.projection("g_proj", x, h * vdim)
    gate = p.unary("output_sigmoid", "sigmoid", gate, "sigmoid(g_proj(x))")
    result = p.op(
        "gate_mul", "multiply", [result, gate], p.shape(result), "attention_output * sigmoid(g)"
    )
    return p.projection("o_proj", result, config["hidden_size"])


def moe(
    graph: _Graph, parent: str, x: str, config: dict[str, Any], *, fused_router: bool = False
) -> str:
    p = Ops(graph, graph.module(parent, "ffn", "LatentMoE 与共享专家"), RUNTIME_MODEL)
    e, top = config["num_experts"], config["num_experts_per_token"]
    latent, intermediate = config["routed_expert_hidden_size"], config["moe_intermediate_size"]
    router = Ops(graph, graph.module(p.module, "router", "动态专家路由"), MODEL_LINEAR)
    logits = router.projection("projection", x, e)
    scores = router.unary("sigmoid", "sigmoid", logits, "sigmoid(router_logits)")
    bias = router.weight("correction_bias", [e])
    corrected = router.op(
        "corrected", "add", [scores, bias], [1, 1, e], "scores + correction_bias，仅用于选择"
    )
    ids = router.op(
        "topk",
        "topk_indices",
        [corrected],
        [1, 1, top],
        f"从 {e} 个专家选择 {top} 个动态索引；单组不作组筛选",
    )
    weights = router.op(
        "gather",
        "gather",
        [scores, ids],
        [1, 1, top],
        "按索引读取原 sigmoid 分数，不能读取 corrected 分数",
    )
    denominator = router.op(
        "sum", "reduce_sum", [weights], [1, 1, 1], "sum(selected_scores)", reduction_axes=(-1,)
    )
    denominator = router.op(
        "epsilon", "add_scalar", [denominator], [1, 1, 1], "denominator + 1e-20（官方参考语义）"
    )
    weights = router.op(
        "renormalize",
        "divide",
        [weights, denominator],
        [1, 1, top],
        "selected_scores / denominator",
    )
    weights = router.unary(
        "scale", "scale", weights, f"route_weights * {config['routed_scaling_factor']}"
    )
    if fused_router:
        weights = router.unary(
            "runtime_routing",
            "identity",
            weights,
            "融合 grouped_topk 输出 FP32 权重，复用已展开的数学路由结果",
        )
    else:
        # HF explains selection semantics, not the unique vLLM routing implementation.
        weights = router.boundary(
            "runtime_routing",
            weights,
            "vLLM grouped_topk 的具体精度/极值与 tie 行为尚待依赖证据；数学路由已展开。",
        )
    low = p.projection("routed_down_proj", x, latent)
    experts = Ops(
        graph,
        graph.module(p.module, "selected_experts", "动态选中专家批次（非固定专家 ID）"),
        MODEL_LINEAR,
    )
    dispatched = experts.op(
        "dispatch",
        "dispatch",
        [low, ids],
        [1, 1, top, latent],
        "按动态专家槽分发 latent 输入；不模拟网络通信",
    )
    projections = []
    for name in ("gate", "up"):
        bank = experts.weight(name + "_bank", [e, latent, intermediate])
        selected = experts.op(
            name + "_gather",
            "gather_weights",
            [bank, ids],
            [top, latent, intermediate],
            "选择本步专家权重，全部专家仍驻留于逻辑 bank",
        )
        selected = experts.boundary(
            name + "_format",
            selected,
            "MXFP4 packed/scale、运行时重排与计算格式未闭合；不把 U8 当逻辑精度。",
        )
        projections.append(
            experts.op(
                name + "_proj",
                "expert_batched_matmul",
                [dispatched, selected],
                [1, 1, top, intermediate],
                "每个动态槽独立 latent × intermediate 投影",
                contraction="btek,ekn->bten",
            )
        )
    activated = situ(experts, projections[0], projections[1], config)
    bank = experts.weight("down_bank", [e, intermediate, latent])
    selected = experts.op(
        "down_gather",
        "gather_weights",
        [bank, ids],
        [top, intermediate, latent],
        "选择每个动态槽的 down 权重",
    )
    selected = experts.boundary(
        "down_format", selected, "专家 down 的 packed/scale 与运行时格式尚未核验。"
    )
    results = experts.op(
        "down_proj",
        "expert_batched_matmul",
        [activated, selected],
        [1, 1, top, latent],
        "每槽 intermediate × latent 投影",
        contraction="btek,ekn->bten",
    )
    route = experts.view("weight_view", weights, [1, 1, top, 1])
    weighted = experts.op(
        "weighted",
        "multiply",
        [results, route],
        experts.shape(results),
        "每专家结果乘对应原分数归一化权重",
    )
    combined = experts.op(
        "combine",
        "reduce_sum",
        [weighted],
        [1, 1, latent],
        "按请求恢复并沿动态专家槽归约",
        reduction_axes=(-2,),
    )
    experts.control(ids, combined)
    combined = norm(p, "routed_norm", combined, config["rms_norm_eps"])
    output = p.projection("routed_up_proj", combined, config["hidden_size"])
    shared = Ops(graph, graph.module(p.module, "shared", "合并共享专家 MLP"), RUNTIME_MODEL)
    shared_output = dense(shared, x, intermediate * config["num_shared_experts"], config)
    return p.op(
        "merge",
        "add",
        [output, shared_output],
        p.shape(x),
        "routed_output + shared_output；共享中间维已含专家数",
    )


def check_expansion_config(config: dict[str, Any]) -> None:
    """Refuse variants whose branches are not represented by these expansions."""
    positive = (
        "num_attention_heads",
        "q_lora_rank",
        "qk_nope_head_dim",
        "v_head_dim",
        "num_experts",
        "num_experts_per_token",
        "routed_expert_hidden_size",
        "moe_intermediate_size",
        "num_shared_experts",
    )
    if any(type(config.get(key)) is not int or config[key] <= 0 for key in positive):
        raise ValueError("invalid expansion dimensions")
    if config["num_experts_per_token"] > config["num_experts"]:
        raise ValueError("top-k exceeds expert count")
    for key in ("rms_norm_eps", "activation_situ_beta", "activation_situ_linear_beta"):
        if (
            type(config.get(key)) not in (int, float)
            or not math.isfinite(config[key])
            or config[key] <= 0
        ):
            raise ValueError("invalid normalization or SiTU constant")
    linear = config["linear_attn_config"]
    if (
        linear.get("use_full_rank_gate") is not True
        or type(linear.get("gate_lower_bound")) not in (int, float)
        or not math.isfinite(linear["gate_lower_bound"])
        or linear["gate_lower_bound"] >= 0
        or config.get("mla_use_output_gate") is not True
        or config.get("latent_moe_use_norm") is not True
        or config.get("moe_renormalize") is not True
        or config.get("moe_router_activation_func") != "sigmoid"
        or config.get("topk_method") != "noaux_tc"
        or config.get("use_grouped_topk") is not True
        or config.get("num_expert_group") != 1
        or config.get("topk_group") != 1
        or config.get("routed_scaling_factor") != 1.0
    ):
        raise ValueError("unsupported KIMI expansion branch")
