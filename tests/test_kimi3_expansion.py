"""Small, independent CPU oracles; never import/execute any upstream source.

The interpreter evaluates the emitted dependencies, not production formula
functions. Unknown precision conversions are identities ONLY in these real-
arithmetic tests; they do not certify a concrete runtime's rounding behavior.
"""

import itertools
import math

import pytest
from test_kimi3 import build
from test_kimi3 import tiny_sources as _tiny_sources_fixture

from model2hardware.contracts import WorkloadIR
from model2hardware.kimi3 import _Graph
from model2hardware.kimi3_ops import (
    Ops,
    attnres,
    check_expansion_config,
    kda,
    mla,
    moe,
    norm,
    situ,
    softmax,
)
from model2hardware.snapshots import RUNTIME_MODEL, load_kimi3_sources

tiny_sources = _tiny_sources_fixture


class RecordedGraph(_Graph):
    def __init__(self, sources):
        super().__init__(sources)
        self.operands = {}

    def op(self, parent, name, label, operator, inputs, output_shape, **kwargs):
        output = super().op(parent, name, label, operator, inputs, output_shape, **kwargs)
        self.operands[output] = list(inputs)
        return output


@pytest.fixture
def small_graph(tiny_sources):
    root, manifest, _, _, config = tiny_sources
    graph = RecordedGraph(load_kimi3_sources(root, manifest))
    graph.node("test", None, "test", "scenario")
    graph.node("test.decode", "test", "decode", "phase")
    module = graph.module("test.decode", "module", "test module")
    return graph, Ops(graph, module, RUNTIME_MODEL), config


def coordinates(shape):
    return itertools.product(*(range(n) for n in shape))


def at(data, shape, index):
    # Broadcasting to a potentially larger rank.
    index = index[-len(shape) :]
    offset = 0
    for n, i in zip(shape, index, strict=True):
        offset = offset * n + (0 if n == 1 else i)
    return data[offset]


class Interpreter:
    def __init__(self, graph, values, scalars=None):
        self.g = graph
        self.nodes = {node.id: node for node in graph.nodes}
        self.values = dict(values)
        self.scalars = scalars or {}

    def shape(self, key):
        return self.g.tensors[key].shape.value

    def run(self, key):
        if key in self.values:
            result = self.values[key]
            assert len(result) == math.prod(self.shape(key))
            return result
        node = self.nodes[self.g.tensors[key].producer]
        kind = node.operator
        name = node.id.rsplit(".", 1)[-1]
        inputs = self.g.operands[key]
        arrays = [self.run(x) for x in inputs]
        shapes = [self.shape(x) for x in inputs]
        shape = self.shape(key)
        if kind in {
            "identity",
            "cast",
            "reshape",
            "state_write",
            "valid_prefix_mask",
        } or kind.startswith("unexpanded."):
            result = arrays[0]
        elif kind == "stack":
            result = list(itertools.chain.from_iterable(arrays))
        elif kind == "cache_append":
            result = arrays[0] + arrays[1]
        elif kind == "slice":
            if name == "history_shift":
                result = [
                    at(arrays[0], shapes[0], (*idx[:-1], idx[-1] + 1)) for idx in coordinates(shape)
                ]
            elif name in {"q", "k", "v"}:
                start = {"q": 0, "k": 1, "v": 2}[name] * math.prod(shape)
                result = arrays[0][start : start + math.prod(shape)]
            else:
                start = shapes[0][-1] - shape[-1] if name in {"q_shared", "kv_shared"} else 0
                result = [
                    at(arrays[0], shapes[0], (*idx[:-1], idx[-1] + start))
                    for idx in coordinates(shape)
                ]
        elif kind == "weight_view":
            rank, heads, width = shapes[0]
            if name == "w_uk":
                result = [
                    arrays[0][(r * heads + h) * width + n]
                    for h in range(heads)
                    for n in range(shape[1])
                    for r in range(rank)
                ]
            else:
                result = [
                    arrays[0][(r * heads + h) * width + width - shape[-1] + n]
                    for h in range(heads)
                    for r in range(rank)
                    for n in range(shape[-1])
                ]
        elif kind == "concat":
            result = []
            for prefix in coordinates(shape[:-1]):
                for data, dims in zip(arrays, shapes, strict=True):
                    for i in range(dims[-1]):
                        result.append(at(data, dims, (*prefix, i)))
        elif kind in {"scale", "add_scalar"}:
            value = self.scalars[node.id]
            result = [x * value if kind == "scale" else x + value for x in arrays[0]]
        elif kind in {"exp", "tanh", "sigmoid", "rsqrt"}:
            functions = {
                "exp": math.exp,
                "tanh": math.tanh,
                "sigmoid": lambda x: 1 / (1 + math.exp(-x)),
                "rsqrt": lambda x: 1 / math.sqrt(x),
            }
            result = [functions[kind](x) for x in arrays[0]]
        elif kind in {"multiply", "add", "subtract", "divide"}:
            functions = {
                "multiply": lambda a, b: a * b,
                "add": lambda a, b: a + b,
                "subtract": lambda a, b: a - b,
                "divide": lambda a, b: a / b,
            }
            right = min(1, len(inputs) - 1)  # one-operand multiply is an explicit square
            result = [
                functions[kind](
                    at(arrays[0], shapes[0], idx), at(arrays[right], shapes[right], idx)
                )
                for idx in coordinates(shape)
            ]
        elif kind in {"reduce_sum", "reduce_mean", "reduce_max"}:
            # Norm/softmax reduce the last axis; AttnRes/MoE reduce source/expert.
            axis = len(shapes[0]) - (2 if name in {"mix", "combine"} else 1)
            result = []
            for idx in coordinates(shape):
                if len(shape) == len(shapes[0]):
                    prefix = list(idx)
                else:
                    prefix = list(idx)
                    prefix.insert(axis, 0)
                values = []
                for i in range(shapes[0][axis]):
                    prefix[axis] = i
                    values.append(at(arrays[0], shapes[0], prefix))
                value = max(values) if kind == "reduce_max" else sum(values)
                result.append(value / len(values) if kind == "reduce_mean" else value)
        elif kind == "state_matvec":
            state, vector = arrays
            h, v, k = shapes[0][-3:]
            result = [
                sum(state[(head * v + row) * k + col] * vector[head * k + col] for col in range(k))
                for head in range(h)
                for row in range(v)
            ]
        elif kind == "outer_product":
            h, v, k = shape[-3:]
            result = [
                arrays[0][head * v + row] * arrays[1][head * k + col]
                for head in range(h)
                for row in range(v)
                for col in range(k)
            ]
        elif kind == "matmul":
            k, n = shapes[1]
            result = [
                sum(arrays[0][row * k + r] * arrays[1][r * n + col] for r in range(k))
                for row in range(math.prod(shapes[0][:-1]))
                for col in range(n)
            ]
        elif kind == "topk_indices":
            result = sorted(range(len(arrays[0])), key=lambda i: arrays[0][i], reverse=True)[
                : shape[-1]
            ]
        elif kind in {"gather", "gather_weights"}:
            stride = math.prod(shapes[0][1:]) if kind == "gather_weights" else 1
            result = [arrays[0][int(i) * stride + j] for i in arrays[1] for j in range(stride)]
        elif kind == "dispatch":
            result = arrays[0] * shape[-2]
        elif kind == "expert_batched_matmul":
            count, k, n = shapes[1]
            result = [
                sum(arrays[0][slot * k + r] * arrays[1][(slot * k + r) * n + col] for r in range(k))
                for slot in range(count)
                for col in range(n)
            ]
        elif kind == "batched_matmul":
            heads = shape[-2]
            result = []
            for h in range(heads):
                for col in range(shape[-1]):
                    if name in {"q_absorb", "v_expand"}:
                        k = shapes[0][-1]
                        value = sum(
                            arrays[0][h * k + r] * arrays[1][(h * k + r) * shape[-1] + col]
                            for r in range(k)
                        )
                    elif name == "qk":
                        k = shapes[0][-1]
                        value = sum(arrays[0][h * k + r] * arrays[1][col * k + r] for r in range(k))
                    elif name == "pv":
                        length = shapes[0][-1]
                        value = sum(
                            arrays[0][h * length + r] * arrays[1][r * shape[-1] + col]
                            for r in range(length)
                        )
                    else:
                        raise AssertionError(name)
                    result.append(value)
        else:
            raise AssertionError(f"test oracle does not support {kind} at {node.id}")
        assert len(result) == math.prod(shape), (node.id, len(result), shape)
        self.values[key] = result
        return result


def test_situ_emitted_graph_matches_direct_scalar_formula(small_graph):
    graph, ops, config = small_graph
    gate = graph.tensor("gate", [1, 1, 4], None, role="input")
    up = graph.tensor("up", [1, 1, 4], None, role="input")
    output = situ(ops, gate, up, config)
    prefix = ops.module + ".situ."
    scalar = {
        prefix + key: value
        for key, value in {
            "gate_scale_in": 0.25,
            "gate_scale_out": 4.0,
            "up_scale_in": 0.04,
            "up_scale_out": 25.0,
        }.items()
    }
    gates, ups = [-3.0, 0.0, 2.0, 100.0], [1.0, -2.0, 50.0, -70.0]
    expected = [
        4 * math.tanh(g / 4) / (1 + math.exp(-g)) * 25 * math.tanh(u / 25)
        for g, u in zip(gates, ups, strict=True)
    ]
    assert Interpreter(graph, {gate: gates, up: ups}, scalar).run(output) == pytest.approx(expected)
    labels = {node.id: node.label for node in graph.nodes}
    assert labels[prefix + "gate_scale_in"] == "gate / 4.0"
    assert labels[prefix + "up_scale_in"] == "up / 25.0"
    assert graph.tensors[output].compute_dtype.value is None
    assert graph.tensors[prefix + "multiply.out"].compute_dtype.value == "FP32"


@pytest.mark.parametrize("mean", [True, False])
def test_normalization_emitted_graph_matches_direct_formula(small_graph, mean):
    graph, ops, _ = small_graph
    x = graph.tensor("x", [1, 1, 2, 3], None, role="input")
    output = norm(ops, "norm", x, 0.25, weighted=True, mean=mean, fp32=True)
    values, weights = [1.0, 2.0, -3.0, 0.0, 0.0, 0.0], [2.0, 1.0, -1.0]
    prefix = ops.module + ".norm."
    expected = []
    for row in (values[:3], values[3:]):
        denominator = math.sqrt(sum(v * v for v in row) / (3 if mean else 1) + 0.25)
        expected.extend(v / denominator * w for v, w in zip(row, weights, strict=True))
    actual = Interpreter(
        graph, {x: values, prefix + "weight": weights}, {prefix + "epsilon": 0.25}
    ).run(output)
    assert actual == pytest.approx(expected)
    assert next(n.label for n in graph.nodes if n.id == prefix + "epsilon") == "归约值 + eps=0.25"


def test_stable_softmax_emitted_graph(small_graph):
    graph, ops, _ = small_graph
    x = graph.tensor("x", [1, 1, 3], None, role="input")
    output = softmax(ops, "softmax", x)
    actual = Interpreter(graph, {x: [1000.0, 1001.0, 999.0]}).run(output)
    denominator = 1 + math.e + 1 / math.e
    assert actual == pytest.approx(
        [1 / denominator, math.e / denominator, 1 / math.e / denominator]
    )
    assert sum(actual) == pytest.approx(1)


def test_attnres_uses_raw_values_and_scores_all_sources(small_graph):
    graph, ops, config = small_graph
    config = dict(config, hidden_size=2, rms_norm_eps=0.5)
    x = graph.tensor("prefix", [1, 1, 2], None, role="input")
    block = graph.tensor("block", [1, 1, 2], None, role="input")
    output = attnres(graph, ops.module, "attnres", x, [block], config, output_norm=False)
    base = ops.module + ".attnres."
    vectors, w, q = [[1.0, 2.0], [-3.0, 1.0]], [2.0, 0.5], [-0.5, 1.0]
    scores = [
        sum(a * b * c for a, b, c in zip(v, w, q, strict=True))
        / math.sqrt(sum(a * a for a in v) / 2 + 0.5)
        for v in vectors
    ]
    exps = [math.exp(s) for s in scores]
    expected = [
        sum(v[i] * e for v, e in zip(vectors, exps, strict=True)) / sum(exps) for i in range(2)
    ]
    actual = Interpreter(
        graph,
        {x: vectors[1], block: vectors[0], base + "score_norm.weight": w, base + "score_weight": q},
        {base + "score_norm.epsilon": 0.5},
    ).run(output)
    assert actual == pytest.approx(expected)


def test_kda_recurrence_emitted_graph_matches_direct_matrix_equation(small_graph):
    graph, ops, config = small_graph
    config = {
        **config,
        "linear_attn_config": {**config["linear_attn_config"], "num_heads": 1, "head_dim": 2},
    }
    x = graph.tensor("x", [1, 1, 8], None, role="input")
    meta = graph.tensor("meta", [1], None, role="input")
    kda(graph, ops.module, x, meta, config)
    base = ops.module + ".attention."
    recurrence = base + "recurrence."
    state = [[1.0, 2.0], [-1.0, 3.0]]
    q, k, v, raw, bias = [3.0, 4.0], [-2.0, 1.0], [0.5, -1.0], [0.3, -0.4], [0.2, 0.1]
    inputs = {
        base + "convolution.q.out": q,
        base + "convolution.k.out": k,
        base + "convolution.v.out": v,
        base + "gate_heads.out": raw,
        base + "b_proj.out": [0.7],
        base + "recurrent.before": sum(state, []),
        recurrence + "A_log": [0.1],
        recurrence + "dt_bias": bias,
    }
    scalars = {
        recurrence + "q_l2.epsilon": 1e-6,
        recurrence + "k_l2.epsilon": 1e-6,
        recurrence + "q_scale": 2**-0.5,
        recurrence + "gate_lower_bound": -5.0,
    }
    qn = [a / math.sqrt(25 + 1e-6) / math.sqrt(2) for a in q]
    kn = [a / math.sqrt(5 + 1e-6) for a in k]
    decay = [
        math.exp(-5 / (1 + math.exp(-math.exp(0.1) * (a + b))))
        for a, b in zip(raw, bias, strict=True)
    ]
    decayed = [[s * decay[j] for j, s in enumerate(row)] for row in state]
    delta = [
        (v[i] - sum(s * a for s, a in zip(row, kn, strict=True))) / (1 + math.exp(-0.7))
        for i, row in enumerate(decayed)
    ]
    updated = [[s + delta[i] * kn[j] for j, s in enumerate(row)] for i, row in enumerate(decayed)]
    expected = [sum(s * a for s, a in zip(row, qn, strict=True)) for row in updated]
    evaluator = Interpreter(graph, inputs, scalars)
    assert evaluator.run(recurrence + "update.out") == pytest.approx(sum(updated, []))
    assert evaluator.run(recurrence + "readout.out") == pytest.approx(expected)
    assert (
        graph.tensors[base + "recurrent_write.out"].storage_id
        == graph.tensors[base + "recurrent.before"].storage_id
    )
    assert (
        next(n for n in graph.nodes if n.id == base + "output_norm.epsilon").support
        == "unsupported"
    )


def test_latent_mla_graph_dimensions_and_weight_aliases(small_graph):
    graph, ops, config = small_graph
    x = graph.tensor("x", [1, 1, 8], None, role="input")
    meta = graph.tensor("meta", [1], None, role="input")
    mla(graph, ops.module, x, meta, 5, config)
    p = ops.module + ".attention."
    assert graph.tensors[p + "q_absorb.out"].shape.value == [1, 1, 2, 3]
    assert graph.tensors[p + "qk.out"].shape.value == [1, 1, 2, 6]
    assert graph.tensors[p + "latent_values.out"].shape.value == [1, 6, 3]
    assert graph.tensors[p + "pv.out"].shape.value == [1, 1, 2, 3]
    assert graph.tensors[p + "v_expand.out"].shape.value == [1, 1, 2, 2]
    assert (
        graph.tensors[p + "w_uv.out"].storage_id
        == graph.tensors[p + "w_uk.out"].storage_id
        == graph.tensors[p + "kv_b_weight"].storage_id
    )
    assert graph.operands[p + "pv.out"] == [p + "softmax.divide.out", p + "latent_values.out"]
    assert graph.operands[p + "q_absorb.out"] == [p + "q_nope.out", p + "w_uk.out"]
    assert "(2+2)**(-0.5)" in next(n.label for n in graph.nodes if n.id == p + "score_scale")


def test_router_emitted_graph_gathers_uncorrected_scores(small_graph):
    graph, ops, config = small_graph
    x = graph.tensor("x", [1, 1, 8], None, role="input")
    moe(graph, ops.module, x, config)
    p = ops.module + ".ffn.router."
    values = {
        p + "projection.out": [0.0, 2.0, -1.0, 1.0, -2.0],
        p + "correction_bias": [2.0, 0.0, 0.0, 0.0, 3.0],
    }
    evaluator = Interpreter(graph, values, {p + "epsilon": 1e-20, p + "scale": 1.0})
    ids = evaluator.run(p + "topk.out")
    assert ids == [4, 0]  # deliberately NOT the largest uncorrected logits
    selected = [1 / (1 + math.exp(2)), 0.5]
    assert evaluator.run(p + "scale.out") == pytest.approx([s / sum(selected) for s in selected])
    experts = ops.module + ".ffn.selected_experts."
    assert graph.tensors[experts + "gate_bank"].shape.value == [5, 4, 3]
    assert graph.tensors[experts + "gate_gather.out"].shape.value == [2, 4, 3]
    assert graph.tensors[experts + "gate_proj.out"].shape.value == [1, 1, 2, 3]
    assert graph.tensors[ops.module + ".ffn.shared.gate_proj.weight"].shape.value == [8, 6]


def test_mla_latent_path_matches_independent_expanded_attention(small_graph):
    graph, ops, config = small_graph
    x = graph.tensor("x", [1, 1, 8], None, role="input")
    metadata = graph.tensor("metadata", [1], None, role="input")
    mla(graph, ops.module, x, metadata, 1, config)
    p = ops.module + ".attention."
    # Two heads, rank 3, per-head NoPE 2 and shared 2. Rank != NoPE tests scaling.
    q = [0.1, -0.2, 0.3, 0.5, -0.4, 0.2, 0.1, -0.3]
    bank = [(i - 10) / 20 for i in range(24)]  # [3, 2, 2+2]
    old, new = [0.5, -0.3, 0.2, 0.1, -0.1], [-0.2, 0.4, 0.6, 0.3, -0.5]
    evaluator = Interpreter(
        graph,
        {
            p + "q_heads.out": q,
            p + "kv_b_weight": bank,
            p + "kv_norm.affine.out": new[:3],
            p + "kv_shared.out": new[3:],
            p + "latent_kv.before": old,
            metadata: [1.0],
        },
        {p + "score_scale": 0.5},
    )
    expected = []
    for h in range(2):
        expanded_keys, expanded_values = [], []
        for cache in (old, new):
            expanded_keys.append(
                [sum(cache[r] * bank[(r * 2 + h) * 4 + n] for r in range(3)) for n in range(2)]
                + cache[3:]
            )
            expanded_values.append(
                [sum(cache[r] * bank[(r * 2 + h) * 4 + 2 + n] for r in range(3)) for n in range(2)]
            )
        scores = [
            sum(a * b for a, b in zip(q[h * 4 : (h + 1) * 4], key, strict=True)) / 2
            for key in expanded_keys
        ]
        weights = [math.exp(s) for s in scores]
        expected.extend(
            sum(w * v[n] for w, v in zip(weights, expanded_values, strict=True)) / sum(weights)
            for n in range(2)
        )
    assert evaluator.run(p + "v_expand.out") == pytest.approx(expected)
    assert evaluator.run(p + "latent_kv_write.out") == old + new


def test_dynamic_expert_batch_matches_independent_selected_mlp_loop(small_graph):
    graph, ops, config = small_graph
    x = graph.tensor("x", [1, 1, 8], None, role="input")
    moe(graph, ops.module, x, config)
    p = ops.module + ".ffn."
    e = p + "selected_experts."
    latent = [0.2, -0.3, 0.5, 0.7]
    gate = [(i % 11 - 5) / 10 for i in range(60)]
    up = [(i % 7 - 3) / 7 for i in range(60)]
    down = [(i % 13 - 6) / 13 for i in range(60)]
    evaluator = Interpreter(
        graph,
        {
            p + "routed_down_proj.out": latent,
            p + "router.topk.out": [4, 0],
            p + "router.runtime_routing.out": [0.3, 0.7],
            e + "gate_bank": gate,
            e + "up_bank": up,
            e + "down_bank": down,
        },
        {
            e + "situ." + key: value
            for key, value in {
                "gate_scale_in": 0.25,
                "gate_scale_out": 4.0,
                "up_scale_in": 0.04,
                "up_scale_out": 25.0,
            }.items()
        },
    )
    expected = [0.0] * 4
    for expert, weight in ((4, 0.3), (0, 0.7)):
        projected_gate = [
            sum(latent[r] * gate[expert * 12 + r * 3 + c] for r in range(4)) for c in range(3)
        ]
        projected_up = [
            sum(latent[r] * up[expert * 12 + r * 3 + c] for r in range(4)) for c in range(3)
        ]
        activation = [
            4 * math.tanh(g / 4) / (1 + math.exp(-g)) * 25 * math.tanh(u / 25)
            for g, u in zip(projected_gate, projected_up, strict=True)
        ]
        for c in range(4):
            expected[c] += weight * sum(
                activation[r] * down[expert * 12 + r * 4 + c] for r in range(3)
            )
    assert evaluator.run(e + "combine.out") == pytest.approx(expected)


def test_kda_convolution_uses_raw_history_and_shifts_before_activation(small_graph):
    graph, ops, config = small_graph
    config = {
        **config,
        "linear_attn_config": {**config["linear_attn_config"], "num_heads": 1, "head_dim": 1},
    }
    x = graph.tensor("x", [1, 1, 8], None, role="input")
    meta = graph.tensor("metadata", [1], None, role="input")
    kda(graph, ops.module, x, meta, config)
    p = ops.module + ".attention."
    c = p + "convolution."
    evaluator = Interpreter(
        graph,
        {
            p + "q_proj.out": [4.0],
            p + "k_proj.out": [-2.0],
            p + "v_proj.out": [0.5],
            p + "conv_history.before": [1.0, 2.0, 3.0, 0.0, 1.0, -1.0, 2.0, -3.0, 1.0],
            c + "weight": [1.0, 2.0, 3.0, 4.0] * 3,
        },
    )
    sums = [30.0, -9.0, 1.0]
    assert evaluator.run(c + "silu.out") == pytest.approx([v / (1 + math.exp(-v)) for v in sums])
    assert evaluator.run(p + "conv_history_write.out") == [
        2.0,
        3.0,
        4.0,
        1.0,
        -1.0,
        -2.0,
        -3.0,
        1.0,
        0.5,
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_experts_per_token", 6),
        ("mla_use_output_gate", False),
        ("latent_moe_use_norm", False),
        ("moe_renormalize", False),
        ("num_expert_group", 2),
        ("activation_situ_beta", 0),
        ("activation_situ_linear_beta", math.nan),
        ("q_lora_rank", None),
        ("moe_router_activation_func", "softmax"),
        ("topk_method", "other"),
    ],
)
def test_unimplemented_config_branches_fail_instead_of_silent_omission(tiny_sources, field, value):
    config = dict(tiny_sources[4], **{field: value})
    with pytest.raises(ValueError):
        check_expansion_config(config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("use_full_rank_gate", False),
        ("gate_lower_bound", None),
        ("gate_lower_bound", math.inf),
        ("gate_lower_bound", 0),
    ],
)
def test_kda_unimplemented_gate_branches_rejected(tiny_sources, field, value):
    config = {
        **tiny_sources[4],
        "linear_attn_config": {
            **tiny_sources[4]["linear_attn_config"],
            field: value,
        },
    }
    with pytest.raises(ValueError):
        check_expansion_config(config)


def test_expansion_has_explicit_boundaries_no_whole_module_placeholders(tiny_sources):
    artifact = build(tiny_sources)
    forbidden = {
        "unexpanded.attention",
        "unexpanded.ffn",
        "unexpanded.situ",
        "unexpanded.pre_ffn",
        "unexpanded.pre_attention",
        "unexpanded.final_norm",
        "unexpanded.final_attnres",
    }
    assert not any(n.operator in forbidden for n in artifact.ir.nodes)
    assert any(n.operator == "unexpanded.cache_format" for n in artifact.ir.nodes)
    assert any(n.operator == "unexpanded.gate_format" for n in artifact.ir.nodes)
    assert WorkloadIR.model_validate(artifact.ir.model_dump()) == artifact.ir
    blocks = [t for t in artifact.ir.tensors if t.id.endswith("block_write.copy.out")]
    inputs = [t for t in artifact.ir.tensors if blocks[0].producer in t.consumers]
    assert len(inputs) == 1 and inputs[0].id.endswith("embedding.lookup.out")
