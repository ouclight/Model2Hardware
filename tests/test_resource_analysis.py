"""Independent tiny-count goldens and capacity/access policy tests, no upstream execution."""

import itertools
from dataclasses import replace

import pytest
from test_kimi3 import build
from test_kimi3 import tiny_sources as _tiny_sources_fixture
from test_kimi3_expansion import small_graph as _small_graph_fixture

from model2hardware.contracts import Artifact, WorkloadIR
from model2hardware.kimi3_ops import norm, situ, softmax
from model2hardware.resource_analysis import Access, AccessPlan, metric, resource_analysis
from model2hardware.resource_rules import (
    OperatorSpec,
    broadcast_shape,
    contraction_counts,
    dense_storage_bytes,
    grouped_storage_bytes,
    operator_counts,
    reduction_counts,
)

tiny_sources = _tiny_sources_fixture
small_graph = _small_graph_fixture


def rows(analysis):
    return {(row.node_id, row.name): row.metric for row in analysis.metrics}


def analyze_graph(graph):
    ir = WorkloadIR(
        nodes=graph.nodes,
        tensors=list(graph.tensors.values()),
        storages=list(graph.storages.values()),
        dependencies=[],
    )
    return rows(resource_analysis(ir, graph.operation_specs))


@pytest.mark.parametrize("heads,m,k,n", [(1, 2, 3, 4), (2, 1, 5, 3), (3, 4, 2, 1)])
def test_contraction_matches_independent_multiply_accumulate_loop(heads, m, k, n):
    macs = 0
    for _head, _row, _column in itertools.product(range(heads), range(m), range(n)):
        for _term in range(k):
            macs += 1
    assert contraction_counts("hmk,hkn->hmn", [[heads, m, k], [heads, k, n]], [heads, m, n]) == (
        macs,
        2 * macs,
    )


@pytest.mark.parametrize(
    "expression,inputs,output",
    [
        ("mk,kn", [[2, 3], [3, 4]], [2, 4]),
        ("mk,kn->mz", [[2, 3], [3, 4]], [2, 4]),
        ("mk,kn->mn", [[2, 3], [5, 4]], [2, 4]),
        ("mk,kn->mn", [[2, 3], [3, 4]], [2, 5]),
        ("hmk,hkn->hmn", [[2, 1, 3], [1, 3, 4]], [2, 1, 4]),
        ("mk,kn->mn", [[True, 3], [3, 4]], [1, 4]),
        ("mk,kn->mn", [[0, 3], [3, 4]], [0, 4]),
        ("mm,mn->mn", [[2, 2], [2, 4]], [2, 4]),
        ("mk,n->m", [[2, 3], [4]], [2]),
    ],
)
def test_invalid_or_implicit_contraction_layout_is_rejected(expression, inputs, output):
    with pytest.raises(ValueError):
        contraction_counts(expression, inputs, output)


@pytest.mark.parametrize(
    "shape,output,axes", [([2, 3, 4], [2, 3, 1], (-1,)), ([2, 3, 4], [2, 4], (1,))]
)
def test_reduction_counts_independently_enumerated(shape, output, axes):
    groups = 1
    width = 1
    for i, size in enumerate(shape):
        if i in {axis % len(shape) for axis in axes}:
            width *= size
        else:
            groups *= size
    additions = sum(1 for _group in range(groups) for _rest in range(1, width))
    assert reduction_counts(shape, output, axes) == (additions, groups)


@pytest.mark.parametrize(
    "axes,output", [((), [2, 1]), ((-3,), [2, 1]), ((1, -1), [2, 1]), ((1,), [3]), ((1,), [2, 2])]
)
def test_reduction_axes_and_output_are_checked(axes, output):
    with pytest.raises(ValueError):
        reduction_counts([2, 3], output, axes)


def test_broadcast_handles_zero_dimensions_but_not_incompatible_axes():
    assert broadcast_shape([[2, 1, 3], [4, 1]]) == [2, 4, 3]
    assert broadcast_shape([[0, 3], [1, 3]]) == [0, 3]
    with pytest.raises(ValueError):
        broadcast_shape([[2, 3], [2]])


def test_rmsnorm_and_softmax_independent_scalar_counts(small_graph):
    graph, ops, _ = small_graph
    x = graph.tensor("x", [2, 3, 4], None, role="input")
    norm(ops, "norm", x, 1e-5)
    softmax(ops, "softmax", x)
    result = analyze_graph(graph)
    # RMS: 24 squares, 6 * (3 additions + 1 division), 6 eps,
    # 24 normalization products, 24 affine products; 6 rsqrt separately.
    base = ops.module + ".norm"
    assert result[base, "flops"].value == 24 + 6 * (3 + 1) + 6 + 24 + 24
    assert result[base, "macs"].value == 0
    assert result[base + ".rsqrt", "special_operations"].value == 6
    # Softmax: subtract + (width-1) sum + divide; exp/max not FLOPs.
    base = ops.module + ".softmax"
    assert result[base, "flops"].value == 24 + 6 * 3 + 24
    assert result[base + ".max", "special_operations"].value == 18
    assert result[base + ".exp", "special_operations"].value == 24
    assert result[base, "special_operations"].value is None


def test_situ_special_functions_not_folded_into_flops(small_graph):
    graph, ops, config = small_graph
    gate = graph.tensor("gate", [1, 1, 3], None, role="input")
    up = graph.tensor("up", [1, 1, 3], None, role="input")
    situ(ops, gate, up, config)
    result = analyze_graph(graph)
    base = ops.module + ".situ"
    assert result[base, "flops"].value == 3 * (4 + 2)  # Four scales, two products.
    assert result[base, "macs"].value == 0
    for name in ("gate_tanh", "up_tanh", "gate_sigmoid", "gate_float", "up_float", "cast_back"):
        assert result[base + "." + name, "special_operations"].value == 3


def test_unknown_epsilon_preserves_support_but_not_a_known_addition_count(small_graph):
    graph, ops, _ = small_graph
    x = graph.tensor("x", [1, 2, 3], None, role="input")
    norm(ops, "norm", x, None)
    node = next(item for item in graph.nodes if item.id.endswith(".epsilon"))
    assert node.support == "unsupported"
    result = analyze_graph(graph)
    assert result[node.id, "flops"].value == 2
    spec = replace(graph.operation_specs[node.id], parameter_independent=False)
    assert operator_counts(node, spec, graph.tensors).flops is None


@pytest.mark.parametrize("history", [0, 5, 8191])
def test_generated_mla_and_expert_counts_use_correct_axes(tiny_sources, history):
    artifact = build(tiny_sources, tiny_sources[3].model_copy(update={"history_tokens": history}))
    result = rows(artifact.analysis)
    phase = artifact.scenario.id + ".decode"
    mla = phase + ".layer.003.attention"
    expected = {
        "q_absorb": 2 * 2 * 3,
        "qk": 2 * (history + 1) * 5,
        "pv": 2 * (history + 1) * 3,
        "v_expand": 2 * 3 * 2,
    }
    for name, macs in expected.items():
        assert result[mla + "." + name, "macs"].value == macs
        assert result[mla + "." + name, "flops"].value == 2 * macs
    for name in ("gate_proj", "up_proj", "down_proj"):
        node = phase + ".layer.001.ffn.selected_experts." + name
        assert result[node, "macs"].value == 2 * 4 * 3  # top=2, not resident E=5.
    kda = phase + ".layer.000.attention.recurrence"
    for name in ("prediction", "readout"):
        assert result[kda + "." + name, "macs"].value == 2 * 4 * 4
    assert result[kda + ".outer", "macs"].value == 0
    assert result[kda + ".outer", "flops"].value == 2 * 4 * 4


def test_integer_metadata_greedy_and_topk_are_not_floating_arithmetic(tiny_sources):
    artifact = build(tiny_sources)
    result = rows(artifact.analysis)
    phase = artifact.scenario.id + ".decode"
    assert result[phase + ".metadata.length", "flops"].value == 0
    assert result[phase + ".metadata.length", "special_operations"].value == 1
    assert result[phase + ".sampling.argmax", "special_operations"].value == 19
    topk = phase + ".layer.001.ffn.router.topk"
    assert result[topk, "macs"].value == result[topk, "flops"].value == 0
    assert result[topk, "special_operations"].value is None
    unknown = phase + ".metadata.addressing"
    assert result[unknown, "macs"].value is None
    assert result[unknown, "flops"].value is None


def test_counter_ignores_display_labels_and_rejects_stale_metadata(small_graph):
    graph, ops, _ = small_graph
    x = graph.tensor("x", [1, 1, 4], None, role="input")
    output = ops.projection("projection", x, 3)
    spec = graph.operation_specs[graph.tensors[output].producer]
    node = next(item for item in graph.nodes if item.id == graph.tensors[output].producer)
    before = operator_counts(node, spec, graph.tensors)
    node.label = "misleading [999,999] no formula"
    assert operator_counts(node, spec, graph.tensors) == before
    graph.tensors[output].shape.value[-1] = 9
    with pytest.raises(ValueError, match="dimensions disagree"):
        operator_counts(node, spec, graph.tensors)


def test_storage_rules_include_scale_and_reject_unstated_padding():
    assert dense_storage_bytes([2, 3], 16) == 12
    assert dense_storage_bytes([1, 0, 5], 32) == 0
    # 2 rows, each 64 x 4-bit values plus 2 one-byte group scales.
    assert grouped_storage_bytes([2, 64], value_bits=4, group_elements=32, scale_bits=8) == 68
    with pytest.raises(ValueError):
        dense_storage_bytes([2, 3], 4)
    with pytest.raises(ValueError):
        grouped_storage_bytes([2, 63], value_bits=4, group_elements=32, scale_bits=8)
    with pytest.raises(ValueError):
        grouped_storage_bytes([2, 64], value_bits=True, group_elements=32, scale_bits=8)


def synthetic_ir(payload, branches=False):
    ir = Artifact.model_validate(payload).ir
    ir.nodes[-1].operator = "matmul"
    specs = {"matmul": OperatorSpec(("x", "w"), "y", "mk,kn->mn")}
    if branches:
        other = ir.nodes[-1].model_copy(deep=True)
        other.id = "matmul2"
        ir.nodes.append(other)
        result = ir.tensors[-1].model_copy(deep=True)
        result.id, result.storage_id, result.producer = "y2", "sy2", "matmul2"
        ir.tensors.append(result)
        storage = ir.storages[-1].model_copy(deep=True)
        storage.id = "sy2"
        ir.storages.append(storage)
        ir.tensors[0].consumers.append("matmul2")
        ir.tensors[1].consumers.append("matmul2")
        specs["matmul2"] = OperatorSpec(("x", "w"), "y2", "mk,kn->mn")
    return WorkloadIR.model_validate(ir.model_dump()), specs


def test_shared_weight_capacity_union_is_not_child_sum(payload):
    ir, specs = synthetic_ir(payload, branches=True)
    result = rows(resource_analysis(ir, specs))
    assert result["matmul", "resident_capacity"].value == 24
    assert result["matmul2", "resident_capacity"].value == 24
    for ancestor in ("linear", "layer0", "decode", "synthetic"):
        assert result[ancestor, "resident_capacity"].value == 24  # Not 48, not all activations.
        assert result[ancestor, "macs"].value == 24  # Arithmetic DOES add both branches.
    # Resident metrics never pretend to include an activation/workspace peak.
    assert "不含临时峰值" in result["synthetic", "resident_capacity"].evidence.explanation


def test_unknown_capacity_propagates_and_orphan_persistent_storage_is_not_lost(payload):
    ir, specs = synthetic_ir(payload)
    storage = ir.storages[1].model_copy(deep=True)
    storage.id, storage.category = "unused-state", "persistent_state"
    storage.capacity = metric(None, "B", "test", "unverified state format")
    ir.storages.append(storage)
    result = rows(resource_analysis(ir, specs))
    assert result["matmul", "resident_capacity"].value == 24
    assert result["synthetic", "resident_capacity"].value is None
    assert result["synthetic", "resident_capacity"].known_subtotal == 24


def test_state_before_and_after_alias_is_one_resident_allocation(payload):
    ir, specs = synthetic_ir(payload)
    ir.storages[0].category = "persistent_state"
    ir.tensors[0].role = "state_input"
    ir.tensors[-1].role = "state_output"
    ir.tensors[-1].storage_id = ir.tensors[0].storage_id
    ir = WorkloadIR.model_validate(ir.model_dump())
    result = rows(resource_analysis(ir, specs))
    assert result["synthetic", "resident_capacity"].value == 24 + 8


def test_explicit_empty_access_plan_is_known_zero_not_missing_policy(payload):
    ir, specs = synthetic_ir(payload)
    plan = AccessPlan("test: operands remain in registers", "test:explicit-policy", (), ())
    result = rows(resource_analysis(ir, specs, {"matmul": plan}))
    assert result["synthetic", "logical_read"].value == 0
    assert result["synthetic", "logical_write"].value == 0
    with pytest.raises(ValueError):
        AccessPlan("", "test", (), ())


def test_accesses_are_not_storage_deduplicated_or_charged_again_for_edges(payload):
    ir, specs = synthetic_ir(payload, branches=True)
    plans = {
        key: AccessPlan(
            "test: explicitly materialized operands",
            "test:independent-byte-table",
            (Access("x", 8), Access("w", 24), Access("w", 24)),
            (Access(output, 6),),
        )
        for key, output in (("matmul", "y"), ("matmul2", "y2"))
    }
    result = rows(resource_analysis(ir, specs, plans))
    assert result["synthetic", "logical_read"].value == 2 * (8 + 24 + 24)
    assert result["synthetic", "logical_write"].value == 12
    assert result["synthetic", "resident_capacity"].value == 24
    assert result["matmul", "logical_read"].evidence.reference == "test:independent-byte-table"


def test_unknown_access_direction_does_not_erase_known_direction(payload):
    ir, specs = synthetic_ir(payload)
    plan = AccessPlan(
        "test policy",
        "test source",
        (Access("x", 8), Access("w", None, "format unknown")),
        (Access("y", 6),),
    )
    result = rows(resource_analysis(ir, specs, {"matmul": plan}))
    assert result["synthetic", "logical_read"].value is None
    assert result["synthetic", "logical_read"].known_subtotal == 8
    assert "w: format unknown" in result["matmul", "logical_read"].reason
    assert result["synthetic", "logical_write"].value == 6
    without = rows(resource_analysis(ir, specs))
    assert without["matmul", "logical_read"].value is None  # Even though all fixture dtypes exist.


def test_bad_operator_metadata_or_access_reference_fails_closed(payload):
    ir, specs = synthetic_ir(payload)
    with pytest.raises(ValueError, match="existing operators"):
        resource_analysis(ir, {"missing": specs["matmul"]})
    with pytest.raises(ValueError, match="IR edges"):
        resource_analysis(ir, {"matmul": replace(specs["matmul"], inputs=("y", "w"))})
    with pytest.raises(ValueError, match="unrelated tensor"):
        resource_analysis(
            ir, specs, {"matmul": AccessPlan("test", "test", (Access("missing", 2),), ())}
        )
    result = rows(resource_analysis(ir, {}))
    assert result["synthetic", "macs"].value is None


@pytest.mark.parametrize(
    "count,reason", [(None, None), (-1, None), (True, None), (1.0, None), (1, ""), (None, " ")]
)
def test_access_requires_nonnegative_integer_or_explicit_unknown(count, reason):
    with pytest.raises(ValueError):
        Access("test", count, reason)


def test_generated_adapter_does_not_invent_materialization_or_capacity(tiny_sources):
    artifact = build(tiny_sources)
    result = rows(artifact.analysis)
    root = artifact.scenario.id
    assert result[root, "logical_read"].value is None
    assert result[root, "logical_write"].value is None
    assert result[root, "resident_capacity"].value is None
    assert all(storage.capacity.value is None for storage in artifact.ir.storages)
    assert artifact.analysis.formula_version == "m2-resource-1"
    assert artifact.analysis.completeness == "partial"
