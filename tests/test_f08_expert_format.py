"""F08-I02 selected Marlin operands and group accounting."""

from dataclasses import replace
from types import SimpleNamespace as Obj

import pytest
from test_kimi3 import tiny_sources as _tiny
from test_kimi3_expansion import small_graph as _small

from model2hardware.expert_format import apply_formats, check_role
from model2hardware.resource_rules import OperatorSpec, operator_counts
from model2hardware.weight_reads import WeightRead

small_graph = _small
tiny_sources = _tiny


@pytest.mark.parametrize(
    "shape,width",
    [
        ([2, 32, 3], 32),
        ([1, 64, 1], 32),
        ([1, 3, 32], 32),
        ([2, 32, 3], 16),
        ([2, 32, 3], None),
        ([32, 32], 32),
        ([0, 32, 2], 32),
    ],
)
def test_group_decode(small_graph, shape, width):
    graph, ops, _ = small_graph
    x = graph.tensor("encoded", shape, None, role="input")
    out = ops.op("decode", "mxfp4_group_decode", [x], shape, "fixture")
    key = graph.tensors[out].producer
    node = next(n for n in graph.nodes if n.id == key)
    spec = replace(graph.operation_specs[key], mxfp4_group_size=width)
    if width != 32 or len(shape) != 3 or shape[1] % 32 or not shape[0]:
        with pytest.raises(ValueError, match="MXFP4"):
            operator_counts(node, spec, graph.tensors)
        return
    count = operator_counts(node, spec, graph.tensors)
    expected = sum(1 for _ in range(shape[0]) for _ in range(shape[1]) for _ in range(shape[2]))
    assert (count.macs, count.flops, count.special, count.rule) == (
        0,
        expected,
        expected,
        "F-C-MXFP4-1",
    )
    graph.tensors[out].shape.value = [1, 32, 5]
    with pytest.raises(ValueError, match="MXFP4"):
        operator_counts(node, spec, graph.tensors)


@pytest.mark.parametrize(
    "error", ["cross", "scale", "alias", "dtype", "shape", "consumer", "control", "contract"]
)
def test_expert_boundary(error):
    root = "phase.layer.001.ffn.selected_experts."
    g, f, p = (root + "gate_" + s for s in ("gather", "format", "proj"))
    a = root + "dispatch.out"
    nodes = {key: Obj(parent_id=root[:-1]) for key in (g, f, p)}
    nodes[f].__dict__.update(
        support="unsupported",
        operator="unexpanded.gate_format",
        label="pending",
        unsupported_reason="pending",
    )
    nodes[p].__dict__.update(operator="expert_batched_matmul", support="represented")
    specs = {
        g: OperatorSpec((root + "gate_bank", "phase.layer.001.ffn.router.topk.out"), g + ".out"),
        f: OperatorSpec((g + ".out",), f + ".out"),
        p: OperatorSpec((a, f + ".out"), p + ".out", "btek,ekn->bten"),
    }
    attached = {key: {*s.inputs, s.output} for key, s in specs.items()}
    reads = {
        g: WeightRead(
            "expert",
            root + "w13_weight.storage",
            88080384,
            root + "w13_weight_scale.storage",
            5505024,
        )
    }
    tensors = {a: Obj(producer=root + "dispatch", shape=Obj(value=[1, 1, 16, 3584]))}
    for key, shape, target in [
        (f, [16, 3584, 3072], p),
        (p, [1, 1, 16, 3072], root + "situ.gate_float"),
    ]:
        tensors[key + ".out"] = Obj(
            id=key + ".out",
            producer=key,
            shape=Obj(value=shape),
            consumers=[target],
            storage_id=key + ".out.storage",
            role="intermediate",
            compute_dtype=Obj(value=None),
            accumulation_dtype=Obj(value=None),
            storage_dtype=Obj(value=None),
            stored_shape=Obj(value=None),
        )
    args = (root, "gate", nodes, tensors, specs, reads, attached)
    check_role(*args)
    operand = tensors[f + ".out"]
    if error == "cross":
        specs[f] = replace(specs[f], inputs=(root + "up_gather.out",))
    elif error == "scale":
        reads[g] = replace(reads[g], scale=0)
    elif error == "alias":
        operand.storage_id = reads[g].storage
    elif error == "dtype":
        operand.compute_dtype.value = "U8"
    elif error == "shape":
        operand.shape.value = [16, 3072, 3584]
    elif error == "consumer":
        operand.consumers.append(root + "up_proj")
    elif error == "control":
        attached[f].add(a)
    else:
        specs[p] = replace(specs[p], contraction=None)
    with pytest.raises(ValueError, match="expert"):
        check_role(*args)


def test_missing_region():
    with pytest.raises(ValueError, match="missing"):
        apply_formats("phase", {}, {}, {}, {}, {}, set())
