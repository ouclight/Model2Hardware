import math
from pathlib import Path

import pytest
from test_kimi3 import tiny_sources as _tiny

from model2hardware.contracts import WorkloadIR
from model2hardware.gated_norm_analysis import check_epsilon, check_graph, reference
from model2hardware.kimi3 import _Graph
from model2hardware.kimi3_ops import kda
from model2hardware.linear_path_sources import gated_norm_sources
from model2hardware.snapshots import load_kimi3_sources

tiny_sources = _tiny


def test_norm_default_discriminates_helper_and_class():
    assert reference([0.001], [0], [2]) == pytest.approx([1 / math.sqrt(11)])
    assert reference([0, 0], [1000, -1000], [1, 2]) == [0, 0]
    assert reference([3, -4], [0, math.log(3)], [2, 0.5]) == pytest.approx(
        [3 / math.sqrt(12.50001), -1.5 / math.sqrt(12.50001)]
    )
    assert reference([1, -1], [-1000, 1000], [1, 1]) == pytest.approx([0, -1 / math.sqrt(1.00001)])


@pytest.mark.parametrize(
    "x,g,w", [([], [], []), ([1, 2], [0], [1]), ([1], [math.inf], [1]), ([math.nan], [1], [1])]
)
def test_invalid_cases(x, g, w):
    with pytest.raises(ValueError):
        reference(x, g, w)


def test_verified_class_and_explicit_epsilon():
    receipt = gated_norm_sources()
    path = Path("sources/runtimes/vllm") / receipt["commit"] / receipt["files"][-1]["path"]
    raw = path.read_bytes()
    check_epsilon(raw)
    for source in (
        raw.replace(b"eps: float = 1e-5", b"eps: float = 1e-6"),
        raw.replace(b"eps=self.eps", b"eps=1e-6"),
    ):
        with pytest.raises(ValueError, match="epsilon"):
            check_epsilon(source)


@pytest.mark.parametrize(
    "fault", ["coverage", "shape", "operator", "missing", "duplicate", "extra"]
)
def test_norm_chain_rejects_damage(tiny_sources, fault):
    root, manifest, _, case, config = tiny_sources
    config["linear_attn_config"].update(num_heads=96, head_dim=128)
    graph = _Graph(load_kimi3_sources(root, manifest))
    graph.node(case.id, None, "test", "scenario")
    phase = graph.node(case.id + ".decode", case.id, "decode", "phase")
    layer = graph.node(phase + ".layer.000", phase, "layer", "layer_group", layers=[0])
    x = graph.tensor("x", [1, 1, 8], None, role="input")
    meta = graph.tensor("meta", [1], None, role="input")
    kda(graph, layer, x, meta, config)
    ir = WorkloadIR(
        nodes=graph.nodes,
        tensors=list(graph.tensors.values()),
        storages=list(graph.storages.values()),
        dependencies=[],
    )
    roots = [layer + ".attention"]
    check_graph(ir, roots)
    weight = graph.tensors[roots[0] + ".output_norm.weight"]
    if fault == "coverage":
        roots.clear()
    elif fault == "shape":
        weight.shape.value = [96]
    elif fault == "operator":
        next(n for n in ir.nodes if n.id.endswith(".output_sigmoid")).operator = "silu"
    elif fault == "missing":
        weight.consumers.clear()
    elif fault == "duplicate":
        weight.consumers *= 2
    else:
        graph.tensors[x].consumers.append(roots[0] + ".output_gated")
    with pytest.raises(ValueError):
        check_graph(ir, roots)
