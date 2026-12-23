"""Independent F04-B numeric cases and negative tests on a synthetic MoE layer."""

import heapq
import math
from dataclasses import replace

import pytest
from test_kimi3 import tiny_sources as _tiny

from model2hardware.checkpoint import Checkpoint, WeightEntry
from model2hardware.contracts import WorkloadIR
from model2hardware.kimi3 import _Graph
from model2hardware.kimi3_ops import moe
from model2hardware.linear_path_sources import routing_kernel_sources
from model2hardware.routing_semantics import check_layers, route_example
from model2hardware.snapshots import load_kimi3_sources

tiny_sources = _tiny


@pytest.mark.parametrize("fused", [True, False])
def test_bias_only_changes_selection(fused):
    result = route_example([math.log(3), 0, -math.log(3)], [0, 0, 1], 2, fused=fused)
    # Corrected scores 3/4, 1/2, 5/4. Expert 2 wins but receives only 1/4.
    assert dict(zip(result["ids"], result["weights"], strict=True)) == pytest.approx(
        {0: 0.75, 2: 0.25}
    )


def test_real_width_cutoff_tie():
    bias = [0.0] * 896
    bias[-1] = 1
    cuda = route_example([0.0] * 896, bias, 16, fused=True)
    assert cuda["ids"] == [895, *range(15)]
    assert cuda["weights"] == [0.0625] * 16
    other = route_example([0.0] * 896, bias, 16, fused=False)
    assert other["required"] == [895] and other["tied"] == list(range(895))
    assert other["ids"] is None and other["weights"] is None


def test_signed_zero_and_equal_corrected_different_weights():
    x = [0, math.log(3), 0]
    bias = [-0.5, -0.75, -0.5]
    assert route_example(x, bias, 2, fused=True)["ids"] == [0, 1]
    assert route_example(x, bias, 2, fused=True)["weights"] == pytest.approx([0.4, 0.6])
    assert route_example(x, bias, 2, fused=False)["status"] == "cutoff_tie"


def test_zero_sum_and_saturation():
    x = [-1000.0] * 16
    assert route_example(x, [0.0] * 16, 16, fused=True)["weights"] == [0.0] * 16
    assert route_example(x, [0.0] * 16, 16, fused=False)["status"] == "zero_over_zero"
    x = [-30.0, -30.0]
    assert route_example(x, [0, 0], 2, fused=True)["weights"] == [0, 0]
    assert route_example(x, [0, 0], 2, fused=False)["weights"] == pytest.approx([0.5, 0.5])


def test_nonfinite_and_padding():
    x = [math.nan, math.inf, -math.inf, 0]
    assert route_example(x, [0, 0, 0, math.nan], 2, fused=True) == {
        "ids": [None, None],
        "weights": [0.5, 0.5],
        "status": "all_invalid",
    }
    assert route_example(x, [0] * 4, 2, fused=True) == {
        "ids": [3, None],
        "weights": [1.0, 0.0],
        "status": "partial_invalid",
    }
    assert route_example(x, [0] * 4, 2, fused=False)["status"] == "nonfinite_unverified"
    assert route_example(x, [0] * 4, 2, fused=True, padded=True) == {
        "ids": [-1, -1],
        "weights": [0.0, 0.0],
        "status": "padding",
    }


@pytest.mark.parametrize("k", [0, True, 33, 1.5])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        route_example([0] * 896, [0] * 896, k, fused=True)


def test_routing_receipt():
    files = routing_kernel_sources()["files"]
    assert {"vllm/envs.py", "csrc/moe/moeTopKFuncs.cuh", "csrc/moe/grouped_topk_kernels.cu"} <= {
        f["path"] for f in files
    }


@pytest.mark.parametrize(
    "fault",
    [
        "corrected_gather",
        "wrong_shape",
        "cross_slot",
        "renormalize",
        "header",
        "coverage",
        "different_gate_input",
    ],
)
def test_router_contract(tiny_sources, fault):
    root, manifest, _, case, config = tiny_sources
    src = load_kimi3_sources(root, manifest)
    graph = _Graph(src)
    config.update(num_experts=896, num_experts_per_token=16, hidden_size=7168)
    graph.node(case.id, None, "test", "scenario")
    phase = graph.node(case.id + ".decode", case.id, "decode", "phase")
    layer = graph.node(phase + ".layer.001", phase, "layer", "layer_group", layers=[1])
    x = graph.tensor("x", [1, 1, 7168], None, role="input")
    moe(graph, layer, x, config)
    ir = WorkloadIR(
        nodes=graph.nodes,
        tensors=list(graph.tensors.values()),
        storages=list(graph.storages.values()),
        dependencies=[],
    )
    entries = {}
    for key, shape, dtype, size in (
        ("weight", (896, 7168), "BF16", 896 * 7168 * 2),
        ("e_score_correction_bias", (896,), "F32", 3584),
    ):
        name = "language_model.model.layers.1.block_sparse_moe.gate." + key
        entries[name] = WeightEntry(name, shape, dtype, 0, size, "fixture")
    ck = Checkpoint(
        entries, {"fixture": src.snapshot.files[0]}, sum(e.nbytes for e in entries.values())
    )
    indices = [1]
    assert check_layers(ir, phase, ck, indices)[0]["layer"] == 1
    r = layer + ".ffn.router."
    if fault == "corrected_gather":
        graph.tensors[r + "sigmoid.out"].consumers.remove(r + "gather")
        graph.tensors[r + "corrected.out"].consumers.append(r + "gather")
    elif fault == "wrong_shape":
        graph.tensors[r + "topk.out"].shape.value = [1, 1, 15]
    elif fault == "cross_slot":
        graph.tensors[r + "topk.out"].consumers.pop()
    elif fault == "renormalize":
        next(n for n in ir.nodes if n.id == r + "renormalize").operator = "multiply"
    elif fault == "different_gate_input":
        graph.tensors[x].consumers.remove(layer + ".ffn.routed_down_proj")
    elif fault == "header":
        entries[name] = replace(entries[name], dtype="BF16")
    else:
        indices.clear()
    with pytest.raises(ValueError):
        check_layers(ir, phase, ck, indices)


def test_four_worker_merge_at_real_width():
    # Exact scores 0.5 and 0.75. Biases create ties across the worker boundaries.
    logits = [math.log(3) if i % 2 else 0.0 for i in range(896)]
    biases = [0.25 if i % 2 == 0 else 0.0 for i in range(896)]
    for i in (255, 256, 511, 512, 767, 768, 895):
        biases[i] += 1.0
    candidates = []
    for start in range(0, 896, 256):
        local = [
            (biases[i] + (0.75 if i % 2 else 0.5), -i) for i in range(start, min(start + 256, 896))
        ]
        candidates.extend(heapq.nlargest(16, local))
    winners = [-neg_id for _, neg_id in heapq.nlargest(16, candidates)]
    assert winners == [255, 256, 511, 512, 767, 768, 895, *range(9)]
    result = route_example(logits, biases, 16, fused=True)
    assert result["ids"] == winners
    unscaled = [3 if i % 2 else 2 for i in winners]
    assert result["weights"] == pytest.approx([w / sum(unscaled) for w in unscaled])
