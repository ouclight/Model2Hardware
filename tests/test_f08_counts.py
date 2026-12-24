"""K3 operator goldens and an independent two-stage selection simulation."""

import csv
import random
from pathlib import Path

import pytest
from test_kimi3 import tiny_sources as _tiny
from test_kimi3_expansion import small_graph as _small

from model2hardware.resource_rules import operator_counts
from model2hardware.selection_counts import selection_counts

small_graph = _small
tiny_sources = _tiny
with Path("evals/m2/f08_counts.csv").open() as stream:
    CASES = list(csv.DictReader(stream, delimiter="|"))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_operator_golden(case, small_graph):
    graph, ops, _ = small_graph

    def shape(text):
        return [int(n) for n in text.split("x")]

    inputs = [
        graph.tensor(f"x{i}", shape(s), None, role="input")
        for i, s in enumerate(case["inputs"].split())
    ]
    rule = case["rule"]
    axes = case["axes"]
    out = ops.op(
        "sample",
        case["operator"],
        inputs,
        shape(case["output"]),
        "fixture",
        reason="pending" if rule == "UNKNOWN" else None,
        contraction=axes if rule == "CONTRACT" else None,
        reduction_axes=(int(axes),) if axes and rule != "CONTRACT" else None,
        integer=rule == "INTEGER",
    )
    key = graph.tensors[out].producer
    node = next(n for n in graph.nodes if n.id == key)
    got = operator_counts(node, graph.operation_specs[key], graph.tensors)
    assert got.rule == ("F-C-UNKNOWN" if rule == "UNKNOWN" else f"F-C-{rule}-1")
    expected = tuple(None if case[k] == "?" else int(case[k]) for k in ("macs", "flops", "special"))
    assert (got.macs, got.flops, got.special) == expected


def test_catalog():
    assert len(CASES) == len({c["id"] for c in CASES}) == 50
    assert len({(c["operator"], c["rule"]) for c in CASES}) == 45


@pytest.mark.parametrize(
    "scores",
    [
        list(range(896)),
        list(reversed(range(896))),
        [1] * 896,
        random.Random(8).choices(range(41), k=896),
        [0] * 768 + [5] * 128,
    ],
)
def test_two_stage_selection(scores):
    # Rank finite corrected scores, breaking ties by smaller original ID.
    values = [(score, -i) for i, score in enumerate(scores)] + [
        (-float("inf"), -i) for i in range(896, 1024)
    ]
    local, maximum, updates = [], [], []

    def select(batch):
        lanes = [batch[i::32] for i in range(32)]
        before = 0
        for lane in lanes:
            for width in (2, 4, 8):
                if width > len(lane):
                    break
                stride = width // 2
                while stride:
                    for i in range(len(lane)):
                        j = i ^ stride
                        if j > i:
                            before += 1
                            if (lane[i] < lane[j]) == (i & width == 0):
                                lane[i], lane[j] = lane[j], lane[i]
                    stride //= 2
        local.append(before)
        result = []
        for step in range(16):
            if step:
                for lane in lanes:
                    updates.append(1)
                    if lane[0] == result[-1]:
                        lane.pop(0)
                        lane.append((-float("inf"), -1024))
            winner = lanes[0][0]
            for lane in lanes[1:]:
                maximum.append(1)
                winner = max(winner, lane[0])
            result.append(winner)
        return result

    intermediate = [v for i in range(0, 1024, 256) for v in select(values[i : i + 256])]
    assert select(intermediate) == sorted(values[:896], reverse=True)[:16]
    row = selection_counts(896, 16)
    assert sum(local[:-1]) == row["worker_sort_comparisons"] == 3072
    assert local[-1] == row["merge_sort_comparisons"] == 32
    assert len(maximum) == row["logical_max_comparisons"] == 2480
    assert len(updates) == row["lane_update_equalities"] == 2400
    assert sum(local) + len(maximum) == row["conditional_order_comparisons"] == 5584
    assert row["physical_comparisons"] is None


@pytest.mark.parametrize("args", [(897, 16), (896, 8), (896.0, 16)])
def test_other_specializations_rejected(args):
    with pytest.raises(ValueError):
        selection_counts(*args)
