"""Independent checks for the conditional F09-N activation schedule."""

from collections import Counter

import pytest

from evals.m2.audit_f09_lifetime import (
    backbone,
    local,
    pinned,
    splits,
    sweep,
    timeline,
    verify_edges,
)


@pytest.mark.parametrize(
    "history,k", [(0, 1), (4096, 8), (4606, 8), (4607, 16), (5759, 16), (8192, 16)]
)
def test_conditional_split_count(history, k):
    assert splits(history) == k


@pytest.mark.parametrize("materialized", [True, False])
@pytest.mark.parametrize("overlap", [True, False])
def test_all_gate_positions(materialized, overlap):
    for gate in range(10):
        ticks, spans = timeline(8, materialized, gate, overlap)
        peaks = sweep(ticks, spans)
        # Independent per-event sum from half-open windows, no event-delta accumulator.
        totals = [0] * len(ticks)
        for a, b, size in spans.values():
            for i in range(a, b):
                totals[i] += size
        assert max(totals) == peaks["all"]["bytes"]
        assert totals.index(max(totals)) == peaks["all"]["tick"]
        assert peaks["all"] == peaks["MLA"]
        base = 129024 + 233664 + 8 * 196992
        assert max(totals) == base + 14336 * (gate >= 7) + 24576 * (gate <= 7)
        assert peaks["MoE"]["bytes"] == 129024 + 311296 + 2 * 7168 + 128 + (
            36864 if overlap else 14336
        )
        assert peaks["KDA"]["bytes"] == 129024 + 246208
        assert peaks["dense"]["bytes"] == 129024 + 202752
        assert peaks["output"]["bytes"] == 327680 + 14336
        assert peaks["AttnRes"]["bytes"] == 157696
        counts = Counter(x.split(":")[-1] for x in spans)
        assert counts["sigmoid"] == 24 * materialized
        assert counts["workspace13"] == counts["workspace2"] == 92
        assert counts["mid"] == 24 and counts["recurrent_tmp"] == 69
        assert sum(group == "AttnRes" for group, _ in ticks) == 187


def test_prefix_replacement_and_last_release():
    ticks, spans = timeline(1, False, 0, False)
    edges = backbone()
    assert len(edges) == 374
    for i in range(0, 93, 12):
        source = edges[4 * i + 2]["source"]
        a, b, size = spans[source]
        assert size == 14336 and ticks[a][1].endswith(":project")
        assert ticks[b][1] == (edges[4 * i + 51]["source"] if i < 84 else "select")
    assert spans["blocks"][1] == ticks.index(("output", "select"))
    assert spans["logits"][1] == ticks.index(("output", "winner"))


@pytest.mark.parametrize("interval", [(-1, 1, 4), (0, 0, 4), (0, 2, 4), (0, 1, 0)])
def test_reject_invalid_intervals(interval):
    with pytest.raises(ValueError, match="bad"):
        sweep([("test", "tick")], {"bad": interval})


def test_mutated_handoff():
    edges = backbone()
    ts = {
        e["source"] + ".out": dict(
            producer=e["source"],
            storage_id=e["source"],
            consumers=[
                e["consumer"] + ".x"
                if j != 373
                else "kimi3.decode.baseline.decode.output.final_norm.x"
            ],
            stored_shape={"value": [1, 7168]},
            storage_dtype={"value": "BF16"},
        )
        for j, e in enumerate(edges)
    }
    verify_edges(ts, edges)
    first = ts[edges[1]["source"] + ".out"]
    for attr, value in [
        ("producer", "bad"),
        ("storage_id", edges[0]["source"]),
        ("consumers", ["bad"]),
        ("storage_dtype", {"value": "FP32"}),
        ("stored_shape", {"value": [7168]}),
    ]:
        with pytest.raises(ValueError, match="F09-N"):
            verify_edges(ts | {edges[1]["source"] + ".out": first | {attr: value}}, edges)


def test_invalid_case(tmp_path):
    with pytest.raises(ValueError, match="MLA"):
        local("MLA", 1, True, 10, False)
    path = tmp_path / "bad"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="bad"):
        pinned(path, "0" * 64)
