"""F09-J. Split coverage, stable reduction and protection of existing credits."""

from collections import defaultdict
from math import exp, log

import pytest

from evals.m2.audit_f09_mla_attention import (
    CACHE,
    PHASE,
    PROJECTION,
    check_layer,
    graph,
    split_example,
)
from tests.test_f09_remaining import metric

P = PHASE + ".layer.003.attention."


@pytest.mark.parametrize(
    "n,m,sm,splits,active",
    [
        (1, 1, 8, 1, 1),
        (1, 4097, 8, 8, 1),
        (3, 8193, 3, 6, 3),
        (4097, 4097, 8, 8, 8),
        (4097, 4097, 3, 6, 6),
        (8193, 8193, 8, 16, 16),
        (5760, 5760, 8, 16, 16),
        (5761, 5761, 8, 16, 16),
    ],
)
def test_splits(n, m, sm, splits, active):
    plan = split_example(n, m, sm)
    assert (plan["splits"], plan["active_splits"]) == (splits, active)
    assert plan["mid_requested_B"] == 196992 * splits
    assert plan["mid_written_B"] == plan["mid_read_B"] == 196992 * active
    span = plan["split_span"]
    tiles = [
        list(range(start, min(start + 32, lo + span, n)))
        for lo in range(0, n, span)
        for start in range(lo, min(lo + span, n), 32)
    ]
    assert len(tiles) == plan["tiles_per_head"]
    assert [t for tile in tiles for t in tile] == list(range(n))


@pytest.mark.parametrize("args", [(0, 1, 1), (5, 4, 3), (4, 4, 0), (True, 5, 4), (1, 2.0, 8)])
def test_split_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        split_example(*args)


@pytest.mark.parametrize("length", [1, 33, 257])
def test_split_merge_math(length):
    # Scalar value, real arithmetic only. No BF16 rounding or runtime equivalence.
    scores = [1000 + ((i * 31) % 53) for i in range(length)]
    values = [(i % 13) - 5 for i in range(length)]
    span = split_example(length, 4097, 3)["split_span"]

    def reduce_pairs(pairs):
        maximum = float("-inf")
        total = acc = 0
        for score, value in pairs:
            peak = max(maximum, score)
            old = exp(maximum - peak)
            w = exp(score - peak)
            total = total * old + w
            acc = acc * old + w * value
            maximum = peak
        return maximum + log(total), acc / total

    partials = [
        reduce_pairs(zip(scores[j : j + span], values[j : j + span], strict=True))
        for j in range(0, length, span)
    ]
    lse, latent = reduce_pairs(partials)
    weights = [exp(x - max(scores)) for x in scores]
    assert lse == pytest.approx(max(scores) + log(sum(weights)), abs=1e-10)
    assert latent == pytest.approx(
        sum(w * v for w, v in zip(weights, values, strict=True)) / sum(weights), abs=1e-10
    )


def fixture():
    ts, stores, aliases, inputs, metrics, nodes = {}, {}, {}, {}, {}, {}
    consumers = defaultdict(list)
    for role, (op, args, shape) in graph(5761).items():
        key = P + role
        nodes[key] = op
        inputs[key] = {P + a + ".out" for a in args}
        for source in inputs[key]:
            consumers[source].append(key)
        ts[key + ".out"] = dict(
            producer=key, shape=dict(value=shape), consumers=consumers[key + ".out"]
        )
        for field in ("logical_read", "logical_write"):
            metrics[key, field] = dict(
                status="known", value=0, unit="B", known_subtotal=None, formula_ref=CACHE
            )
    metrics[P + "cache_read", "logical_read"] = metric(5761 * 1152 + 12)
    for field in ("logical_read", "logical_write"):
        metrics[P + "q_concat", field]["value"] = 110592
    metrics[P + "qk", "logical_read"]["value"] = 110592
    metrics[P + "pv", "logical_write"]["value"] = 98496
    for role, k in (("qk", 576), ("pv", 512)):
        key = P + role
        tid = key + ".out"
        sid = tid + ".storage"
        ts[tid].update(
            storage_id=sid,
            stored_shape=dict(value=None),
            storage_dtype=dict(value=None),
            compute_dtype=dict(value=None),
            accumulation_dtype=dict(value=None),
        )
        aliases[sid] = {tid}
        stores[sid] = dict(category="activation", capacity=dict(status="unknown"))
        metrics[key, "macs"] = metric(96 * 5761 * k, True)
        metrics[key, "flops"] = {**metric(192 * 5761 * k, True), "unit": "FLOPs"}
    consumers[P + "pv.out"].append(P + "v_expand")
    inputs[P + "v_expand"] = {P + "pv.out", P + "w_uv.out"}
    for role, k in (("q_absorb", 512), ("q_shared", 64), ("v_expand", 128)):
        ts[P + role + ".out"] = dict(
            storage_dtype=dict(value="BF16"), stored_shape=dict(value=[96, k])
        )
    for field, value in (("logical_read", 12681216), ("logical_write", 24576)):
        metrics[P + "v_expand", field] = dict(
            status="known", value=value, unit="B", known_subtotal=None, formula_ref=PROJECTION
        )
    return ts, stores, aliases, inputs, metrics, nodes


def test_outputs():
    q, v = check_layer(3, 5761, *fixture())
    assert q["conditional_dtype"] is q["stored_shape"] is None
    assert q["standalone_payload_B"] == q["existing_write_B"] == 0
    assert v["conditional_dtype"] == "BF16" and v["standalone_payload_B"] == 98304
    assert v["existing_write_B"] - v["standalone_payload_B"] == v["separate_lse_B"] == 192


@pytest.mark.parametrize(
    "fault",
    ["alias", "lse", "split", "duplicate", "page", "extra", "shape", "qtype", "cast", "softmax"],
)
def test_invalid_boundary(fault):
    args = fixture()
    ts, _, aliases, inputs, m, _ = args
    if fault == "alias":
        aliases[P + "pv.out.storage"].add("lse")
    elif fault == "lse":
        m[P + "v_expand", "logical_read"]["value"] += 192
    elif fault == "split":
        m[P + "pv", "logical_write"]["value"] += 196992
    elif fault == "duplicate":
        m[P + "qk", "logical_write"]["value"] = 96 * 5761 * 4
    elif fault == "page":
        m[P + "cache_read", "logical_read"]["known_subtotal"] -= 4
    elif fault == "extra":
        inputs[P + "pv"].add("lse")
    elif fault == "shape":
        ts[P + "pv.out"]["shape"]["value"][-1] = 513
    elif fault == "qtype":
        ts[P + "qk.out"]["storage_dtype"]["value"] = "FP32"
    elif fault == "cast":
        ts[P + "q_shared.out"]["storage_dtype"]["value"] = "FP16"
    else:
        inputs[P + "softmax.divide"].clear()
    with pytest.raises(ValueError):
        check_layer(3, 5761, *args)
