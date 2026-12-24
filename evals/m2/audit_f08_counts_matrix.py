"""Cross-check F08-E exports with small scalar enumeration and no product imports."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path


def coordinates(shape):
    return list(itertools.product(*(range(n) for n in shape)))


def expected(row):
    """Count explicit scalar events in each tiny fixture, including shared axes."""
    ins = [tuple(map(int, s.split("x"))) for s in row["inputs"].split()]
    out = tuple(map(int, row["output"].split("x")))
    points = coordinates(out)
    op = row["operator"]
    if op.startswith("unexpanded."):
        return None, None, None
    if op == "topk_indices":
        return 0, 0, None
    if op in ("matmul", "expert_batched_matmul", "state_matvec", "batched_matmul"):
        names, result = row["axes"].split("->")
        a, b = names.split(",")
        work = Counter()
        for left, right in itertools.product(coordinates(ins[0]), coordinates(ins[1])):
            x = dict(zip(a, left, strict=True))
            y = dict(zip(b, right, strict=True))
            if all(x[k] == y[k] for k in x.keys() & y.keys()):
                work[tuple((x | y)[k] for k in result)] += 1
        assert set(work) == set(points)
        return work.total(), work.total() * 2, 0
    if op.startswith("reduce_") or op == "argmax":
        axis = int(row["axes"]) % len(ins[0])
        groups = Counter(p[:axis] + p[axis + 1 :] for p in coordinates(ins[0]))
        assert len(groups) == len(points)
        pairs = sum(len(range(1, n)) for n in groups.values())
        if op in ("reduce_max", "argmax"):
            return 0, 0, pairs
        return 0, pairs + (len(points) if op == "reduce_mean" else 0), 0
    if op in ("exp", "tanh", "sigmoid", "cast", "rsqrt") or row["id"] == "length":
        return 0, 0, len(points)
    if op in (
        "add",
        "elementwise_add",
        "add_scalar",
        "subtract",
        "multiply",
        "divide",
        "scale",
        "outer_product",
    ):
        return 0, len(points), 0
    assert row["rule"] == "MOVE"
    return 0, 0, 0


def check(directory):
    fixture = Path("evals/m2/f08_counts.csv")
    with fixture.open() as stream:
        cases = {r["id"]: r for r in csv.DictReader(stream, delimiter="|")}
    assert len(cases) == 50
    for case in cases.values():
        counts = tuple(
            None if case[k] == "?" else int(case[k]) for k in ("macs", "flops", "special")
        )
        assert counts == expected(case), case["id"]
    seen = set()
    hashes = set()
    base = directory / "fused/baseline"
    with (base / "fixtures.csv").open() as stream:
        reference = {r["node_id"]: r for r in csv.DictReader(stream)}
    assert len(reference) == 16195
    for mode, name in itertools.product(
        ("fused", "materialized"), ("first", "baseline", "history", "rate")
    ):
        path = directory / mode / name
        report = json.loads((path / "counts.json").read_bytes())
        assert report["scope"] == "F08-E" and report["product_updated"] is False
        checked = report["verified"]
        assert (checked["mode"], checked["case"]) == (mode, name)
        hashes.add(checked["artifact_sha256"])
        assert report["fixture_sha256"] == hashlib.sha256(fixture.read_bytes()).hexdigest()
        assert report["product_topk_special_operations"] is None
        with (path / "fixtures.csv").open() as stream:
            links = list(csv.DictReader(stream))
        assert len(links) == len(reference) and {r["node_id"] for r in links} == reference.keys()
        assert (
            Counter(r["scope"] for r in links)
            == report["coverage"]
            == {"operator_example": 15754, "unknown_guard": 349, "conditional_selection": 92}
        )
        assert Counter(r["fixture"] for r in links) == report["fixture_hits"]
        assert len({(r["operator"], r["rule"]) for r in links}) == 45
        changes = 0
        for r in links:
            key = r["node_id"]
            case = cases[r["fixture"]]
            seen.add(case["id"])
            assert r["operator"] == case["operator"]
            assert r["rule"] == "F-C-" + case["rule"] + ("" if case["rule"] == "UNKNOWN" else "-1")
            assert r["test"] == f"tests/test_f08_counts.py::test_operator_golden[{case['id']}]"
            if reference[key] != r:
                assert name == "first" and key.endswith(".attention.softmax.max")
                assert case["id"] == "first" and reference[key]["fixture"] == "max"
                changes += 1
        assert changes == (24 if name == "first" else 0)
        with (path / "selection.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 92 and {r["node_id"] for r in rows} == {
            r["node_id"] for r in links if r["fixture"] == "topk"
        }
        for r in rows:
            assert r["product_special_operations"] == r["physical_comparisons"] == ""
            values = {k: int(v) for k, v in r.items() if k != "node_id" and v}
            assert values == dict(
                worker_warps=4,
                merge_warps=1,
                padding_candidates=128,
                worker_sort_comparisons=3072,
                merge_sort_comparisons=32,
                warp_max_calls=80,
                logical_max_comparisons=2480,
                conditional_order_comparisons=5584,
                lane_update_equalities=2400,
                sm100_plus_u32_redux_calls=160,
                sm100_plus_high_word_equalities=2560,
            )
        assert report["conditional_order_comparisons"] == 513728
    assert seen == cases.keys() and len(hashes) == 8
    for mode in ("fused", "materialized"):
        for file in ("counts.json", "fixtures.csv", "selection.csv"):
            assert (directory / mode / "repeat" / file).read_bytes() == (
                directory / mode / "baseline" / file
            ).read_bytes()
    return dict(
        inputs=len(hashes),
        fixtures=len(seen),
        leaves_per_input=len(reference),
        repeated_baselines=2,
        product_updated=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    if not __debug__:
        raise RuntimeError("assertions required")
    print(json.dumps(check(parser.parse_args().directory), indent=2))
