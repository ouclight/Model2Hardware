"""Check v7 vs F07-G owner-by-owner and bound all differences between modes."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from audit_f07_chain import P
from audit_f07_configuration import require

MODES = ("fused", "materialized")
SCENES = ("first", "baseline", "rate", "history", "s5758", "s5759", "s5760", "s5761")


def expected(case):
    amounts = case["owners"].copy()
    require(len(amounts) == 1947 + 24 * int(case["materialized_sigmoid"]), "owner count")
    amounts[P + "output.final_norm.square"] = amounts.pop("runtime.hidden_selection")
    copies = 0
    for key in list(amounts):
        if key.endswith(".runtime.copy_to_core"):
            target = key.removesuffix("runtime.copy_to_core") + "recurrence.cast_back"
            require(amounts.pop(key) == [24576, 24576] and amounts[target] == [0, 24576], key)
            amounts[target] = [24576, 49152]
            copies += 1
    require(copies == 69, "copies")
    return amounts


def rows(path):
    with (path / "kimi3_decode.nodes.csv").open(newline="") as f:
        yield from csv.DictReader(f)


def number(row):
    return int(row["value"] or row["known_subtotal"] or 0)


def verify(base, current, chain, scene):
    reference = scene if scene in SCENES[:4] else "baseline"
    cases = json.loads((chain / f"{reference}.json").read_bytes())["cases"]
    actual = [defaultdict(lambda: [0, 0]) for _ in MODES]
    parents = {}
    differences = {}
    for old, a, b in zip(
        rows(base / scene), *(rows(current / m / scene) for m in MODES), strict=True
    ):
        node = old["node_id"]
        field = old["metric"]
        require(all(row["node_id"] == node and row["metric"] == field for row in (a, b)), node)
        parents[node] = old["parent_id"]
        if field not in ("logical_read", "logical_write"):
            for key in ("unit", "status", "value", "known_subtotal", "formula"):
                require(old[key] == a[key] == b[key], (node, key))
            continue
        if old["kind"] == "operator":
            for values, row in zip(actual, (a, b), strict=True):
                delta = number(row) - number(old)
                if delta:
                    values[node][int(field == "logical_write")] = delta
        if number(a) != number(b):
            differences[node, field] = number(b) - number(a)
    for index, case in enumerate(cases):
        require(case["materialized_sigmoid"] is bool(index), "case order")
        require(actual[index] == expected(case), (scene, MODES[index]))
    allowed = defaultdict(int)
    for layer in (*range(3, 92, 4), 92):
        node = P + f"layer.{layer:03d}.attention.output_sigmoid"
        while node:
            for field in ("logical_read", "logical_write"):
                allowed[node, field] += 24576
            node = parents[node]
    require(allowed == differences and len(parents) == 18392, scene)
    print(scene, *(len(x) for x in actual), "leaves,", len(differences), "metric differences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("chain", type=Path)
    args = parser.parse_args()
    for scene in SCENES:
        verify(args.base, args.current, args.chain, scene)
