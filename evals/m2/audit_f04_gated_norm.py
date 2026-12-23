"""Independent F04-I02 checks against trusted same-scenario I01 or F03-C3 data."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

READ, WRITE = "logical_read", "logical_write"
ROOT = "kimi3.decode.baseline"
FORMULA = "docs/M2_F04_INTEGRATION_SPEC.md#31-kda-门控-norm"


def require(ok, message):
    if not ok:
        raise ValueError(f"F04 mismatch: {message}")


def load(directory):
    with (directory / "kimi3_decode.json").open(encoding="utf-8") as f:
        return json.load(f)


def metrics(data):
    rows = data["analysis"]["metrics"]
    result = {(row["node_id"], row["name"]): row for row in rows}
    require(len(result) == len(rows), "duplicate metrics")
    return result


def check_csv(directory, nodes, rows):
    remaining = set(rows)
    with (directory / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["node_id"], row["metric"])
            require(key in remaining, key)
            remaining.remove(key)
            node = nodes[key[0]]
            m = rows[key]["metric"]
            for field in ("label", "support", "unsupported_reason"):
                require(row[field] == (node[field] or ""), (key, field))
            for field in ("unit", "value", "status", "known_subtotal", "reason"):
                value = m[field]
                require(row[field] == ("" if value is None else str(value)), (key, field))
            require(
                row["formula"] == (m["formula_ref"] or "")
                and row["metric_source"] == m["evidence"]["reference"],
                key,
            )
    require(not remaining, "missing CSV rows")


def compare(previous, current):
    old, new = load(previous), load(current)
    require(
        old["analysis"]["formula_version"] == "m2-resource-5-mla-projection", "previous version"
    )
    require(new["analysis"]["formula_version"] == "m2-resource-6-gated-norm", "current version")
    scenario = new["scenario"]
    for key in ("id", "history_tokens", "target_tokens_per_second", "output_boundary"):
        require(scenario[key] == old["scenario"][key], key)
    require(
        scenario["analysis_plan"].endswith(".kda_conv_mla_semantics_v4")
        and new["analysis"]["completeness"] == "partial"
        and new["semantic_coverage"] == "not_verified"
        and not new["runtime_bindings"],
        "scope",
    )
    before = metrics(old)
    after = metrics(new)
    require(before.keys() == after.keys(), "metric keys")
    nodes = {n["id"]: n for n in new["ir"]["nodes"]}
    prior = {n["id"]: n for n in old["ir"]["nodes"]}
    require(nodes.keys() == prior.keys() and len(nodes) == 18392, "node set")
    tensors = {t["id"]: t for t in new["ir"]["tensors"]}
    require(tensors.keys() == {t["id"] for t in old["ir"]["tensors"]}, "tensor set")
    # Fixed snapshot: layers are zero-based. Every fourth layer and layer 92 use MLA.
    roots = [f"{ROOT}.decode.layer.{i:03d}.attention." for i in range(92) if (i + 1) % 4]
    eps = {p + "output_norm.epsilon" for p in roots}
    unsupported = {k for k, n in prior.items() if n["support"] == "unsupported"}
    require(
        len(unsupported) == 511
        and eps <= unsupported
        and {k for k, n in nodes.items() if n["support"] == "unsupported"} == unsupported - eps,
        "coverage",
    )
    width = 96 * 128 * 2
    leaves = {}
    for p in roots:
        for key in (
            "output_norm.square",
            "output_norm.reduce",
            "output_norm.epsilon",
            "output_norm.rsqrt",
            "output_norm.normalize",
            "output_norm.affine",
            "output_gate_heads",
            "output_sigmoid",
            "output_gated",
        ):
            read = (
                None
                if key == "output_norm.affine"
                else width
                if key in ("output_norm.square", "output_sigmoid")
                else 0
            )
            write = {"output_norm.rsqrt": 96 * 4, "output_gated": width}.get(key, 0)
            leaves[p + key] = {READ: read, WRITE: write}
            if key != "output_gate_heads":
                require(tensors[p + key + ".out"]["compute_dtype"]["value"] == "FP32", p + key)
        for group in (
            ("recurrence.cast_back", "output_gated", "flatten"),
            ("g_proj", "output_gate_heads"),
        ):
            for name in group:
                t = tensors[p + name + ".out"]
                require(
                    t["storage_id"] == p + group[0] + ".out.storage"
                    and t["storage_dtype"]["value"] == "BF16",
                    p + name,
                )
        require(tensors[p + "output_norm.weight"]["storage_dtype"]["value"] is None, p + "weight")
        require(
            nodes[p + "output_norm.epsilon"]["label"].endswith("eps=1e-05")
            and after[p + "output_norm.epsilon", "flops"]["metric"]["value"] == 96,
            p + "epsilon",
        )
    delta = defaultdict(int)
    for leaf, amounts in leaves.items():
        for direction, value in amounts.items():
            m = after[leaf, direction]["metric"]
            require(
                before[leaf, direction]["metric"]["status"] == "unknown", (leaf, "prior access")
            )
            require(
                m["value"] == value
                and m["status"] == ("unknown" if value is None else "known")
                and m["formula_ref"] == FORMULA,
                (leaf, direction),
            )
            parent = nodes[leaf]["parent_id"]
            while parent:
                delta[parent, direction] += value or 0
                parent = nodes[parent]["parent_id"]
    require((delta[ROOT, READ], delta[ROOT, WRITE]) == (3391488, 1722240), "root delta")
    for pair, row in after.items():
        key, name = pair
        m = row["metric"]
        base = before[pair]["metric"]
        require(row["precision"] == before[pair]["precision"] and m["unit"] == base["unit"], pair)
        if name in (READ, WRITE) and key in leaves:
            continue
        if pair in delta:
            require(base["status"] == "incomplete" and base["known_subtotal"] is not None, pair)
            known = name == WRITE and key.endswith(".output_norm")
            require(
                m["status"] == ("known" if known else "incomplete")
                and m["value" if known else "known_subtotal"]
                == base["known_subtotal"] + delta[pair],
                pair,
            )
        elif name == "resident_capacity" and key in eps:
            require(
                m["status"] == "known" and m["value"] == 0 and base["known_subtotal"] == 0, pair
            )
        else:
            for field in ("status", "value", "known_subtotal", "formula_ref"):
                require(m[field] == base[field], (pair, field))
    check_csv(current, nodes, after)
    return dict(
        leaf_count=len(leaves),
        metrics=len(after),
        history=scenario["history_tokens"],
        rate=scenario["target_tokens_per_second"],
        root={
            name: after[ROOT, name]["metric"]["known_subtotal"]
            for name in (READ, WRITE, "resident_capacity")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.previous, args.current), sort_keys=True))
