"""Recompute I04 deltas from trusted I03 logical shapes without product imports."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from math import prod
from pathlib import Path

SPEC = "docs/M2_F05_INTEGRATION_SPEC.md"
RULE = SPEC + "#4-每步逻辑读取"
GATED = ".attention.output_norm.affine"


def require(ok, context):
    if not ok:
        raise ValueError(f"F05-I04 mismatch: {context}")


def slices(ir):
    additions, credited = {}, {}
    for t in ir["tensors"]:
        if t["role"] != "weight":
            continue
        key = t["id"]
        shape = t["shape"]["value"]
        if key.endswith(".kv_b_weight"):
            for name, activation in (("q_absorb", 24576), ("v_expand", 98304)):
                owner = key.removesuffix("kv_b_weight") + name
                require(owner not in credited, owner)
                credited[owner] = (prod(shape), activation)
            continue
        (owner,) = t["consumers"]
        require(owner not in additions and owner not in credited, owner)
        if key.endswith((".convolution.weight", ".dt_bias", ".A_log", ".correction_bias")):
            credited[owner] = (4 * prod(shape), 0)
        elif ".selected_experts." in key:
            require(shape[0] == 896, key)
            selected = 16 * prod(shape[1:])
            additions[owner] = selected // 2 + selected // 32
        elif key.endswith(".embedding.weight"):
            additions[owner] = 2 * shape[-1]
        else:
            additions[owner] = 2 * prod(shape)
    require(len(credited) == 347 and sum(v for v, _ in credited.values()) == 648425344, "credits")
    require(
        len(additions) == 2273 and sum(additions.values()) == 136341837056,
        ("slices", sum(additions.values())),
    )
    return additions, credited


def compare(previous, current):
    with (previous / "kimi3_decode.json").open(encoding="utf-8") as f:
        old = json.load(f)
    with (current / "kimi3_decode.json").open(encoding="utf-8") as f:
        new = json.load(f)
    require(
        old["analysis"]["formula_version"] == "m2-resource-10-expert-banks"
        and new["analysis"]["formula_version"] == "m2-resource-11-weight-reads",
        "formula",
    )
    require(old["scenario"]["analysis_plan"].endswith("weights_v5"), "plan")
    old["analysis"]["formula_version"] = new["analysis"]["formula_version"]
    ir = old["ir"]
    root = old["scenario"]["id"]
    additions, credited = slices(ir)
    parents = {n["id"]: n["parent_id"] for n in ir["nodes"]}
    delta = Counter()
    for key, size in additions.items():
        while key:
            delta[key] += size
            key = parents[key]

    for before, after in zip(
        [old["scenario"], *ir["nodes"]], [new["scenario"], *new["ir"]["nodes"]], strict=True
    ):
        key = before["id"]
        if key == root or key.endswith(GATED):
            a, b = before["evidence"][-1], after["evidence"][-1]
            if key == root:
                require(
                    a["reference"] == SPEC
                    and "F05-I03" in a["explanation"]
                    and "F05-I04" in b["explanation"],
                    key,
                )
            else:
                require("共享 BF16" in b["explanation"], key)
            a["explanation"] = b["explanation"]
    children = defaultdict(list)
    for node, parent in parents.items():
        children[parent].append(node)
    previous_known = {
        m["node_id"]
        for m in old["analysis"]["metrics"]
        if m["name"] == "logical_read" and m["metric"]["status"] == "known"
    }

    def complete(node):
        if node not in delta:
            return node in previous_known
        if node in additions:
            return node.endswith((GATED, ".lm_head.projection"))
        return all(complete(child) for child in children[node])

    totals = {}
    for a, b in zip(old["analysis"]["metrics"], new["analysis"]["metrics"], strict=True):
        key = a["node_id"]
        x, y = a["metric"], b["metric"]
        if a["name"] == "logical_write" and key.endswith(GATED):
            require(x["value"] == 0 and "共享 BF16" in y["evidence"]["explanation"], key)
            x["evidence"]["explanation"] = y["evidence"]["explanation"]
        if a["name"] != "logical_read":
            continue
        prior = x["value"] if x["status"] == "known" else x["known_subtotal"]
        if key in credited:
            require(prior == sum(credited.pop(key)), key)
        if key not in delta:
            continue
        total = (prior or 0) + delta[key]
        known = complete(key)
        require(
            y["status"] == ("known" if known else "incomplete")
            and y["value"] == (total if known else None)
            and y["known_subtotal"] == (None if known else total),
            key,
        )
        if key in additions:
            ev = y["evidence"]
            text = ev["explanation"]
            require(
                ev["reference"] == y["formula_ref"] == RULE
                and ev["status"] == "conditional"
                and str(additions[key]) in text
                and y["reason"] == (None if known else text),
                key,
            )
            if ".selected_experts." in key:
                require(
                    all(token in text for token in ("scale", "16/896", "88080384", "5505024")), key
                )
            if key.endswith(".lm_head.projection"):
                require(prior == 14336, key)
            for field in ("formula_ref", "evidence"):
                x[field] = y[field]
        elif known:
            require(
                y["reason"] is None and key.endswith((".attention.output_norm", ".lm_head")), key
            )
            x["evidence"]["explanation"] = y["evidence"]["explanation"]
        for field in ("status", "value", "known_subtotal", "reason"):
            x[field] = y[field]
        totals[key] = y
    require(not credited and set(totals) == set(delta), "read coverage")
    for key in old:
        require(old[key] == new[key], key)
    require(old.keys() == new.keys(), "fields")
    checked = set()
    with (
        (previous / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as a,
        (current / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as b,
    ):
        left, right = csv.DictReader(a), csv.DictReader(b)
        require(left.fieldnames == right.fieldnames, "CSV fields")
        for row, target in zip(left, right, strict=True):
            key = row["node_id"]
            if row["metric"] == "logical_read" and key in totals:
                m = totals[key]
                for field in ("value", "known_subtotal", "reason", "status"):
                    row[field] = "" if m[field] is None else str(m[field])
                row["formula"] = m["formula_ref"]
                row["metric_source"] = m["evidence"]["reference"]
                checked.add(key)
            require(row == target, (key, row["metric"]))
    require(checked == set(totals), "CSV coverage")
    return dict(
        affected_nodes=len(delta), root_delta=delta[root], root_bytes=totals[root]["known_subtotal"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("i03", type=Path)
    parser.add_argument("i04", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.i03, args.i04), sort_keys=True))
