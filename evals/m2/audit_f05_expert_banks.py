"""Independently reconstruct I03 physical storage and ancestor deltas from trusted I02."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from math import prod
from pathlib import Path

SPEC = "docs/M2_F05_INTEGRATION_SPEC.md"
RULE = SPEC + "#3-唯一存储与归属"


def require(ok, context):
    if not ok:
        raise ValueError(f"F05-I03 mismatch: {context}")


def compare(previous, current):
    with (previous / "kimi3_decode.json").open(encoding="utf-8") as f:
        old = json.load(f)
    with (current / "kimi3_decode.json").open(encoding="utf-8") as f:
        new = json.load(f)
    require(
        old["analysis"]["formula_version"] == "m2-resource-9-base-weights"
        and new["analysis"]["formula_version"] == "m2-resource-10-expert-banks",
        "formula",
    )
    require(old["scenario"]["analysis_plan"].endswith("weights_v5"), "v5 only")
    ir = old["ir"]
    for before, after in (
        (old["scenario"], new["scenario"]),
        (ir["nodes"][0], new["ir"]["nodes"][0]),
    ):
        x, y = before["evidence"][-1], after["evidence"][-1]
        require(
            x["reference"] == SPEC
            and "F05-I02" in x["explanation"]
            and "F05-I03" in y["explanation"],
            "scope",
        )
        x["explanation"] = y["explanation"]
    ts = {t["id"]: t for t in new["ir"]["tensors"]}
    nodes = {n["id"]: n for n in ir["nodes"]}
    prior = {s["id"]: s for s in ir["storages"]}
    actual = {s["id"]: s for s in new["ir"]["storages"]}
    require(len(actual) == len(new["ir"]["storages"]) == 17680, "storage count")
    sizes = Counter()
    owners = set()
    added = defaultdict(set)
    for t in ir["tensors"]:
        key = t["id"]
        if t["role"] != "weight" or ".selected_experts." not in key:
            continue
        module, role = key.rsplit(".", 1)
        down = role == "down_bank"
        shape = t["shape"]["value"]
        require(shape == ([896, 3072, 3584] if down else [896, 3584, 3072]), key)
        require(prior.pop(t["storage_id"])["capacity"]["status"] == "unknown", key)
        handle = module + (".w2_weight" if down else ".w13_weight")
        packed = handle + ".storage"
        scale = handle + "_scale.storage"
        # Count both logical halves separately and combine by physical ID.
        sizes[packed] += prod(shape) // 2
        sizes[scale] += prod(shape) // 32
        new_t = ts[key]
        evidence = new_t["evidence"][-1]
        text = evidence["explanation"]
        require(
            evidence["reference"] == RULE
            and evidence["status"] == "conditional"
            and packed in text
            and scale in text
            and "INT32" in text
            and "E8M0" in text
            and "32 个值" in text
            and all(
                str(v) in text
                for v in (
                    [[896, 192, 7168], [896, 96, 3584]]
                    if down
                    else [[896, 224, 12288], [896, 112, 6144]]
                )
            ),
            key,
        )
        for field in ("stored_shape", "storage_dtype"):
            require(new_t[field]["value"] is None and "MXFP4" in new_t[field]["reason"], key)
            t[field] = new_t[field]
        t["storage_id"] = packed
        t["evidence"].append(evidence)
        (owner,) = t["consumers"]
        nodes[owner]["evidence"].append(evidence)
        owners.add(owner)
        while owner is not None:
            added[owner].update([packed, scale])
            owner = nodes[owner]["parent_id"]
    require(
        len(owners) == 276 and len(sizes) == 368 and sum(sizes.values()) == 1446456066048,
        "coverage",
    )
    require(set(prior) | set(sizes) == set(actual), "storage IDs")
    for sid, s in prior.items():
        require(actual[sid] == s, sid)
    for sid, size in sizes.items():
        s = actual[sid]
        c = s["capacity"]
        require(
            s["category"] == "weight"
            and c["status"] == "known"
            and c["unit"] == "B"
            and c["value"] == size
            and c["formula_ref"] == RULE
            and sid in c["evidence"]["explanation"]
            and str(size) in c["evidence"]["explanation"],
            sid,
        )
    ir["storages"] = new["ir"]["storages"]
    totals = {}
    for a, b in zip(old["analysis"]["metrics"], new["analysis"]["metrics"], strict=True):
        key = a["node_id"]
        if a["name"] != "resident_capacity" or key not in added:
            continue
        x, y = a["metric"], b["metric"]
        delta = sum(sizes[sid] for sid in added[key])
        if key.endswith(".selected_experts"):
            require(delta == 15722348544, key)
        total = x["known_subtotal"] + delta
        require(
            x["status"] == y["status"] == "incomplete"
            and y["value"] is None
            and y["known_subtotal"] == total
            and "w13" in y["reason"]
            and "额外副本未知" in y["reason"],
            key,
        )
        totals[key] = y
        for field in ("reason", "known_subtotal", "evidence"):
            x[field] = y[field]
    require(set(totals) == set(added), "ancestor coverage")
    old["analysis"]["formula_version"] = new["analysis"]["formula_version"]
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
            if key in owners:
                row["node_source"] += ";" + RULE
            if key in totals and row["metric"] == "resident_capacity":
                row["known_subtotal"] = str(totals[key]["known_subtotal"])
                row["reason"] = totals[key]["reason"]
                checked.add(key)
            require(row == target, (key, row["metric"]))
    require(checked == set(totals), "CSV coverage")
    scenario = new["scenario"]
    return dict(
        history=scenario["history_tokens"],
        rate=scenario["target_tokens_per_second"],
        affected_nodes=len(added),
        root_bytes=totals[scenario["id"]]["known_subtotal"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("i02", type=Path)
    parser.add_argument("i03", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.i02, args.i03), sort_keys=True))
