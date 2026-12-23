"""Independent F05-I02 differential checks from the I01 graph. No product imports."""

import argparse
import csv
import json
from collections import defaultdict
from math import prod
from pathlib import Path

SPEC = "docs/M2_F05_INTEGRATION_SPEC.md"
RULE = SPEC + "#3-唯一存储与归属"


def require(ok, label):
    if not ok:
        raise ValueError(f"F05-I02 mismatch: {label}")


def ordinary(phase, tensors):
    """Derive member orientations, packing order and widths from the previous logical graph."""
    groups = {}
    for i in range(93):
        layer = f"{phase}.layer.{i:03d}."
        a = layer + "attention."
        if a + "q_proj.weight" in tensors:
            groups[a + "in_proj_qkvgfab.weight"] = [
                a + s + ".weight"
                for s in ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj")
            ]
        else:
            groups[a + "fused_qkv_a_g_proj.weight"] = [
                a + s + ".weight" for s in ("q_a_proj", "kv_a_proj", "g_proj")
            ]
        f = layer + "ffn." + ("shared." if i else "")
        groups[f + "gate_up_proj.weight"] = [f + "gate_proj.weight", f + "up_proj.weight"]
    members = {k for group in groups.values() for k in group}
    for key, t in tensors.items():
        if (
            t["role"] == "weight"
            and t["storage_dtype"]["value"] is None
            and ".selected_experts." not in key
            and key not in members
        ):
            groups[key] = [key]
    for suffix in ("norm", "proj"):
        groups[f"language_model.model.layers.0.self_attention_res_{suffix}.weight"] = []
    sizes = {}
    mapping = {}
    for bank, keys in groups.items():
        sid = bank + ".storage"
        offset = 0
        size = 0
        for key in keys:
            t = tensors[key]
            logical = t["shape"]["value"]
            shape = logical
            if key.endswith(".score_weight"):
                shape = [1, 7168]
            elif len(logical) == 2 and key != phase + ".embedding.weight":
                shape = logical[::-1]
            require(key not in mapping and t["storage_id"] == key + ".storage", key)
            mapping[key] = (sid, offset, shape)
            size += prod(logical) * 2
            offset += shape[0]
        sizes[sid] = size if keys else 7168 * 2
    require(
        len(groups) == 1513 and len(mapping) == 1997 and sum(sizes.values()) == 112861089024,
        "ordinary weights",
    )
    return mapping, sizes


def compare(previous, current):
    with (previous / "kimi3_decode.json").open(encoding="utf-8") as f:
        old = json.load(f)
    with (current / "kimi3_decode.json").open(encoding="utf-8") as f:
        new = json.load(f)
    require(
        old["analysis"]["formula_version"] == "m2-resource-8-decode-output"
        and new["analysis"]["formula_version"] == "m2-resource-9-base-weights",
        "formula",
    )
    require(old["scenario"]["analysis_plan"].endswith("weights_v5"), "v5 only")
    for before, after in [
        (old["scenario"], new["scenario"]),
        (old["ir"]["nodes"][0], new["ir"]["nodes"][0]),
    ]:
        x, y = before["evidence"][-1], after["evidence"][-1]
        require(
            x["reference"] == SPEC
            and "F05-I01" in x["explanation"]
            and "F05-I02" in y["explanation"],
            "scope",
        )
        x["explanation"] = y["explanation"]
    ir = old["ir"]
    ts = {t["id"]: t for t in ir["tensors"]}
    parents = {n["id"]: n["parent_id"] for n in ir["nodes"]}
    phase = old["scenario"]["id"] + ".decode"
    mapping, sizes = ordinary(phase, ts)
    added = defaultdict(set)

    def attach(node, sid):
        while node is not None:
            added[node].add(sid)
            node = parents[node]

    for t in new["ir"]["tensors"]:
        key = t["id"]
        if key not in mapping:
            continue
        sid, start, shape = mapping[key]
        evidence = t["evidence"][-1]
        require(
            evidence["reference"] == RULE
            and sid in evidence["explanation"]
            and f"[{start}, {start + shape[0]})" in evidence["explanation"],
            key,
        )
        ts[key].update(
            storage_id=sid,
            stored_shape=dict(value=shape, reason=None),
            storage_dtype=dict(value="BF16", reason=None),
        )
        ts[key]["evidence"].append(evidence)
        (owner,) = ts[key]["consumers"]
        attach(owner, sid)
    kept = {s["id"]: s for s in ir["storages"] if s["id"].removesuffix(".storage") not in mapping}
    actual = {s["id"]: s for s in new["ir"]["storages"]}
    require(
        len(actual) == len(new["ir"]["storages"]) == 17588
        and set(actual) == set(kept) | set(sizes),
        "storage set",
    )
    for sid, s in kept.items():
        require(s == actual[sid], sid)
    for sid, size in sizes.items():
        s = actual[sid]
        c = s["capacity"]
        require(
            s["category"] == "weight"
            and c["status"] == "known"
            and c["unit"] == "B"
            and c["value"] == size
            and c["formula_ref"] == RULE
            and c["evidence"]["status"] == "conditional"
            and sid in c["evidence"]["explanation"],
            sid,
        )
        if sid.startswith("language_model."):
            attach(phase + ".layer.000", sid)
    ir["storages"] = new["ir"]["storages"]
    totals = {}
    for a, b in zip(old["analysis"]["metrics"], new["analysis"]["metrics"], strict=True):
        k = a["node_id"]
        if a["name"] != "resident_capacity" or k not in added:
            continue
        before, after = a["metric"], b["metric"]
        expected = (before["value"] or before["known_subtotal"] or 0) + sum(
            sizes[v] for v in added[k]
        )
        require(
            before["status"] == "incomplete"
            and after["status"] == "incomplete"
            and after["value"] is None
            and after["known_subtotal"] == expected
            and "额外驻留副本未知" in after["reason"],
            k,
        )
        totals[k] = expected
        for field in ("reason", "known_subtotal", "evidence"):
            before[field] = after[field]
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
        for r, s in zip(left, right, strict=True):
            k = r["node_id"]
            if r["metric"] == "resident_capacity" and k in totals:
                r["known_subtotal"] = str(totals[k])
                require("额外驻留副本未知" in s["reason"], k)
                r["reason"] = s["reason"]
                checked.add(k)
            require(r == s, (k, r["metric"]))
    require(checked == set(totals), "CSV coverage")
    return dict(
        history=new["scenario"]["history_tokens"],
        rate=new["scenario"]["target_tokens_per_second"],
        affected_nodes=len(added),
        root_bytes=totals[new["scenario"]["id"]],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("i01", type=Path)
    parser.add_argument("i02", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.i01, args.i02), sort_keys=True))
