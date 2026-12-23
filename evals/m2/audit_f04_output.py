"""Independent I04 leaf, ancestor and cumulative checks against trusted I03 and v3 exports."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from audit_f04_gated_norm import READ, ROOT, WRITE, check_csv, load, metrics, require

FORMULA = "docs/M2_F04_INTEGRATION_SPEC.md#33-输出链"
P = ROOT + ".decode."
NORM = P + "output.final_norm."
HEAD = P + "lm_head.projection"
POST = P + "logits_processing.unexpanded"
SAMPLE = P + "sampling.argmax"
CAP = "resident_capacity"


def check_cumulative(base, scenario, current):
    data = load(base)
    require(data["analysis"]["formula_version"] == "m2-resource-5-mla-projection", "expected v3")
    for k in ("id", "history_tokens", "target_tokens_per_second", "output_boundary"):
        require(scenario[k] == data["scenario"][k], k)
    prior = metrics(data)
    for name, delta in (
        (READ, 69 * 49152 + 92 * 7168 + 357000),
        (WRITE, 69 * (24576 + 96 * 4) + 92 * 128 + 343944),
        (CAP, 0),
        ("macs", 0),
        ("flops", 0),
    ):
        m = current[ROOT, name]["metric"]
        require(
            m["value"] is None
            and m["status"] == "incomplete"
            and m["known_subtotal"] == prior[ROOT, name]["metric"]["known_subtotal"] + delta,
            name,
        )


def compare(base, previous, current):
    old, new = load(previous), load(current)
    scenario = new["scenario"]
    require(old["analysis"]["formula_version"] == "m2-resource-7-grouped-routing", "expected I03")
    require(
        new["analysis"]["formula_version"] == "m2-resource-8-decode-output"
        and scenario["analysis_plan"].endswith(".kda_conv_mla_semantics_v4")
        and new["analysis"]["completeness"] == "partial"
        and not new["runtime_bindings"]
        and new["semantic_coverage"] == "not_verified",
        "scope",
    )
    for k in scenario.keys() - {"evidence"}:
        require(old["scenario"][k] == scenario[k], k)
    nodes = {n["id"]: n for n in new["ir"]["nodes"]}
    prior = {n["id"]: n for n in old["ir"]["nodes"]}
    require(len(nodes) == 18392 and prior.keys() == nodes.keys(), "node set")
    require(
        nodes[POST]["operator"] == "identity"
        and nodes[POST]["support"] == "represented"
        and prior[POST]["support"] == "unsupported",
        "passthrough",
    )
    for k, n in nodes.items():
        require(n["parent_id"] == prior[k]["parent_id"], k)
        if k != POST:
            require(all(n[f] == prior[k][f] for f in ("support", "operator")), k)
    require(sum(n["support"] == "unsupported" for n in nodes.values()) == 349, "unsupported")
    require(old["ir"]["dependencies"] == new["ir"]["dependencies"], "dependencies")
    require(
        [s for s in old["ir"]["storages"] if s["id"] != POST + ".out.storage"]
        == new["ir"]["storages"],
        "storage",
    )
    changed = {
        P + "final_attnres.cast_back.out",
        NORM + "affine.out",
        HEAD + ".out",
        POST + ".out",
        SAMPLE + ".out",
    }
    tensors = {t["id"]: t for t in new["ir"]["tensors"]}
    require(len(tensors) == len(old["ir"]["tensors"]), "tensor count")
    for t in old["ir"]["tensors"]:
        key = t["id"]
        u = tensors[key]
        for field in (
            "producer",
            "consumers",
            "shape",
            "role",
            "compute_dtype",
            "accumulation_dtype",
        ):
            require(t[field] == u[field], (key, field))
        expected = HEAD + ".out.storage" if key == POST + ".out" else t["storage_id"]
        require(u["storage_id"] == expected, key)
        dtype = t["storage_dtype"]["value"]
        if key in changed:
            dtype = "INT64" if key == SAMPLE + ".out" else "BF16"
        require(u["storage_dtype"]["value"] == dtype, key)
    before, after = metrics(old), metrics(new)
    require(after.keys() == before.keys() - {(POST, "special_operations")}, "metrics")
    for k, n, value in (
        (HEAD, "macs", 7168 * 163840),
        (HEAD, "flops", 2 * 7168 * 163840),
        (SAMPLE, "special_operations", 163839),
    ):
        require(after[k, n]["metric"]["value"] == value, (k, n))
    leaves = {
        NORM + "square": (14336, 0),
        NORM + "affine": (0, 14336),
        HEAD: (14336, 327680),
        POST: (0, 0),
        SAMPLE: (327680 + 160 * 4 + 8, 160 * 12 + 8),
    }
    delta = defaultdict(int)
    known = set()
    for k, sizes in leaves.items():
        for direction, size in zip((READ, WRITE), sizes, strict=True):
            require(after[k, direction]["metric"]["formula_ref"] == FORMULA, k)
            parent = k
            while parent:
                delta[parent, direction] += size
                parent = nodes[parent]["parent_id"]
            if direction == WRITE and k != NORM + "square":
                known.add((k, direction))
                if k in (HEAD, SAMPLE):
                    known.add((nodes[k]["parent_id"], direction))
    require((delta[ROOT, READ], delta[ROOT, WRITE]) == (357000, 343944), "output delta")
    for pair, row in after.items():
        k, name = pair
        m = row["metric"]
        b = before[pair]["metric"]
        if k in (POST, nodes[POST]["parent_id"]) and name != "special_operations":
            require(m["value"] == 0 and m["status"] == "known", pair)
        elif pair in known:
            require(m["value"] == delta[pair] and m["status"] == "known", pair)
        elif pair in delta:
            require(
                m["value"] is None
                and m["status"] == "incomplete"
                and m["known_subtotal"] == (b["known_subtotal"] or 0) + delta[pair],
                pair,
            )
        else:
            for field in ("status", "value", "known_subtotal", "formula_ref"):
                require(m[field] == b[field], (pair, field))
    check_csv(current, nodes, after)
    check_cumulative(base, scenario, after)
    return dict(
        history=scenario["history_tokens"],
        rate=scenario["target_tokens_per_second"],
        metrics=len(after),
        root={name: after[ROOT, name]["metric"]["known_subtotal"] for name in (READ, WRITE, CAP)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v3", "previous", "current"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.v3, args.previous, args.current), sort_keys=True))
