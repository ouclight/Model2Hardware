"""Independent I03 checks on trusted I02 and I03 JSON/CSV exports."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from audit_f04_gated_norm import READ, ROOT, WRITE, check_csv, load, metrics, require

FORMULA = "docs/M2_F04_INTEGRATION_SPEC.md#32-单组路由"


def compare(previous, current):
    old, new = load(previous), load(current)
    require(old["analysis"]["formula_version"] == "m2-resource-6-gated-norm", "expected I02")
    require(new["analysis"]["formula_version"] == "m2-resource-7-grouped-routing", "expected I03")
    scenario = new["scenario"]
    require(
        scenario["analysis_plan"].endswith(".kda_conv_mla_semantics_v4")
        and new["analysis"]["completeness"] == "partial"
        and not new["runtime_bindings"]
        and new["semantic_coverage"] == "not_verified",
        "scope",
    )
    for key in scenario.keys() - {"evidence"}:
        require(old["scenario"][key] == scenario[key], key)
    for key in ("storages", "dependencies"):
        require(old["ir"][key] == new["ir"][key], key)
    nodes = {n["id"]: n for n in new["ir"]["nodes"]}
    prior = {n["id"]: n for n in old["ir"]["nodes"]}
    require(nodes.keys() == prior.keys() and len(nodes) == 18392, "node set")
    routers = {f"{ROOT}.decode.layer.{i:03d}.ffn.router" for i in range(1, 93)}
    boundaries = {r + ".runtime_routing" for r in routers}
    unsupported = {k for k, n in prior.items() if n["support"] == "unsupported"}
    require(
        len(unsupported) == 442
        and boundaries <= unsupported
        and {k for k, n in nodes.items() if n["support"] == "unsupported"}
        == unsupported - boundaries,
        "coverage",
    )
    before, after = metrics(old), metrics(new)
    removed = {(k, "special_operations") for k in boundaries}
    require(
        after.keys() == before.keys() - removed
        and all(before[k]["metric"]["status"] == "unknown" for k in removed),
        "removed placeholders",
    )
    tensors = {t["id"]: t for t in new["ir"]["tensors"]}
    require(len(tensors) == len(old["ir"]["tensors"]), "tensor count")
    for t in old["ir"]["tensors"]:
        current_t = tensors[t["id"]]
        for field in ("id", "role", "shape", "producer", "consumers", "storage_id"):
            require(t[field] == current_t[field], (t["id"], field))
    leaves = {}
    for r in routers:
        p = r + "."
        e = r.removesuffix("router") + "selected_experts."
        boundary = p + "runtime_routing"
        require(nodes[boundary]["operator"] == "identity", "runtime boundary")
        require(
            after[p + "topk", "special_operations"]["metric"]["status"] == "unknown", "topk count"
        )
        require(after[p + "corrected", "resident_capacity"]["metric"]["value"] == 896 * 4, "bias")
        require(
            after[r, "macs"]["metric"]["value"] == 7168 * 896
            and after[r, "flops"]["metric"]["value"] == 2 * 7168 * 896 + 896 + 15 + 1 + 16 + 16,
            "arithmetic",
        )
        for tensor, width, dtype in (
            ("projection.out", 896, "FP32"),
            ("correction_bias", 896, "FP32"),
            ("topk.out", 16, "INT32"),
            ("runtime_routing.out", 16, "FP32"),
        ):
            t = tensors[p + tensor]
            require(
                t["shape"]["value"][-1] == width and t["storage_dtype"]["value"] == dtype,
                p + tensor,
            )
        require(
            sorted(tensors[p + "topk.out"]["consumers"])
            == sorted(
                [p + "gather"]
                + [
                    e + s
                    for s in ("dispatch", "gate_gather", "up_gather", "down_gather", "combine")
                ]
            ),
            "ID edges",
        )
        require(
            tensors[e + "weight_view.out"]["storage_id"]
            == tensors[boundary + ".out"]["storage_id"],
            "weight view",
        )
        require(
            p + "gather" in tensors[p + "sigmoid.out"]["consumers"]
            and tensors[p + "corrected.out"]["consumers"] == [p + "topk"],
            "selection vs weights",
        )
        for name in (
            "sigmoid",
            "corrected",
            "topk",
            "gather",
            "sum",
            "epsilon",
            "renormalize",
            "scale",
            "runtime_routing",
        ):
            leaves[p + name] = {
                READ: 896 * 4 if name in ("sigmoid", "corrected") else 0,
                WRITE: 16 * 4 if name in ("topk", "runtime_routing") else 0,
            }
    delta = defaultdict(int)
    for leaf, amounts in leaves.items():
        for direction, size in amounts.items():
            m = after[leaf, direction]["metric"]
            require(
                before[leaf, direction]["metric"]["status"] == "unknown"
                and m["status"] == "known"
                and m["value"] == size
                and m["formula_ref"] == FORMULA,
                (leaf, direction),
            )
            parent = nodes[leaf]["parent_id"]
            while parent:
                delta[parent, direction] += size
                parent = nodes[parent]["parent_id"]
    require((delta[ROOT, READ], delta[ROOT, WRITE]) == (659456, 11776), "root delta")
    for pair, row in after.items():
        key, name = pair
        m = row["metric"]
        base = before[pair]["metric"]
        require(row["precision"] == before[pair]["precision"] and m["unit"] == base["unit"], pair)
        if key in leaves and name in (READ, WRITE):
            continue
        if pair in delta:
            require(
                base["status"] == m["status"] == "incomplete"
                and m["known_subtotal"] == base["known_subtotal"] + delta[pair],
                pair,
            )
        elif key in boundaries:
            require(
                name in ("macs", "flops", "resident_capacity")
                and m["status"] == "known"
                and m["value"] == 0,
                pair,
            )
        elif key in routers and name in ("macs", "flops"):
            require(m["status"] == "known" and m["value"] == base["known_subtotal"], pair)
        else:
            for field in ("status", "value", "known_subtotal", "formula_ref"):
                require(m[field] == base[field], (pair, field))
    check_csv(current, nodes, after)
    return dict(
        layers=len(routers),
        leaves=len(leaves),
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
