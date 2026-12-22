"""Independent F03-C2/C3 checks on trusted JSON/CSV exports, no product imports."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = "kimi3.decode.baseline"
READ, WRITE, CAPACITY = "logical_read", "logical_write", "resident_capacity"
FORMULA = "docs/M2_F03C_INTEGRATION_SPEC.md#3-c2-缓存与调用边界"


def require(ok, context):
    if not ok:
        raise ValueError(f"F03 mismatch: {context}")


def csv_rows(directory, scenario):
    with (directory / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as stream:
        seen = set()
        for row in csv.DictReader(stream):
            require(
                int(row["history_tokens"]) == scenario["history_tokens"]
                and float(row["target_tokens_per_second"]) == scenario["target_tokens_per_second"],
                "CSV scenario",
            )
            key = (row["node_id"], row["metric"])
            require(key not in seen, key)
            seen.add(key)
            yield (
                (row["node_id"], row["metric"]),
                (row["status"], row["value"], row["known_subtotal"], row["unit"]),
            )


PROJECTION = "docs/M2_F03C_INTEGRATION_SPEC.md#4-c3-吸收投影"


def check_projection(a, tensors, storage, exported, charged, capacities):
    sid = a + ".kv_b_weight.storage"
    cap = storage[sid]
    require(
        cap["status"] == "known" and cap["value"] == 25165824 and cap["formula_ref"] == PROJECTION,
        sid,
    )
    for suffix, shape in (
        ("kv_b_weight", [24576, 512]),
        ("w_uk.out", [96, 128, 512]),
        ("w_uv.out", [96, 512, 128]),
    ):
        tensor = tensors[a + "." + suffix]
        require(
            tensor["storage_id"] == sid
            and tensor["stored_shape"]["value"] == shape
            and tensor["storage_dtype"]["value"] == "BF16",
            tensor["id"],
        )
    for suffix, r, w in (
        ("w_uk", 0, 0),
        ("w_uv", 0, 0),
        ("q_absorb", 12607488, 98304),
        ("v_expand", 12681216, 24576),
    ):
        leaf = a + "." + suffix
        capacities.add((leaf, CAPACITY))
        require(exported[leaf, CAPACITY] == ("known", "25165824", "", "B"), leaf)
        for direction, value in ((READ, r), (WRITE, w)):
            require(exported[leaf, direction] == ("known", str(value), "", "B"), (leaf, direction))
            if value:
                charged.add((leaf, direction))


def check_rollups(ir, rows):
    """Reconstruct persistent storage unions from edges, never add child capacities."""

    def amount(m):
        return m["value"] if m["value"] is not None else (m["known_subtotal"] or 0)

    banks = {
        s["id"]: s["capacity"]
        for s in ir["storages"]
        if s["category"] in ("weight", "persistent_state")
    }
    children = defaultdict(list)
    used = defaultdict(set)
    for n in ir["nodes"]:
        if n["parent_id"] is not None:
            children[n["parent_id"]].append(n["id"])
    for t in ir["tensors"]:
        if t["storage_id"] in banks:
            for owner in [*t["consumers"], t["producer"]]:
                if owner is not None:
                    used[owner].add(t["storage_id"])

    def visit(node):
        for child in children[node]:
            visit(child)
            used[node].update(used[child])
        if children[node]:
            for name in (READ, WRITE):
                require(
                    amount(rows[node, name]) == sum(amount(rows[c, name]) for c in children[node]),
                    (node, name),
                )
        if node.endswith(".attention") and node + ".kv_b_weight.storage" in banks:
            require(node + ".kv_b_weight.storage" in used[node], node)
            require(
                sum(amount(banks[sid]) for sid in used[node]) == amount(rows[node, CAPACITY]), node
            )

    visit(ROOT)
    # Runtime-only zero/unknown copies may have no IR edge. Root includes every bank.
    require(
        sum(amount(m) for m in banks.values()) == amount(rows[ROOT, CAPACITY]), "root storage union"
    )
    require(sum(sid.endswith(".kv_b_weight.storage") for sid in banks) == 24, "kv_b bank count")


def check(directory, previous=None, *, expected_scenario=None):
    data = json.loads((directory / "kimi3_decode.json").read_bytes())
    scenario = data["scenario"]
    if expected_scenario is not None:
        require(scenario == expected_scenario, "independent scenario")
    h = scenario["history_tokens"]
    require(scenario["analysis_plan"].endswith(".kda_conv_mla_v3"), "plan")
    version = data["analysis"]["formula_version"]
    projection = version == "m2-resource-5-mla-projection"
    require(projection or version == "m2-resource-4-mla-cache", "version")
    require(
        data["semantic_coverage"] == "not_verified"
        and data["analysis"]["completeness"] == "partial"
        and not data["runtime_bindings"],
        "coverage",
    )
    ir = data["ir"]
    nodes = {n["id"]: n for n in ir["nodes"]}
    require(
        len(nodes) == 18392 and sum(n["support"] == "unsupported" for n in nodes.values()) == 511,
        "nodes",
    )
    tensors = {t["id"]: t for t in ir["tensors"]}
    storage = {s["id"]: s["capacity"] for s in ir["storages"]}
    rows = {(r["node_id"], r["name"]): r["metric"] for r in data["analysis"]["metrics"]}
    # A single visible token requires no comparisons in the 24 MLA maxima.
    expected_size = 98539 if h == 0 else 98563
    require(len(rows) == len(data["analysis"]["metrics"]) == expected_size, "metrics")
    exported = dict(csv_rows(directory, scenario))
    require(rows.keys() == exported.keys(), "CSV coverage")
    for key, m in rows.items():
        require(
            exported[key]
            == tuple(
                "" if m[k] is None else str(m[k])
                for k in ("status", "value", "known_subtotal", "unit")
            ),
            key,
        )
    active = 1152 * (h + 1)
    leaves = {
        "q_concat": (110592, 110592),
        "kv_concat": (1152, 0),
        "cache_append": (8, 0),
        "latent_kv_write": (0, 1152),
        "cache_read": (active, 0),
        "qk": (110592, 0),
        "pv": (0, 98496),
        **{
            name: (0, 0)
            for name in (
                "query_format",
                "cache_format",
                "score_scale",
                "valid_positions",
                "latent_values",
                "softmax.max",
                "softmax.shift",
                "softmax.exp",
                "softmax.sum",
                "softmax.divide",
            )
        },
    }
    charged = set()
    changed_capacity = set()
    internal_modules = set()
    projected = set()
    projected_capacity = set()
    deltas = {}
    increments = {READ: active + 222344, WRITE: 210240, CAPACITY: active}
    bmm = {READ: 25288704, WRITE: 122880, CAPACITY: 25165824}
    for i in [*range(3, 92, 4), 92]:
        layer = f"{ROOT}.decode.layer.{i:03d}"
        a = layer + ".attention"
        require(((a + ".softmax.max", "special_operations") in rows) == (h > 0), a)
        sid = a + ".latent_kv.storage"
        cap = storage[sid]
        require(
            cap["value"] is None
            and cap["status"] == "incomplete"
            and cap["known_subtotal"] == active,
            sid,
        )
        for name, n in (("latent_kv.before", h), ("latent_kv_write.out", h + 1)):
            t = tensors[a + "." + name]
            require(
                t["storage_id"] == sid
                and t["stored_shape"]["value"] == [1, n, 576]
                and t["storage_dtype"]["value"] == "BF16",
                t["id"],
            )
        for name, pair in leaves.items():
            leaf = a + "." + name
            for direction, amount in zip((READ, WRITE), pair, strict=True):
                key = leaf, direction
                charged.add(key)
                incomplete = direction == READ and name == "cache_read"
                expected = (
                    ("incomplete", "", str(amount), "B")
                    if incomplete
                    else ("known", str(amount), "", "B")
                )
                require(exported[key] == expected, key)
        for direction in (READ, WRITE):
            key = a + ".softmax", direction
            internal_modules.add(key)
            require(exported[key] == ("known", "0", "", "B"), key)
        if projection:
            check_projection(a, tensors, storage, exported, projected, projected_capacity)
            # Single-token Decode. QK includes the 64 RoPE channels, PV does not.
            for op, macs in (
                ("q_absorb", 96 * 128 * 512),
                ("v_expand", 96 * 512 * 128),
                ("qk", 96 * (512 + 64) * (h + 1)),
                ("pv", 96 * (h + 1) * 512),
            ):
                leaf = a + "." + op
                for metric, unit, count in (("macs", "MAC", macs), ("flops", "FLOPs", 2 * macs)):
                    require(
                        exported[leaf, metric] == ("known", str(count), "", unit), (leaf, metric)
                    )
        for parent in (a, layer, ROOT + ".decode", ROOT):
            for metric, increment in (bmm if projection else increments).items():
                key = parent, metric
                deltas[key] = deltas.get(key, 0) + increment
        for suffix in ("cache_append", "latent_kv_write"):
            key = a + "." + suffix, CAPACITY
            changed_capacity.add(key)
            require(exported[key] == ("incomplete", "", str(active), "B"), key)
    require(
        {k for k, v in rows.items() if v["formula_ref"] == FORMULA} == charged, "leaf ownership"
    )
    require(
        {k for k, v in rows.items() if v["formula_ref"] == PROJECTION} == projected, "BMM ownership"
    )
    if projection:
        check_rollups(ir, rows)
    if previous:
        old = dict(csv_rows(previous, scenario))
        require(old.keys() == exported.keys(), "previous coverage")
        for key, v in old.items():
            if key in (projected if projection else charged):
                require(v == ("unknown", "", "", "B"), key)
            elif key in deltas:
                require(exported[key] == ("incomplete", "", str(int(v[2]) + deltas[key]), "B"), key)
            elif key in projected_capacity or (
                not projection and (key in internal_modules or key in changed_capacity)
            ):
                require(v == ("incomplete", "", "0", "B"), key)
            else:
                require(exported[key] == v, key)
    totals = {}
    for metric, base in ((READ, 503663016), (WRITE, 454459392), (CAPACITY, 493817728)):
        total = base + 24 * (increments[metric] + (bmm[metric] if projection else 0))
        require(exported[ROOT, metric] == ("incomplete", "", str(total), "B"), metric)
        totals[metric] = total
    return {
        "history": h,
        "rate": scenario["target_tokens_per_second"],
        "leaves": (len(charged) + len(projected)) // 2,
        "compared_previous": bool(previous),
        "root_known_subtotals_B": totals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--previous", type=Path, help="matching C2 export for C3, or C1/F02 v2 for C2"
    )
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.previous), indent=2))
