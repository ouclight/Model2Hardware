"""Verify F08-A against original v7 exports, without importing product code."""

import argparse
import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

MOVES = set(
    "block_write cache_append concat dispatch embedding_lookup gather gather_weights "
    "identity reshape scenario_constant slice stack state_write "
    "valid_prefix_mask weight_view".split()
)
ELEMENTS = set(
    "scale multiply add_scalar add elementwise_add divide outer_product subtract".split()
)
FIELDS = (
    "macs",
    "flops",
    "special_operations",
    "resident_capacity",
    "logical_read",
    "logical_write",
)
TYPES = ("storage_dtype", "compute_dtype", "accumulation_dtype")
CASES = {"first": (0, 20), "baseline": (4096, 20), "rate": (4096, 40), "history": (8192, 20)}


def require(condition, key):
    if not condition:
        raise ValueError(f"F08-A mismatch: {key}")


def counts(node, ins, out):
    """K3 shapes only. No parsing of the production formula or einsum letters."""
    op, key = node["operator"], node["id"]
    if node["support"] == "unsupported":
        return None, None, None
    n = math.prod(out)
    if op in MOVES:
        return 0, 0, 0
    if key.endswith(".metadata.length") or op in {"exp", "rsqrt", "tanh", "sigmoid", "cast"}:
        return 0, 0, n
    if op in ELEMENTS:
        return 0, n, 0
    if op == "topk_indices":
        return 0, 0, None
    if op.startswith("reduce_") or op == "argmax":
        # The router index controls combine but is not a summand.
        if key.endswith(".selected_experts.combine"):
            require(len(ins) == 2 and sorted(map(len, ins)) == [3, 4], key)
            operand = next(x for x in ins if len(x) == 4)
        else:
            require(len(ins) == 1, key)
            operand = ins[0]
        size = math.prod(operand)
        if op in ("reduce_max", "argmax"):
            return 0, 0, size - n
        require(op in ("reduce_mean", "reduce_sum"), key)
        return 0, size if op == "reduce_mean" else size - n, 0
    if op == "state_matvec":
        width = next(x[-1] for x in ins if x[1] == 1)
    elif op in ("matmul", "expert_batched_matmul", "batched_matmul"):
        # Product sums over the feature axis of the higher-rank input (S for pv).
        require(len(ins) == 2 and abs(len(ins[0]) - len(ins[1])) == 1, key)
        right, left = sorted(ins, key=len)
        width = left[-1]
        require(width == right[-1 if key.endswith(".qk") else -2], key)
    else:
        raise ValueError(key)
    return n * width, 2 * n * width, 0


def verify(source, directory, mode, case):
    path = source / "kimi3_decode.json"
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    data = json.loads(path.read_bytes())
    ledger = json.loads((directory / "coverage.json").read_bytes())
    summary = json.loads((directory / "summary.json").read_bytes())
    require(
        summary == {k: v for k, v in ledger.items() if k not in ("operators", "groups", "tensors")},
        "summary",
    )
    require(
        ledger["artifact_sha256"] == sha
        and ledger["mode"] == mode
        and (ledger["history"], ledger["rate"]) == CASES[case]
        and ledger["formula_version"] == data["analysis"]["formula_version"],
        "identity",
    )
    nodes = {n["id"]: n for n in data["ir"]["nodes"] if n["kind"] == "operator"}
    tensors = {t["id"]: t for t in data["ir"]["tensors"]}
    inputs = defaultdict(list)
    for t in tensors.values():
        require(
            ledger["tensors"][t["id"]]
            == {k: v for k, v in t.items() if k not in ("consumers", "evidence")},
            t["id"],
        )
        for c in t["consumers"]:
            inputs[c].append(t["id"])
    ms = {(m["node_id"], m["name"]): m["metric"] for m in data["analysis"]["metrics"]}
    require(
        len(tensors) == len(ledger["tensors"]) == 18954
        and len(nodes) == len(ledger["operators"]) == 16195,
        "graph",
    )
    tested = {
        n.name
        for n in ast.parse(Path("tests/test_resource_analysis.py").read_text()).body
        if isinstance(n, ast.FunctionDef)
    }
    subtotals = Counter()
    groups = defaultdict(list)
    frequency = Counter(n["operator"] for n in nodes.values())
    with (directory / "operators.csv").open(newline="") as f:
        for row, flat in zip(ledger["operators"], csv.DictReader(f), strict=True):
            key = row["node_id"]
            node = nodes.pop(key)
            out = tensors[row["output"]]
            require(
                out["producer"] == key
                and inputs[key] == row["inputs"] == json.loads(flat["inputs"]),
                key,
            )
            require(
                row["sources"] == [e["reference"] for e in node["evidence"]]
                and row["formula"] == ms[key, "macs"]["evidence"]["explanation"],
                key,
            )
            require(row["occurrences"] == frequency[node["operator"]], key)
            for field in ("operator", "parent_id", "label", "support", "unsupported_reason"):
                require(node[field] == row[field], (key, field))
            for name in (
                "node_id",
                "operator",
                "output",
                "support",
                "test",
                "rule",
                "formula",
                "label",
            ):
                require(flat[name] == row[name], (key, name))
            gaps = {
                k
                for k in (*FIELDS, *TYPES)
                if row["status"][k] in {"unknown", "unsupported", "incomplete"}
            }
            if node["support"] == "unsupported":
                gaps.add("unsupported")
            if row["status"]["test_scope"] != "fixture_assertion":
                gaps.add("count_fixture_not_mapped")
            require(set(row["gaps"]) == gaps and row["gaps"] == json.loads(flat["gaps"]), key)
            require(row["rule"] == ms[key, "macs"]["formula_ref"].split("/")[-1], key)
            require(row["status"]["test_scope"] == flat["test_scope"], key)
            require(int(flat["occurrences"]) == row["occurrences"], key)
            if row["test"]:
                file, fn = row["test"].split("::")
                require(file == "tests/test_resource_analysis.py" and fn in tested, key)
            for name in ("shape", "stored_shape", *TYPES, "storage_id"):
                values = [tensors[i][name] for i in inputs[key]]
                v = out[name]
                if name != "storage_id":
                    values = [x["value"] for x in values]
                    v = v["value"]
                require(
                    json.loads(flat["input_" + name]) == values
                    and flat["output_" + name]
                    == (json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v or ""),
                    (key, name),
                )
                if name in TYPES:
                    require(row["status"][name] == ("specified" if v else "unknown"), key)
            expected = counts(
                node, [tensors[i]["shape"]["value"] for i in inputs[key]], out["shape"]["value"]
            )
            for field, value in zip(FIELDS[:3], expected, strict=True):
                if field == "special_operations" and value == 0:
                    require((key, field) not in ms, key)
                else:
                    require(ms[key, field]["value"] == value, (key, field, value))
            for name in FIELDS:
                m = ms.get((key, name))
                state = m["status"] if m else "not_emitted"
                require(state == row["status"][name] == flat[name + "_status"], key)
                if m:
                    if name in ("macs", "flops", "logical_read", "logical_write"):
                        amount = m["value"] if m["status"] == "known" else m["known_subtotal"]
                        if amount is not None:
                            subtotals[name] += amount
                    fields = row["metrics"][name]
                    require(
                        all(
                            m[k] == fields[k]
                            for k in ("value", "known_subtotal", "unit", "formula_ref", "reason")
                        ),
                        key,
                    )
                    require(fields["reference"] == m["evidence"]["reference"], key)
                for suffix in ("value", "known_subtotal", "formula_ref"):
                    v = m[suffix] if m else None
                    require(
                        flat[name + "_" + suffix] == ("" if v is None else str(v)), (key, suffix)
                    )
            groups[row["operator"], row["rule"], row["support"]].append(row)
    require(not nodes and len(groups) == len(ledger["groups"]) == 45, "operator coverage")
    with (directory / "groups.csv").open(newline="") as f:
        for g, line in zip(ledger["groups"], csv.DictReader(f), strict=True):
            members = groups.pop((g["operator"], g["rule"], g["support"]))
            require(len(members) == g["occurrences"] == int(line["occurrences"]), g["operator"])
            for field in (*FIELDS, *TYPES, "test_scope"):
                require(
                    Counter(r["status"][field] for r in members)
                    == g[field]
                    == json.loads(line[field]),
                    field,
                )
    require(not groups, "group coverage")
    for field, values in ledger["summary"]["fields"].items():
        require(Counter(r["status"][field] for r in ledger["operators"]) == values, field)
    require(len(subtotals) == 4, "missing subtotal")
    for name, amount in subtotals.items():
        root = ms[data["scenario"]["id"], name]
        require(
            root["status"] == "incomplete"
            and root["value"] is None
            and root["known_subtotal"] == amount,
            name,
        )
    return dict(
        mode=mode,
        case=case,
        operators=len(ledger["operators"]),
        artifact_sha256=sha,
        known_subtotals=dict(subtotals),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("mode", choices=("fused", "materialized"))
    parser.add_argument("case", choices=CASES)
    args = parser.parse_args()
    print(json.dumps(verify(args.source, args.directory, args.mode, args.case)))
