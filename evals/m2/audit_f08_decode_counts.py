"""Rebuild I04 from I03 and verify every leaf and additive parent without product imports."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from audit_f08_coverage import FIELDS, TYPES, counts, require

SCOPE = (
    "F08-I04 已计专家组缩放、解码请求及单组 Top-K 条件比较，MLA 同型透传。缓存读取与寻址部分核算。"
)
NOTE = (
    "CUDA 融合单组 896 选 16，FP32 校正分数与索引组合键，有限同分取较小索引。"
    "4 个工作 warp、1 个归并 warp，含 128 个填充位置。"
    "二元顺序比较等价数 3072 + 32 + 80 × 31，不计相等及控制判断，不代表硬件指令数。"
)
VERSION = "m2-resource-20-decode-counts"
SPECIAL = "special_operations"


def compare(old, new, mode):
    with (old / "kimi3_decode.json").open() as stream:
        expected = json.load(stream)
    s = expected["scenario"]
    analysis = expected["analysis"]
    require(analysis["formula_version"] == "m2-resource-19-mla-format", "I03 formula")
    require(s["analysis_plan"] == f"kimi3.decode.vllm_0_34_0.latent_mla.counts_{mode}_v8", "mode")
    analysis["formula_version"] = VERSION
    for item in (s, expected["ir"]["nodes"][0]):
        require(item["evidence"][-1]["explanation"].startswith("F08-I03 "), "scope")
        item["evidence"][-1]["explanation"] = SCOPE
    targets = {f"{s['id']}.decode.layer.{i:03d}.ffn.router.topk" for i in range(1, 93)}
    require(
        {n["id"] for n in expected["ir"]["nodes"] if n["operator"] == "topk_indices"} == targets,
        "grouped selection",
    )
    seen = set()
    with (
        (old / "kimi3_decode.nodes.csv").open(newline="") as before,
        (new / "kimi3_decode.nodes.csv").open(newline="") as after,
    ):
        left, right = csv.DictReader(before), csv.DictReader(after)
        require(left.fieldnames == right.fieldnames, "headers")
        for row, a, b in zip(analysis["metrics"], left, right, strict=True):
            k, name, m = row["node_id"], row["name"], row["metric"]
            require((a["node_id"], a["metric"]) == (k, name), k)
            if k in targets and name in FIELDS[:3]:
                m["evidence"]["explanation"] = NOTE
                if name == SPECIAL:
                    require(
                        m["status"] == "unknown" and m["formula_ref"].endswith("/F-C-COMPARE-1"), k
                    )
                    m.update(
                        status="known",
                        value=5584,
                        reason=None,
                        formula_ref=m["formula_ref"][:-1] + "2",
                    )
                    a.update(status="known", value="5584", reason="", formula=m["formula_ref"])
                    seen.add(k)
            require(a == b, (k, name))
    require(seen == targets, "Top-K coverage")
    require(json.loads((new.parent / f"scenario-{new.name}.json").read_bytes()) == s, "scenario")
    with (new / "kimi3_decode.json").open() as stream:
        actual = json.load(stream)
    require(actual.keys() == expected.keys(), "artifact fields")
    for name in expected:
        require(expected[name] == actual[name], name)
    return actual


def example(node, rule, note, inputs, cases):
    op = node["operator"]
    if op == "topk_indices":
        return "tests/test_f08_counts.py::test_two_stage_selection"
    if op == "mxfp4_group_decode":
        return "tests/test_f08_expert_format.py::test_group_decode"
    if node["id"].endswith((".attention.query_format", ".attention.cache_format")):
        return "tests/test_f08_mla_identity.py::test_single_charge"
    matches = cases[op, rule]
    if rule == "F-C-CONTRACT-1":
        matches = [r for r in matches if r["axes"] == note.split(";")[0]]
    elif op == "reduce_sum":
        matches = [r for r in matches if note.startswith("axes=(" + r["axes"] + ",)")]
    elif op == "multiply":
        matches = [r for r in matches if len(r["inputs"].split()) == len(inputs)]
    elif op == "reduce_max":
        matches = [r for r in matches if (r["id"] == "first") == (inputs[0][-1] == 1)]
    require(len(matches) == 1, node["id"])
    return f"tests/test_f08_counts.py::test_operator_golden[{matches[0]['id']}]"


def leaf_counts(node, ins, out, metrics):
    if node["operator"] == "topk_indices":
        require(
            ins == [[1, 1, 896]]
            and out["shape"]["value"] == [1, 1, 16]
            and out["storage_dtype"]["value"] == "INT32"
            and metrics["logical_write"]["value"] == 64
            and metrics["logical_read"]["value"] == 0
            and metrics[SPECIAL]["formula_ref"].endswith("/F-C-COMPARE-2"),
            node["id"],
        )
        # Bitonic network stages and elimination tree, including padded positions.
        return 0, 0, 128 * (1 + 2 + 3) * 4 + 32 + 5 * 16 * sum((16, 8, 4, 2, 1))
    shape = out["shape"]["value"]
    if node["operator"] == "mxfp4_group_decode":
        require(ins == [shape] and shape[1] % 32 == 0, node["id"])
        return 0, math.prod(shape), math.prod(shape)
    return counts(node, ins, shape)


def ledger(data):
    cases = defaultdict(list)
    with Path("evals/m2/f08_counts.csv").open() as stream:
        for r in csv.DictReader(stream, delimiter="|"):
            rule = "F-C-" + r["rule"] + ("" if r["rule"] == "UNKNOWN" else "-1")
            cases[r["operator"], rule].append(r)
    nodes = {n["id"]: n for n in data["ir"]["nodes"]}
    tensors = {t["id"]: t for t in data["ir"]["tensors"]}
    outputs = {t["producer"]: t for t in tensors.values() if t["producer"]}
    inputs = defaultdict(list)
    for t in tensors.values():
        for key in t["consumers"]:
            inputs[key].append(t["id"])
    ms = defaultdict(dict)
    for r in data["analysis"]["metrics"]:
        require(r["name"] not in ms[r["node_id"]], "duplicate metric")
        ms[r["node_id"]][r["name"]] = r["metric"]
    require(
        len(nodes) == 18392
        and len(tensors) == 18954
        and len(outputs) == 16195
        and ms.keys() == nodes.keys(),
        "graph",
    )
    rows = []
    groups = Counter()
    children = defaultdict(list)
    for key, node in nodes.items():
        children[node["parent_id"]].append(key)
        m = ms[key]
        if node["kind"] != "operator":
            require(m[SPECIAL]["status"] == "unknown", key)
            continue
        out = outputs[key]
        shapes = [tensors[x]["shape"]["value"] for x in inputs[key]]
        for name, value in zip(FIELDS[:3], leaf_counts(node, shapes, out, m), strict=True):
            if name == SPECIAL and value == 0:
                require(name not in m, key)
            else:
                require(
                    m[name]["value"] == value
                    and m[name]["status"] == ("unknown" if value is None else "known"),
                    (key, name),
                )
        rule = m["macs"]["formula_ref"].split("/")[-1]
        note = m["macs"]["evidence"]["explanation"]
        op = node["operator"]
        special = m.get(SPECIAL, {})
        s_rule = special.get("formula_ref", "").split("/")[-1]
        test = example(node, rule, note, shapes, cases)
        row = dict(
            node_id=key,
            parent_id=node["parent_id"],
            operator=op,
            support=node["support"],
            unsupported_reason=node["unsupported_reason"],
            rule=rule,
            special_rule=s_rule,
            formula=note,
            test=test,
            sources=[e["reference"] for e in node["evidence"]],
            inputs=inputs[key],
            input_shapes=shapes,
            output=out["id"],
            shape=out["shape"]["value"],
        )
        gaps = [] if node["support"] == "represented" else ["unsupported"]
        for name in FIELDS:
            item = m.get(name, {})
            status = item.get("status", "not_emitted")
            row[name + "_status"] = status
            row[name] = item.get("value")
            row[name + "_subtotal"] = item.get("known_subtotal")
            if status in ("unknown", "incomplete"):
                gaps.append(name)
        for name in (*TYPES, "stored_shape"):
            row[name] = out[name]["value"]
            if row[name] is None:
                gaps.append(name)
        row["gaps"] = gaps
        rows.append(row)
        groups[op, rule, s_rule, node["support"]] += 1
    for key in nodes:
        if not children[key]:
            continue
        for name in ("macs", "flops", "logical_read", "logical_write"):
            parts = [ms[c][name] for c in children[key]]
            total = sum(
                p["value"] if p["value"] is not None else p["known_subtotal"] or 0 for p in parts
            )
            full = all(p["status"] == "known" for p in parts)
            parent = ms[key][name]
            require(
                parent["status"] == ("known" if full else "incomplete")
                and parent["value" if full else "known_subtotal"] == total,
                (key, name, total),
            )
    return (
        rows,
        [
            dict(operator=o, rule=r, special_rule=s, support=u, leaves=n)
            for (o, r, s, u), n in sorted(groups.items())
        ],
        ms[data["scenario"]["id"]],
    )


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                    if isinstance(v, list)
                    else v
                    for k, v in row.items()
                }
            )


def audit(old, new, mode, output):
    data = compare(old, new, mode)
    rows, groups, root = ledger(data)
    s = data["scenario"]
    history = s["history_tokens"]
    gaps = [r for r in rows if r["support"] == "unsupported"]
    special = Counter(r[SPECIAL + "_status"] for r in rows)
    require(
        len(rows) == 16195
        and len(gaps) == 25
        and Counter(r["operator"] for r in gaps)
        == {"unexpanded.cache_read": 24, "unexpanded.cache_addressing": 1}
        and special["unknown"] == 25
        and special["known"] == (4240 if history else 4216),
        "gaps",
    )
    require(
        data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified"
        and not data["runtime_bindings"],
        "scope",
    )
    topk = sum(r[SPECIAL] for r in rows if r["operator"] == "topk_indices")
    require(topk == 513728, "Top-K")
    with (new / "kimi3_decode.json").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = dict(
        scope="F08-I04",
        mode=mode,
        history=history,
        rate=s["target_tokens_per_second"],
        artifact_sha256=digest,
        formula_version=VERSION,
        operators=len(rows),
        groups=len(groups),
        operator_types=len({r["operator"] for r in rows}),
        rows=len(data["analysis"]["metrics"]),
        support=Counter(r["support"] for r in rows),
        special=special,
        topk_comparisons=topk,
        fields={k: Counter(r[k + "_status"] for r in rows) for k in FIELDS},
        contraction_unknown={
            k: sum(r[k] is None for r in rows if r["rule"] == "F-C-CONTRACT-1") for k in TYPES
        },
        root_subtotals={k: v["known_subtotal"] for k, v in root.items()},
    )
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "operators.csv", rows)
    write_csv(output / "groups.csv", groups)
    write_csv(output / "unsupported.csv", gaps)
    (output / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("i03", type=Path)
    parser.add_argument("i04", type=Path)
    parser.add_argument("mode", choices=("fused", "materialized"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    audit(args.i03, args.i04, args.mode, args.output_dir)
