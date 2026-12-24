"""Independent F06-I03 JSON and CSV checks against I02 or a fresh v5 build."""

import argparse
import csv
import json
from pathlib import Path

import audit_f06_capacity as capacity

VERSION = "m2-resource-13-addressing-producer"
SCOPE = "F06-I03 已计请求块余量和有效行寻址生产读写。整池容量未知，尚未计入 MLA 页号和长度读取。"
LABEL = "有效行位置、长度、块表和槽位生成（部分核算）"
REASON = "仅计有效行动态字段。持久表更新、填充、静态描述符、暂存及其他访问未知。"
FORMULA = "docs/M2_F06_INTEGRATION_SPEC.md#4-每步有效行动态字段"


def require(ok, label):
    if not ok:
        raise ValueError(f"F06-I03 mismatch: {label}")


def fields(blocks):
    a, b, c = "prepare_pos_seq_lens", "gather_block_tables", "compute_slot_mappings"
    reads = {f"{fn}.idx_mapping": 8 for fn in (a, b, c)}
    reads.update({f"{fn}.query_start_loc": 8 for fn in (a, c)})
    reads.update(
        {
            f"{a}.num_computed_tokens": 4,
            f"{b}.num_blocks": 16,
            f"{b}.block_tables": 4 * blocks,
            f"{c}.positions": 8,
            f"{c}.block_tables": 16,
        }
    )
    writes = {
        f"{a}.positions": 8,
        f"{a}.seq_lens": 4,
        f"{b}.input_block_tables": blocks * 4,
        f"{c}.slot_mappings": 32,
    }
    return {"logical_read": reads, "logical_write": writes}


def verify(previous, current, history, rate, from_v5):
    with (current / "kimi3_decode.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    summary = capacity.check_capacity(data, current, history, rate, VERSION)
    before, delta, credit = expected_producer(previous, data, history, summary, from_v5)
    for key in before:
        require(before[key] == data[key], key)
    require(before.keys() == data.keys(), "fields")
    with (
        (previous / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as f,
        (current / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as g,
    ):
        left, right = csv.DictReader(f), csv.DictReader(g)
        require(left.fieldnames == right.fieldnames, "headers")
        count = 0
        for row, target in zip(left, right, strict=True):
            adjust_producer_row(row, before, summary, delta, from_v5)
            require(row == target, (row["node_id"], row["metric"]))
            count += 1
        require(
            count == len(data["analysis"]["metrics"]) == (98446 if history == 0 else 98470), "count"
        )
    return dict(history=history, rate=rate, delta=delta, credit=credit, rows=count)


def expected_producer(previous, data, history, summary, from_v5):
    if from_v5:
        before = capacity.expected_capacity(previous, data, summary["extra"], True)
    else:
        with (previous / "kimi3_decode.json").open(encoding="utf-8") as stream:
            before = json.load(stream)
    require(before["analysis"]["formula_version"] == capacity.VERSION, "base version")
    before["analysis"]["formula_version"] = VERSION
    root = before["scenario"]["id"]
    phase = root + ".decode"
    module = phase + ".metadata"
    owner = module + ".addressing"
    for obj in (before["scenario"], before["ir"]["nodes"][0]):
        evidence = obj["evidence"][-1]
        require(evidence["explanation"] == capacity.AFTER, "scope")
        obj["evidence"][-1] = {**evidence, "explanation": SCOPE}
    (node,) = (n for n in before["ir"]["nodes"] if n["id"] == owner)
    require(node["support"] == "unsupported" and node["parent_id"] == module, "leaf")
    node.update(label=LABEL, unsupported_reason=REASON)
    node["evidence"][0]["explanation"] = REASON

    blocks = summary["request"] // 159252480
    require(blocks == 4 + history // 5760, "request blocks")
    details = fields(blocks)
    delta = {key: sum(items.values()) for key, items in details.items()}
    metrics = {(r["node_id"], r["name"]): r["metric"] for r in data["analysis"]["metrics"]}
    original = {(r["node_id"], r["name"]): r["metric"] for r in before["analysis"]["metrics"]}
    credit = 0
    for i in range(93):
        prefix = phase + f".layer.{i:03d}.attention."
        if i % 4 == 3 or i == 92:
            require(
                original[prefix + "cache_read", "logical_read"]["known_subtotal"]
                == (history + 1) * 1152,
                "MLA consumer",
            )
            reads = [("cache_append", 0, 8)]
        else:
            reads = [("convolution.window", 221184, 4), ("recurrence.state_float", 6291456, 4)]
        for suffix, payload, index in reads:
            m = metrics[prefix + suffix, "logical_read"]
            require(m["status"] == "known" and m["value"] == payload + index, prefix + suffix)
            credit += m["value"] - payload
    require(credit == 744, "index credit")
    for r in before["analysis"]["metrics"]:
        key, name, m = r["node_id"], r["name"], r["metric"]
        if key == owner and name in {"macs", "flops", "special_operations"}:
            require(m["status"] == "unknown" and m["value"] is None, "arithmetic")
            m["reason"] = m["evidence"]["explanation"] = REASON
        if name not in delta:
            continue
        if key in {root, phase, module}:
            require(m["status"] == "incomplete" and m["value"] is None, key)
            m["known_subtotal"] += delta[name]
        if key == owner:
            require(m["status"] == "unknown" and m["known_subtotal"] is None, "old producer")
            proof = metrics[key, name]["evidence"]
            require(proof["status"] == "conditional" and proof["reference"] == FORMULA, "source")
            lines = proof["assumptions"]
            require(
                len(lines) == 2 + len(details[name])
                and set(lines[2:])
                == {f"{field} = {size} B" for field, size in details[name].items()},
                name,
            )
            require(f"= {delta[name]} B/步" in proof["explanation"], "formula")
            m.update(
                status="incomplete",
                known_subtotal=delta[name],
                reason=REASON,
                formula_ref=FORMULA,
                evidence=proof,
            )
    return before, delta, credit


def adjust_producer_row(row, before, summary, delta, from_v5):
    root = before["scenario"]["id"]
    phase = root + ".decode"
    module = phase + ".metadata"
    owner = module + ".addressing"
    if from_v5:
        capacity.adjust_capacity_row(row, before, summary["extra"], True)
    key, name = row["node_id"], row["metric"]
    if key == owner:
        row.update(label=LABEL, unsupported_reason=REASON)
        if name in {"macs", "flops", "special_operations"}:
            row["reason"] = REASON
        if name in delta:
            row.update(
                status="incomplete",
                reason=REASON,
                known_subtotal=str(delta[name]),
                formula=FORMULA,
                metric_source=FORMULA,
            )
    elif key in {root, phase, module} and name in delta:
        row["known_subtotal"] = str(int(row["known_subtotal"]) + delta[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--from-v5", action="store_true")
    args = parser.parse_args()
    cases = {"first": (0, 20), "baseline": (4096, 20), "rate": (4096, 40), "history": (8192, 20)}
    cases.update({f"s{s}": (s, 20) for s in range(5758, 5762)})
    for name, (s, rate) in cases.items():
        print(
            json.dumps(verify(args.previous / name, args.current / name, s, rate, args.from_v5)),
            flush=True,
        )
