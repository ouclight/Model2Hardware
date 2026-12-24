"""F06-I04 independent layer, ancestor and complete export checks. No product imports."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import audit_f06_capacity as capacity
import audit_f06_producer as producer

VERSION = "m2-resource-14-addressing-consumer"
SCOPE = "F06-I04 已计请求块余量、有效行生产读写及 MLA 页号和长度读取。整池容量和完整流量未知。"
MLA = "F03-C3 有效 KV、Triton MLA 调用边界、共享 kv_b 与吸收投影。寻址见 F06。"
LABEL = "Triton MLA 已计有效 KV、页号和序列长度读取。其余寻址开销未知。"
REASON = "仅计有效 KV、INT32 页号和序列长度。scale、静态描述符及其他访问未知。"
FORMULA = "docs/M2_F06_INTEGRATION_SPEC.md#4-每步有效行动态字段"


def require(ok, label):
    if not ok:
        raise ValueError(f"F06-I04 mismatch: {label}")


def verify(previous, current, history, rate, from_v5):
    with (current / "kimi3_decode.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    summary = capacity.check_capacity(data, current, history, rate, VERSION)
    if from_v5:
        before, producer_delta, _ = producer.expected_producer(
            previous, data, history, summary, True
        )
    else:
        with (previous / "kimi3_decode.json").open(encoding="utf-8") as stream:
            before = json.load(stream)
    require(before["analysis"]["formula_version"] == producer.VERSION, "base version")
    before["analysis"]["formula_version"] = VERSION
    root = before["scenario"]["id"]
    phase = root + ".decode"
    for obj in (before["scenario"], before["ir"]["nodes"][0]):
        for evidence in obj["evidence"]:
            if evidence["explanation"] == producer.SCOPE:
                evidence["explanation"] = SCOPE
            if evidence["reference"] == "docs/M2_F03C_INTEGRATION_SPEC.md":
                evidence["explanation"] = MLA

    nodes = {n["id"]: n for n in before["ir"]["nodes"]}
    metrics = {(r["node_id"], r["name"]): r["metric"] for r in data["analysis"]["metrics"]}
    pages = history // 5760 + 1
    n = history + 1
    per_call = 4 * (pages + 1)
    delta = Counter()
    leaves = set()
    credit = 0
    for i in range(93):
        prefix = phase + f".layer.{i:03d}.attention."
        if i % 4 == 3 or i == 92:
            reads = [("cache_append", 0, 8)]
            owner = prefix + "cache_read"
            leaves.add(owner)
            node = nodes[owner]
            require(
                node["support"] == "unsupported" and node["operator"] == "unexpanded.cache_read",
                owner,
            )
            node.update(label=LABEL, unsupported_reason=LABEL)
            node["evidence"][0]["explanation"] = LABEL
            key = owner
            while key:
                delta[key] += per_call
                key = nodes[key]["parent_id"]
        else:
            reads = [("convolution.window", 221184, 4), ("recurrence.state_float", 6291456, 4)]
        for suffix, payload, index in reads:
            m = metrics[prefix + suffix, "logical_read"]
            require(m["status"] == "known" and m["value"] == payload + index, prefix + suffix)
            credit += m["value"] - payload
    require(credit == 744 and len(delta) == 74 and delta[root] == 24 * per_call, "credit or rollup")
    producer_key = phase + ".metadata.addressing"
    for direction, base in (("logical_read", 84), ("logical_write", 44)):
        m = metrics[producer_key, direction]
        require(
            m["status"] == "incomplete" and m["known_subtotal"] == base + 4 * (pages + 3), direction
        )
    for r in before["analysis"]["metrics"]:
        key, name, m = r["node_id"], r["name"], r["metric"]
        if name == "logical_read" and key in delta:
            require(m["status"] == "incomplete" and m["value"] is None, key)
            m["known_subtotal"] += delta[key]
        if key not in leaves:
            continue
        if name in {"macs", "flops", "special_operations"}:
            require(m["status"] == "unknown", name)
            m["reason"] = m["evidence"]["explanation"] = LABEL
        elif name == "logical_read":
            require(m["known_subtotal"] == n * 1152 + per_call, key)
            m.update(reason=REASON, formula_ref=FORMULA)
            proof = m["evidence"]
            proof["assumptions"].extend(
                [
                    "F06 条件 SHA-256="
                    + before["scenario"]["formats_and_conditions"]["hybrid_manifest_sha256"][
                        "value"
                    ],
                    "每次调用按唯一字段计量，不乘头数或分段数。未计物理重复加载。",
                ]
            )
            proof["explanation"] = (
                f"{key} 每次 decode_attention_fwd 读取有效 KV {n} × 1152 B，"
                f"input_block_tables {pages} × 4 B，seq_lens 1 × 4 B。{REASON}"
            )
        elif name == "logical_write":
            require(m["status"] == "known" and m["value"] == 0, key)
            m["evidence"]["explanation"] = f"{key} 仅读取缓存，当前槽写入归 latent_kv_write。"
    require(before.keys() == data.keys(), "fields")
    for key in before:
        require(before[key] == data[key], key)
    with (
        (previous / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as f,
        (current / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as g,
    ):
        left, right = csv.DictReader(f), csv.DictReader(g)
        require(left.fieldnames == right.fieldnames, "headers")
        count = 0
        for row, target in zip(left, right, strict=True):
            if from_v5:
                producer.adjust_producer_row(row, before, summary, producer_delta, True)
            key, name = row["node_id"], row["metric"]
            if name == "logical_read" and key in delta:
                row["known_subtotal"] = str(int(row["known_subtotal"]) + delta[key])
            if key in leaves:
                row.update(label=LABEL, unsupported_reason=LABEL)
                if name in {"macs", "flops", "special_operations"}:
                    row["reason"] = LABEL
                elif name == "logical_read":
                    row.update(reason=REASON, formula=FORMULA)
            require(row == target, (key, name))
            count += 1
        require(count == len(metrics) == (98446 if history == 0 else 98470), "count")
    return dict(
        history=history,
        rate=rate,
        added_read=delta[root],
        credited=credit,
        rows=count,
        read=metrics[root, "logical_read"]["known_subtotal"],
        write=metrics[root, "logical_write"]["known_subtotal"],
    )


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
