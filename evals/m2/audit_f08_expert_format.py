"""Rebuild I02 JSON and CSV changes from verified I01 files, without product imports."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

T = 176160768
REF = "docs/M2_F08_INTEGRATION_SPEC.md#31-专家格式精度与费用"
SCOPE = "F08-I02 已计专家组缩放与解码请求，投影精度为条件值。MLA 格式与 Top-K 比较仍待接入。"
NOTE = "每个选中权重计一次组缩放乘法及一次逻辑解码请求。指数修正、加载重排与重复解码不另计。"


def require(ok, key):
    if not ok:
        raise ValueError(f"F08-I02 mismatch: {key}")


def evidence(text):
    return dict(
        status="conditional",
        reference=REF,
        explanation=text,
        assumptions=[
            "Marlin W4A16，BF16 输入，无零点、hook 或输入路由加权，非原子、FP32 归约。",
            "E8M0 码 0 位移后为零，255 不在有限值证明内。未读取实际分布。",
        ],
    )


def specialize(data, mode):
    scenario = data["scenario"]
    require(
        scenario["analysis_plan"] == f"kimi3.decode.vllm_0_34_0.latent_mla.counts_{mode}_v8", mode
    )
    nodes = {x["id"]: x for x in data["ir"]["nodes"]}
    tensors = {x["id"]: x for x in data["ir"]["tensors"]}
    for item in (scenario, nodes[scenario["id"]]):
        require(item["evidence"][-1]["explanation"].startswith("F08-I01 "), "old scope")
        item["evidence"][-1]["explanation"] = SCOPE
    analysis = data["analysis"]
    require(analysis["formula_version"] == "m2-resource-17-activation-attention", "old formula")
    analysis["formula_version"] = "m2-resource-18-expert-format"
    leaves = set()
    for i in range(1, 93):
        root = f"{scenario['id']}.decode.layer.{i:03d}.ffn.selected_experts."
        for role in ("gate", "up", "down"):
            prefix = root + role
            key = prefix + "_format"
            leaves.add(key)
            node = nodes[key]
            require(
                node["operator"] == "unexpanded." + role + "_format"
                and node["support"] == "unsupported",
                key,
            )
            part = "w2" if role == "down" else "w13 的独立分区"
            source = evidence(
                f"{role} 使用 {part}。每 32 个 K 元素共享 E8M0 scale，"
                "E2M1 恢复为 BF16 寄存器操作数。packed 和 scale 已在 gather 计读，无额外驻留对象。"
            )
            node.update(
                operator="mxfp4_group_decode",
                support="represented",
                unsupported_reason=None,
                label=f"{role} · MXFP4 按组解码",
                evidence=[source],
            )
            fmt = tensors[key + ".out"]
            proj = tensors[prefix + "_proj.out"]
            k, n = (3072, 3584) if role == "down" else (3584, 3072)
            require(
                fmt["shape"]["value"] == [16, k, n] and proj["shape"]["value"] == [1, 1, 16, n], key
            )
            for tensor in (fmt, proj):
                for field in (
                    "compute_dtype",
                    "storage_dtype",
                    "accumulation_dtype",
                    "stored_shape",
                ):
                    require(tensor[field]["value"] is None, (key, field))
                tensor["compute_dtype"] = dict(value="BF16", reason=None)
            fmt["accumulation_dtype"] = dict(value=None, reason="格式解码不涉及累加。")
            fmt["evidence"].append(source)
            proj["accumulation_dtype"] = dict(value="FP32", reason=None)
            tail = (
                "down 先路由加权再写回 BF16，乘法归 weighted。"
                if role == "down"
                else "gate/up 合并写入 BF16 缓冲，不推断独立存储。"
            )
            proj["evidence"].append(evidence("MMA 输入 BF16，累加 FP32。" + tail))
    require(sum(n["support"] == "unsupported" for n in nodes.values()) == 73, "unsupported")
    return nodes, leaves


def rebuild(metrics, nodes, leaves):
    changes = Counter()
    blocked = set()
    for key, node in nodes.items():
        if key in leaves or node["support"] == "unsupported":
            parent = node["parent_id"]
            while parent:
                if key in leaves:
                    changes[parent] += 1
                else:
                    blocked.add(parent)
                parent = nodes[parent]["parent_id"]
    resident = []
    special = Counter()
    for row in metrics:
        key, name, m = row["node_id"], row["name"], row["metric"]
        if key in leaves and name in ("flops", "macs", "special_operations"):
            require(m["status"] == "unknown", (key, name))
            m.update(
                status="known",
                value=0 if name == "macs" else T,
                reason=None,
                formula_ref=m["formula_ref"].replace("/F-C-UNKNOWN", "/F-C-MXFP4-1"),
            )
            m["evidence"]["explanation"] = NOTE
        elif (key in changes and name in ("flops", "macs")) or (
            key in leaves and name == "resident_capacity"
        ):
            require(m["status"] == "incomplete", (key, name))
            value = m["known_subtotal"] + (changes[key] * T if name == "flops" else 0)
            if name == "resident_capacity":
                require(value == 0, key)
                resident.append(key)
            if key in blocked:
                m["known_subtotal"] = value
            else:
                m.update(status="known", value=value, known_subtotal=None, reason=None)
                m["evidence"]["explanation"] = m["evidence"]["explanation"].removesuffix(
                    " 存在未知项；已知小计不是完整总量。"
                )
        if nodes[key]["kind"] == "operator" and name == "special_operations":
            special[m["status"]] += 1
    require(set(resident) == leaves and special["unknown"] == 165, "leaf statuses")
    return dict(resident_incomplete_zero_to_known_zero=resident, special=special)


def check_charges(data, leaves):
    """Recompute packed/scale partitions from the full bank, independently of the I01 diff."""
    stores = {s["id"]: s for s in data["ir"]["storages"]}
    metrics = {(r["node_id"], r["name"]): r["metric"] for r in data["analysis"]["metrics"]}
    banks = {}
    total = 0
    for key in leaves:
        prefix = key.removesuffix("_format")
        parent, role = prefix.rsplit(".", 1)
        group, halves = ("w2", 1) if role == "down" else ("w13", 2)
        elements = 896 * 3584 * 3072 * halves
        selected = 0
        for suffix, width in (("weight", 2), ("weight_scale", 32)):
            sid = f"{parent}.{group}_{suffix}.storage"
            expected = elements // width
            capacity = stores[sid]["capacity"]
            require(capacity["status"] == "known" and capacity["value"] == expected, sid)
            banks[sid] = expected
            selected += expected // halves // 896 * 16
        read = metrics[prefix + "_gather", "logical_read"]
        require(read["status"] == "incomplete" and read["known_subtotal"] == selected, prefix)
        total += selected
        for direction in ("logical_read", "logical_write"):
            require(metrics[key, direction]["status"] == "unknown", (key, direction))
        for name, count in (("macs", T), ("flops", 2 * T)):
            require(metrics[prefix + "_proj", name]["value"] == count, (prefix, name))
    require(len(banks) == 368 and sum(banks.values()) == 1446456066048, "bank capacity")
    require(total == 25829572608, "selected payload")
    return dict(gather_bytes=total, bank_bytes=sum(banks.values()))


def compare(old, new, mode):
    with (old / "kimi3_decode.json").open() as stream:
        expected = json.load(stream)
    nodes, leaves = specialize(expected, mode)
    metrics = expected["analysis"]["metrics"]
    summary = rebuild(metrics, nodes, leaves)
    with (new / "kimi3_decode.json").open() as stream:
        actual = json.load(stream)
    for key in expected:
        require(actual[key] == expected[key], key)
    require(actual.keys() == expected.keys(), "keys")
    summary.update(check_charges(actual, leaves))
    scenario = expected["scenario"]
    first = scenario["history_tokens"] == 0
    require(len(metrics) == (98446 if first else 98470), "metrics")
    require(summary["special"]["known"] == (4124 if first else 4148), "special counts")
    require(
        json.loads((new.parent / f"scenario-{new.name}.json").read_bytes()) == scenario, "scenario"
    )
    with (
        (old / "kimi3_decode.nodes.csv").open(newline="") as before,
        (new / "kimi3_decode.nodes.csv").open(newline="") as after,
    ):
        left, right = csv.DictReader(before), csv.DictReader(after)
        require(left.fieldnames == right.fieldnames, "header")
        for a, b, row in zip(left, right, metrics, strict=True):
            key = a["node_id"]
            require((key, a["metric"]) == (row["node_id"], row["name"]), key)
            if key in leaves:
                a.update(
                    label=nodes[key]["label"],
                    support="represented",
                    unsupported_reason="",
                    node_source=REF,
                )
            m = row["metric"]
            for field in ("value", "status", "known_subtotal", "reason"):
                a[field] = "" if m[field] is None else str(m[field])
            a["formula"] = m["formula_ref"]
            require(a == b, (key, row["name"]))
    return dict(
        mode=mode,
        history=scenario["history_tokens"],
        rate=scenario["target_tokens_per_second"],
        rows=len(metrics),
        extra_flops=len(leaves) * T,
        **summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("i01", type=Path)
    parser.add_argument("i02", type=Path)
    parser.add_argument("mode", choices=("fused", "materialized"))
    args = parser.parse_args()
    print(json.dumps(compare(args.i01, args.i02, args.mode), sort_keys=True))
