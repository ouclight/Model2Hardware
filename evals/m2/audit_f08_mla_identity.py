"""Verify I03 against the original I02 export, independently of product modules."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

REF = "docs/M2_F08_INTEGRATION_SPEC.md#32-mla-与寻址"
SCOPE = "F08-I03 已计专家组缩放与解码请求，MLA 同型透传。缓存读取与寻址部分核算，Top-K 比较未知。"
CACHE = (
    "已读含当前行的有效 KV，V 复用同一份数据，另计页号和长度。"
    "scale 加载是否消除、额外访问及位置、掩码与索引运算未知。"
)
ADDRESS = (
    "已计有效行字段读写，长度加法归 length。93 条控制边涉及 224 条有效字段记录，"
    "消费端读取归 KDA 和 MLA。页号、槽位及索引扩展操作数未知，"
    "持久表更新、额外填充、暂存及静态描述符未计。"
)


def require(ok, key):
    if not ok:
        raise ValueError(f"F08-I03 mismatch: {key}")


def source(note):
    return [
        dict(
            status="conditional",
            reference=REF,
            explanation=note,
            assumptions=["单步 Decode，Triton MLA，BF16，NoPE，无 FP8，当前槽有效。"],
        )
    ]


def rebuild(data, mode):
    scenario = data["scenario"]
    require(
        scenario["analysis_plan"] == f"kimi3.decode.vllm_0_34_0.latent_mla.counts_{mode}_v8", "plan"
    )
    phase = scenario["id"] + ".decode"
    history = scenario["history_tokens"]
    n = history + 1
    pages = len(range(0, n, 5760))
    per_read = n * (512 + 64) * 2 + 4 * (pages + 1)
    producer = (96 + 4 * pages, 56 + 4 * pages)
    consumer = 744 + 24 * 4 * (pages + 1)
    analysis = data["analysis"]
    require(analysis["formula_version"] == "m2-resource-18-expert-format", "I02 formula")
    analysis["formula_version"] = "m2-resource-19-mla-format"
    nodes = {node["id"]: node for node in data["ir"]["nodes"]}
    for item in (scenario, nodes[scenario["id"]]):
        require(item["evidence"][-1]["explanation"].startswith("F08-I02 "), "I02 scope")
        item["evidence"][-1]["explanation"] = SCOPE
    roots = [
        key.removesuffix(".cache_append")
        for key in nodes
        if key.endswith(".attention.cache_append")
    ]
    require(len(roots) == 24, "MLA roots")
    addr = phase + ".metadata.addressing"
    expected = {addr: ADDRESS}
    ids = set()
    traffic = {addr: producer}
    controls = next(t["consumers"] for t in data["ir"]["tensors"] if t["id"] == addr + ".out")
    kda = {f"{phase}.layer.{i:03d}.attention" for i in range(93)} - set(roots)
    users = {r + ".cache_append" for r in roots} | {r + ".convolution.window" for r in kda}
    require(len(kda) == 69 and len(controls) == 93 and set(controls) == users, "control edges")
    for root in kda:
        traffic[root + ".convolution.window"] = (221184 + 4, 0)
        traffic[root + ".recurrence.state_float"] = (6291456 + 4, 0)
    for root in roots:
        for suffix, r, w in [
            ("q_concat", 110592, 110592),
            ("kv_concat", 1152, 0),
            ("cache_append", 8, 0),
            ("latent_kv_write", 0, 1152),
            ("cache_read", per_read, 0),
            ("qk", 110592, 0),
            ("latent_values", 0, 0),
            ("pv", 0, 98496),
        ]:
            traffic[root + "." + suffix] = (r, w)
        for name, src, label in [
            ("cache_format", "kv_concat", "缓存插入"),
            ("query_format", "q_concat", "查询"),
        ]:
            key = root + "." + name
            node = nodes[key]
            require(
                node["support"] == "unsupported" and node["operator"] == "unexpanded." + name, key
            )
            ids.add(key)
            traffic[key] = (0, 0)
            note = (
                f"{src} 后无独立转换、读写或额外驻留对象。拼接、查询读取及当前槽写入由原节点计费。"
            )
            node.update(
                label=label + " · BF16 同型透传",
                operator="identity",
                support="represented",
                unsupported_reason=None,
                evidence=source(note),
            )
        key = root + ".cache_read"
        expected[key] = CACHE
        nodes[key].update(
            label="有效 KV 读取（寻址未展开）",
            unsupported_reason=CACHE,
            evidence=source(f"{CACHE} 本层 {n} 行、{pages} 页，读取小计 {per_read} B。"),
        )
    nodes[addr].update(
        label="有效行寻址（部分核算）",
        unsupported_reason=ADDRESS,
        evidence=source(
            f"{ADDRESS} 生产端读写小计 {producer[0]}/{producer[1]} B，"
            f"消费端 {consumer} B 不重复计入。"
        ),
    )
    require(
        {k for k, v in nodes.items() if v["support"] == "unsupported"} == expected.keys(),
        "remaining gaps",
    )
    rows = []
    reads = {}
    resident = []
    special = Counter()
    for row in analysis["metrics"]:
        key, name, m = row["node_id"], row["name"], row["metric"]
        if key in traffic and name in ("logical_read", "logical_write"):
            if name == "logical_read":
                reads[key] = m["value"] if m["value"] is not None else m["known_subtotal"]
            amount = traffic[key][name == "logical_write"]
            partial = key == addr or (key in expected and name == "logical_read")
            require(
                m["status"] == ("incomplete" if partial else "known")
                and m["known_subtotal" if partial else "value"] == amount,
                (key, name),
            )
        if key in ids and name in ("macs", "flops", "special_operations", "resident_capacity"):
            if name == "resident_capacity":
                require(m["status"] == "incomplete" and m["known_subtotal"] == 0, key)
                resident.append(key)
                note = m["reason"].removesuffix(" 存在未知项；已知小计不是完整总量。")
            else:
                require(m["status"] == "unknown", key)
                if name == "special_operations":
                    continue
                note = "无显式浮点算术；不代表零字节或零延迟。"
                m["formula_ref"] = m["formula_ref"].replace("/F-C-UNKNOWN", "/F-C-MOVE-1")
            m.update(status="known", value=0, reason=None, known_subtotal=None)
            m["evidence"]["explanation"] = note
        if key in expected and name in ("macs", "flops", "special_operations"):
            require(m["status"] == "unknown", key)
            m["reason"] = m["evidence"]["explanation"] = expected[key]
        if name == "special_operations" and nodes[key]["kind"] == "operator":
            special[m["status"]] += 1
            if key == phase + ".metadata.length":
                require(m["value"] == 1, "length")
        rows.append(row)
    require(set(resident) == ids and len(ids) == 48, "resident")
    require(special == {"known": 4148 if history else 4124, "unknown": 117}, "special")
    require(len(rows) == (98422 if history else 98398), "rows")
    index_bytes = sum(
        reads[r + ".convolution.window"] - 221184 + reads[r + ".recurrence.state_float"] - 6291456
        for r in kda
    )
    index_bytes += sum(
        reads[r + ".cache_append"] + reads[r + ".cache_read"] - n * 1152 for r in roots
    )
    require(index_bytes == consumer, "consumer attribution")
    analysis["metrics"] = rows
    report = dict(
        mode=mode,
        history=history,
        rate=scenario["target_tokens_per_second"],
        rows=len(rows),
        pages=pages,
        per_layer_cache_read=per_read,
        producer=producer,
        consumer=index_bytes,
        controls=len(controls),
        special=special,
        resident_incomplete_zero_to_known_zero=resident,
        remaining=sorted(expected),
    )
    return ids, {k: nodes[k] for k in ids.union(expected)}, report


def compare(old, new, mode):
    with (old / "kimi3_decode.json").open() as stream:
        data = json.load(stream)
    ids, changed, report = rebuild(data, mode)
    with (new / "kimi3_decode.json").open() as stream:
        actual = json.load(stream)
    require(actual.keys() == data.keys(), "keys")
    for key in data:
        require(data[key] == actual[key], key)
    require(
        json.loads((new.parent / f"scenario-{new.name}.json").read_bytes()) == data["scenario"],
        "scenario",
    )
    with (
        (old / "kimi3_decode.nodes.csv").open(newline="") as before,
        (new / "kimi3_decode.nodes.csv").open(newline="") as after,
    ):
        left, right = csv.DictReader(before), csv.DictReader(after)
        require(left.fieldnames == right.fieldnames, "header")
        kept = (
            a for a in left if not (a["node_id"] in ids and a["metric"] == "special_operations")
        )
        for a, b, row in zip(kept, right, data["analysis"]["metrics"], strict=True):
            key = a["node_id"]
            require((key, a["metric"]) == (row["node_id"], row["name"]), key)
            if key in changed:
                node = changed[key]
                a.update(
                    label=node["label"],
                    support=node["support"],
                    unsupported_reason=node["unsupported_reason"] or "",
                    node_source=REF,
                )
                m = row["metric"]
                for field in ("value", "status", "known_subtotal", "reason"):
                    a[field] = "" if m[field] is None else str(m[field])
                a["formula"] = m["formula_ref"]
            require(a == b, (key, row["name"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("i02", type=Path)
    parser.add_argument("i03", type=Path)
    parser.add_argument("mode", choices=("fused", "materialized"))
    args = parser.parse_args()
    print(json.dumps(compare(args.i02, args.i03, args.mode), sort_keys=True))
