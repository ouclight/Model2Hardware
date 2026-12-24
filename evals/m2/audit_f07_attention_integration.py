"""Independently reconstruct I04 exports from I03 or v6, including all ancestors."""

from collections import defaultdict

from audit_f07_boundaries import RULE, VERSION, main
from audit_f07_configuration import DIGEST, SPEC, require
from audit_f07_moe_integration import apply_moe

# (added R, added W, prior R, prior W). Combine the tmp write and wrapper copy.
KDA = {
    "q_proj": (14336, 98752, 176160768, None),
    "f_b_proj": (256, 24576, 3145728, None),
    "recurrence.gate_bias": (24576, 0, 49152, 0),
    "recurrence.beta_sigmoid": (192, 0, 0, 0),
    "recurrence.cast_back": (24576, 49152, 0, 0),
    "o_proj": (24576, 14336, 176160768, None),
}
MLA = {
    "q_a_proj": (14336, 4224, 22020096, None),
    "g_proj": (14336, 24576, 176160768, None),
    "q_norm.affine": (3072, 3072, 3072, None),
    "kv_norm.affine": (1024, 1024, 1024, None),
    "q_b_proj": (3072, 36864, 56623104, None),
    "gate_mul": (49152, 24576, None, None),
    "o_proj": (24576, 14336, 176160768, None),
}


def apply_attention(expected, actual, mode):
    analysis = expected["analysis"]
    changed = apply_moe(expected, actual, mode) if analysis["formula_version"] == VERSION else {}
    require(analysis["formula_version"] == "m2-resource-16-activation-moe", "I03 formula")
    analysis["formula_version"] = "m2-resource-17-activation-attention"
    scenario = expected["scenario"]
    root = scenario["id"]
    phase = root + ".decode"
    require(scenario["formats_and_conditions"]["mla_sigmoid_case"]["value"] == mode, "mode")
    for obj in (scenario, expected["ir"]["nodes"][0]):
        ev = obj["evidence"][-1]
        require(
            ev["reference"] == SPEC
            and ev["explanation"]
            == "F07-I03 已计跨层、首尾与 MoE 直接归约。尚未增加 Attention 激活。",
            "I03 scope",
        )
        obj["evidence"][-1] = dict(
            ev,
            explanation="F07-I04 已计跨层、首尾、MoE 和 Attention 条件激活访问。"
            "完整访问与临时峰值未知。",
        )
    parents = {n["id"]: n["parent_id"] for n in expected["ir"]["nodes"]}
    mla = MLA.copy()
    extra = 0
    if mode == "materialized":
        mla["output_sigmoid"] = (24576, 24576, None, None)
        extra = 24
    leaves = {}
    totals = defaultdict(int)
    for i in range(93):
        spec = mla if i % 4 == 3 or i == 92 else KDA
        for name, (read, write, r, w) in spec.items():
            node = f"{phase}.layer.{i:03d}.attention.{name}"
            leaves[node] = (r, w)
            while node:
                totals[node, "logical_read"] += read
                if write:
                    totals[node, "logical_write"] += write
                node = parents[node]
    require(
        len(leaves) == 582 + extra
        and totals[root, "logical_read"] == 8736960 + extra * 24576
        and totals[root, "logical_write"] == 15498432 + extra * 24576,
        "attention totals",
    )
    for row, new in zip(analysis["metrics"], actual["analysis"]["metrics"], strict=True):
        node, key = row["node_id"], row["name"]
        delta = totals.pop((node, key), 0)
        if not delta:
            continue
        m = row["metric"]
        ev = m["evidence"]
        read = key == "logical_read"
        copy = node.endswith(".recurrence.cast_back")
        known = copy and read
        prior = m["value"] if known else m["known_subtotal"]
        require(
            m["unit"] == "B"
            and m["status"] == ("known" if known else "unknown" if prior is None else "incomplete"),
            (node, key),
        )
        m["known_subtotal"] = (prior or 0) + delta
        if node in leaves:
            require(prior == leaves[node][0 if read else 1], "prior access")
            label = new["metric"]["reason"]
            direction = "读" if read else "写"
            previous = "未知" if prior is None else f" {prior} B"
            require(
                label.startswith(("KDA ", "MLA "))
                and label.endswith(
                    f"。逻辑{direction}原小计{previous}，本步增加 {delta} B。"
                    "其余物化和内部访问未知。"
                ),
                node,
            )
            if copy:
                require("runtime.copy_to_core 读写各 24576 B" in label, "copy")
            if node.endswith(".gate_mul"):
                require(("读取物化 sigmoid" if extra else "融合 sigmoid") in label, "gate")
            ev["assumptions"].extend(
                [
                    f"原依据 {m['formula_ref']}，{ev['reference']}。原说明 {ev['explanation']}",
                    f"F07 条件 SHA-256={DIGEST}",
                ]
            )
            ev.update(reference=RULE, explanation=label)
            m.update(reason=label, value=None, status="incomplete", formula_ref=RULE)
        elif node in (root, phase):
            require(
                ev["assumptions"][-1] == f"F07-I03 单步逻辑字节，MLA sigmoid = {mode}。"
                "已计 MoE 直接归约，Attention 激活和完整内部访问仍未计入。",
                "I03 scope",
            )
            ev["assumptions"][-1] = (
                f"F07-I04 单步逻辑字节，MLA sigmoid = {mode}。"
                "已计 KDA 复制和 MLA 分投影，内部访问、临时峰值和物理流量仍未知。"
            )
        require(m == new["metric"], (node, key))
        changed[node, key] = m
    require(not totals, "missing attention metrics")
    return changed


if __name__ == "__main__":
    main(__doc__, apply_attention)
