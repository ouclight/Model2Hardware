"""Reconstruct F07-I03 from I02 or v6 exports without product imports."""

from collections import defaultdict

from audit_f07_boundaries import NOTE, RULE, VERSION, main
from audit_f07_configuration import DIGEST, SPEC, require

# Per layer: added read/write and existing weight read, all in bytes.
ACCESS = {
    "router.projection": (14336, 3584, 12845056),
    "routed_down_proj": (14336, 7168, 51380224),
    "selected_experts.gate_proj": (7168, 196608, None),
    "selected_experts.situ.cast_back": (196608, 98304, None),
    "selected_experts.down_proj": (98304, 114688, None),
    "selected_experts.combine": (114688, 7168, None),
    "routed_norm.affine": (7168, 7168, 7168),
    "routed_up_proj": (7168, 14336, 51380224),
    "shared.gate_proj": (14336, 24576, 88080384),
    "shared.situ.cast_back": (24576, 12288, None),
    "shared.down_proj": (12288, 14336, 88080384),
    "merge": (28672, 14336, None),
}


def apply_moe(expected, actual, mode):
    scenario = expected["scenario"]
    root = scenario["id"]
    phase = root + ".decode"
    analysis = expected["analysis"]
    require(analysis["formula_version"] == VERSION, "I02 formula")
    require(scenario["formats_and_conditions"]["mla_sigmoid_case"]["value"] == mode, "mode")
    analysis["formula_version"] = "m2-resource-16-activation-moe"
    for obj in (scenario, expected["ir"]["nodes"][0]):
        ev = obj["evidence"][-1]
        require(ev["reference"] == SPEC and ev["explanation"] == NOTE, "I02 scope")
        obj["evidence"][-1] = dict(
            ev, explanation="F07-I03 已计跨层、首尾与 MoE 直接归约。尚未增加 Attention 激活。"
        )
    parents = {n["id"]: n["parent_id"] for n in expected["ir"]["nodes"]}
    leaves = {
        f"{phase}.layer.{i:03d}.ffn.{name}": values
        for i in range(1, 93)
        for name, values in ACCESS.items()
    }
    totals = defaultdict(int)
    for owner, (read, write, _) in leaves.items():
        node = owner
        while node:
            totals[node, "logical_read"] += read
            totals[node, "logical_write"] += write
            node = parents[node]
    require(
        len(leaves) == 1104
        and totals[root, "logical_read"] == 49647616
        and totals[root, "logical_write"] == 47339520,
        "MoE totals",
    )
    changed = {}
    for row, new in zip(analysis["metrics"], actual["analysis"]["metrics"], strict=True):
        node, key = row["node_id"], row["name"]
        delta = totals.pop((node, key), 0)
        if not delta:
            continue
        m = row["metric"]
        ev = m["evidence"]
        prior = m["known_subtotal"]
        require(
            m["status"] in {"unknown", "incomplete"} and m["value"] is None and m["unit"] == "B",
            (node, key),
        )
        m["known_subtotal"] = (prior or 0) + delta
        if node in leaves:
            read = key == "logical_read"
            require(prior == (leaves[node][2] if read else None), "MoE prior")
            label = new["metric"]["reason"]
            direction = "读" if read else "写"
            previous = "未知" if prior is None else f" {prior} B"
            require(
                label.startswith("MoE ")
                and label.endswith(
                    f"。逻辑{direction}原小计{previous}，本步增加 {delta} B。"
                    "其余物化和内部访问未知。"
                ),
                node,
            )
            if node.endswith(".combine"):
                require("直接写调用方目标" in label and "无 finalize 复制" in label, "combine")
            ev["assumptions"].extend(
                [
                    f"原依据 {m['formula_ref']}，{ev['reference']}。原说明 {ev['explanation']}",
                    f"F07 条件 SHA-256={DIGEST}",
                ]
            )
            ev.update(reference=RULE, explanation=label)
            m.update(reason=label, status="incomplete", formula_ref=RULE)
        elif node in (root, phase):
            require(
                ev["assumptions"][-1] == f"F07-I02 单步逻辑字节，MLA sigmoid = {mode}。"
                "尚未增加 MoE、Attention 激活和完整内部访问。",
                "I02 assumptions",
            )
            ev["assumptions"][-1] = (
                f"F07-I03 单步逻辑字节，MLA sigmoid = {mode}。"
                "已计 MoE 直接归约，Attention 激活和完整内部访问仍未计入。"
            )
        changed[node, key] = m
    require(not totals, "missing MoE owner")
    return changed


if __name__ == "__main__":
    main(__doc__, apply_moe)
