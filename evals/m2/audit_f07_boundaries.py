"""Rebuild I02 deltas independently from I01 (or v6) including every ancestor."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from audit_f07_configuration import DIGEST, SCOPE, SPEC, expected_configuration, require

RULE = SPEC + "#31-条件增量"
VERSION = "m2-resource-15-activation-boundaries"
NOTE = "F07-I02 已计跨层、Embedding、首层 dense 与选行。尚未增加 MoE 和 Attention 激活。"


def charges(phase):
    amounts = {
        phase + ".embedding.lookup": (0, 14336),
        phase + ".layer.000.ffn.gate_proj": (14336, 135168),
        phase + ".layer.000.ffn.situ.cast_back": (135168, 67584),
        phase + ".layer.000.ffn.down_proj": (67584, 14336),
        phase + ".output.final_norm.square": (14336, 14336),
        phase + ".final_attnres.cast_back": (143360, 28672),
    }
    resets = {0, 12, 24, 36, 48, 60, 72, 84}
    for i in range(93):
        layer = phase + f".layer.{i:03d}."
        blocks = sum(k < i for k in resets)
        amounts[layer + "pre_attention.cast_back"] = (
            (1 + blocks + int(i > 0)) * 14336,
            (1 + int(i > 0) + int(i in resets)) * 14336,
        )
        amounts[layer + "pre_ffn.cast_back"] = (
            (blocks + 2) * 14336,
            14336 if i in resets else 28672,
        )
    require(
        len(amounts) == 192
        and list(map(sum, zip(*amounts.values(), strict=True))) == [17162240, 5593088],
        "deltas",
    )
    return amounts


def apply_boundaries(expected, actual, mode):
    scenario = expected["scenario"]
    root = scenario["id"]
    phase = root + ".decode"
    parents = {n["id"]: n["parent_id"] for n in expected["ir"]["nodes"]}
    require(
        len(parents) == 18392
        and scenario["formats_and_conditions"]["mla_sigmoid_case"]["value"] == mode,
        "profile or graph",
    )
    leaves = charges(phase)
    totals = defaultdict(int)
    for owner, pair in leaves.items():
        node = owner
        while node:
            for direction, inc in zip(("logical_read", "logical_write"), pair, strict=True):
                if inc:
                    totals[node, direction] += inc
            node = parents[node]
    for obj in (scenario, expected["ir"]["nodes"][0]):
        evidence = obj["evidence"][-1]
        require(evidence["reference"] == SPEC and evidence["explanation"] == SCOPE, "old scope")
        obj["evidence"][-1] = dict(evidence, explanation=NOTE)
    analysis = expected["analysis"]
    require(analysis["formula_version"] == "m2-resource-14-addressing-consumer", "base formula")
    analysis["formula_version"] = VERSION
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
            m["status"] in {"unknown", "incomplete"} and m["unit"] == "B" and m["value"] is None,
            "prior access",
        )
        m["known_subtotal"] = (prior or 0) + delta
        if node in leaves:
            require(
                (prior is not None)
                == (
                    node.endswith("final_norm.square")
                    or (key == "logical_read" and node.endswith(("ffn.gate_proj", "ffn.down_proj")))
                ),
                "unexpected credit",
            )
            label = new["metric"]["reason"]
            direction = "读" if key == "logical_read" else "写"
            previous = "未知" if prior is None else f" {prior} B"
            require(
                f"逻辑{direction}原小计{previous}，本步增加 {delta} B" in label, "leaf explanation"
            )
            if node.endswith("final_norm.square"):
                require("runtime.hidden_selection" in label and "索引未计" in label, "selection")
            if node.endswith("pre_ffn.cast_back"):
                reset = int(node.split(".layer.")[1][:3]) % 12 == 0
                require(("无额外复制" in label) == reset, "reset alias")
            ev["assumptions"].extend(
                [
                    f"原依据 {m['formula_ref']}，{ev['reference']}。原说明 {ev['explanation']}",
                    f"F07 条件 SHA-256={DIGEST}",
                ]
            )
            ev.update(reference=RULE, explanation=label)
            m.update(reason=label, status="incomplete", formula_ref=RULE)
        elif node in (root, phase):
            ev["assumptions"].append(
                f"F07-I02 单步逻辑字节，MLA sigmoid = {mode}。"
                "尚未增加 MoE、Attention 激活和完整内部访问。"
            )
        changed[node, key] = m
    require(not totals, "missing owner")
    return changed


def verify(expected, actual, mode):
    changed = apply_boundaries(expected, actual, mode)
    require(expected == actual, "full JSON")
    return changed


def compare(previous, current, mode, from_v6, *, transform=None):
    if from_v6:
        expected = expected_configuration(previous, mode)
    else:
        expected = json.loads((previous / "kimi3_decode.json").read_bytes())
    actual = json.loads((current / "kimi3_decode.json").read_bytes())
    if transform is None:
        changed = verify(expected, actual, mode)
    else:
        changed = apply_boundaries(expected, actual, mode) if from_v6 else {}
        changed.update(transform(expected, actual, mode))
        require(expected == actual, "full JSON")
    scenario = actual["scenario"]
    require(
        json.loads((current.parent / f"scenario-{current.name}.json").read_bytes()) == scenario,
        "scenario",
    )
    count = 0
    with (
        (previous / "kimi3_decode.nodes.csv").open(newline="") as f,
        (current / "kimi3_decode.nodes.csv").open(newline="") as g,
    ):
        left, right = csv.DictReader(f), csv.DictReader(g)
        require(left.fieldnames == right.fieldnames, "headers")
        for row, new in zip(left, right, strict=True):
            node, key = row["node_id"], row["metric"]
            if from_v6:
                row["analysis_plan"] = scenario["analysis_plan"]
                if node == scenario["id"]:
                    row["node_source"] += ";" + SPEC
            if (node, key) in changed:
                m = changed.pop((node, key))
                row.update(
                    known_subtotal=str(m["known_subtotal"]),
                    value="" if m["value"] is None else str(m["value"]),
                    reason=m["reason"],
                    status=m["status"],
                    formula=m["formula_ref"],
                    metric_source=m["evidence"]["reference"],
                )
            require(row == new, (node, key))
            count += 1
    require(not changed and count == len(actual["analysis"]["metrics"]), "CSV coverage")
    return dict(
        mode=mode,
        history=scenario["history_tokens"],
        rate=scenario["target_tokens_per_second"],
        rows=count,
    )


def main(description, transform=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("mode", choices=["fused", "materialized"])
    parser.add_argument("--from-v6", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.previous, args.current, args.mode, args.from_v6, transform=transform)
        )
    )


if __name__ == "__main__":
    main(__doc__)
