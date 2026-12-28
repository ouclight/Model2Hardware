"""F08-I05. Bind the I04 ledgers, exported bytes and offline browser checks."""

import argparse
import json
from pathlib import Path

from audit_f03_delivery import CASES, digest, read
from audit_f04_output import ROOT, P
from audit_f07_delivery import MODES, TARGETS, verify_bundles
from audit_f07_delivery import details as activation_checks

BASELINES = {
    "fused": (
        "327cd3aef7f8825c9e475b37017ad15270413f2a485c60dc3958674cad703a52",
        "f87529fc87c77f4a7c33aec44ecde98db4b55c50b91a34582e70ed6791f52e19",
    ),
    "materialized": (
        "b6e4b13ca71f76d3e29f1ba1d1c22d9c7568af58027f747ff023ecf01791d9ca",
        "a85be2620484a448126a2e0e29a50c840f61d6c14c257e897174bfd7f453d531",
    ),
}
ARITHMETIC = {
    0: (104393654272, 257874310251),
    4096: (114661310464, 278447371371),
    8192: (124928966656, 299020432491),
}


def require(ok, what):
    if not ok:
        raise ValueError(f"F08-I05 mismatch: {what}")


def check_case(root, inputs, mode, case, history, rate):
    source = inputs / case
    ledger = root / "ledger" / case
    for name in ("summary.json", "operators.csv", "groups.csv", "unsupported.csv"):
        require(
            digest(ledger / name) == digest(inputs / "ledger" / case / name), (mode, case, name)
        )
    summary = read(ledger / "summary.json")
    scenario = read(inputs / f"scenario-{case}.json")
    key = (mode, case)
    require(
        scenario["analysis_plan"] == f"kimi3.decode.vllm_0_34_0.latent_mla.counts_{mode}_v8"
        and (scenario["history_tokens"], scenario["target_tokens_per_second"]) == (history, rate),
        key,
    )
    hashes = tuple(
        digest(source / name) for name in ("kimi3_decode.json", "kimi3_decode.nodes.csv")
    )
    if case == "baseline":
        require(hashes == BASELINES[mode], (mode, "I04 hashes"))
    require(
        summary["artifact_sha256"] == hashes[0]
        and summary["scope"] == "F08-I04"
        and summary["formula_version"] == "m2-resource-20-decode-counts"
        and (summary["mode"], summary["history"], summary["rate"]) == (mode, history, rate)
        and summary["rows"] == (98422 if history else 98398)
        and summary["support"] == {"represented": 16170, "unsupported": 25}
        and summary["special"]
        == {
            "known": 4240 if history else 4216,
            "unknown": 25,
            "not_emitted": 11930 if history else 11954,
        }
        and summary["topk_comparisons"] == 513728,
        key,
    )
    capacity, r, w = TARGETS[case]
    delta = 589824 if mode == "materialized" else 0
    macs, flops = ARITHMETIC[history]
    expected = dict(
        resident_capacity=capacity,
        logical_read=r + delta,
        logical_write=w + delta,
        macs=macs,
        flops=flops,
        special_operations=None,
    )
    require(summary["root_subtotals"] == expected, (key, "subtotals"))
    return dict(
        history=history,
        rate=rate,
        metrics=summary["rows"],
        root=expected,
        input_json_sha256=hashes[0],
        input_csv_sha256=hashes[1],
    )


def details(root, mode, browser):
    result = activation_checks(root, mode, browser)
    receipt = read(root / f"interaction-baseline-{browser}.json")
    items = receipt["f08_boundary_checks"]
    expert = "layer.001.ffn.selected_experts."
    mla = "layer.003.attention."
    nodes = {
        "": ["F08-I04"],
        "layer.001.ffn.router.topk": ["5584 count", "F-C-COMPARE-2", "64 B", "128 个填充位置"],
        "layer.092.ffn.router.topk": ["5584 count", "0 MAC", "0 FLOPs"],
        mla + "query_format": ["identity", "0 MAC", "0 FLOPs", "0 B"],
        mla + "cache_format": ["identity", "无独立转换", "0 B"],
        mla + "cache_read": ["V 复用", "scale 加载", "unsupported", "incomplete"],
        "metadata.addressing": ["unsupported", "93 条控制边", "224 条有效字段记录", "不重复计入"],
    }
    tensors = {}
    for role in ("gate", "up", "down"):
        part = "w2" if role == "down" else "w13 的独立分区"
        nodes[expert + role + "_format"] = [part, "176160768 count", "176160768 FLOPs", "unknown"]
        tensors[expert + role + "_format.out"] = [part, "BF16", "格式解码不涉及累加"]
        tensors[expert + role + "_proj.out"] = [
            "MMA 输入 BF16",
            "累加 FP32",
            "乘法归 weighted" if role == "down" else "gate/up 合并写入 BF16 缓冲",
        ]
    actual = {(r["kind"], r["id"]): r["checked_text"] for r in items}
    require(len(actual) == len(items) == 16 and result["details"] == 88, browser)
    for kind, rows in (("node", nodes), ("tensor", tensors)):
        for name, terms in rows.items():
            key = (kind, P + name if name else ROOT)
            require(set(terms) <= set(actual.get(key, [])), (browser, key))
    result["counts"] = len(items)
    return result


def audit(directory, inputs):
    matrix = read(directory / "matrix.json")
    require(
        matrix == dict(artifacts=16, metric_rows=1574704, operators=259120, rate_invariant=True),
        "matrix",
    )
    reports = {
        mode: verify_bundles(directory / mode, inputs / mode, mode, check_case, details, require)
        for mode in MODES
    }
    require(
        len({reports[m][c]["sha256"]["report.html"] for m in MODES for c in CASES}) == 6,
        "distinct HTML",
    )
    return dict(
        reports=reports,
        matrix=matrix,
        repeat_identical=True,
        visual_acceptance="requires_human_review",
        review_sha256=reports["fused"]["baseline"]["sha256"]["report.html"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    summary = audit(args.directory, args.inputs)
    with (args.directory / "acceptance.json").open("x", encoding="utf-8") as f:
        print(json.dumps(summary, indent=2, sort_keys=True), file=f)
    print(summary["review_sha256"])
