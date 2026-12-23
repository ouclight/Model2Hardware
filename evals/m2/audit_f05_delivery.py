"""Check F05 v5 data, incremental audit receipts and offline delivery as one set."""

import argparse
import json
from pathlib import Path

from audit_f03_delivery import CASES, FILES, browser_checks, digest, read
from audit_f04_gated_norm import READ, ROOT, WRITE, check_csv, load, metrics
from audit_f04_output import CAP, HEAD, NORM, P


def require(ok, context):
    if not ok:
        raise ValueError(f"F05-I05 mismatch: {context}")


def check_case(root, inputs, case, history, rate):
    source = inputs / case
    data = load(source)
    scenario = data["scenario"]
    require(
        scenario == read(root / f"scenario-{case}.json")
        and scenario["analysis_plan"].endswith(".kda_conv_mla_semantics_weights_v5")
        and (scenario["history_tokens"], scenario["target_tokens_per_second"]) == (history, rate)
        and data["analysis"]["formula_version"] == "m2-resource-11-weight-reads"
        and data["analysis"]["completeness"] == "partial"
        and not data["runtime_bindings"]
        and data["semantic_coverage"] == "not_verified",
        case,
    )
    ir = data["ir"]
    nodes = {n["id"]: n for n in ir["nodes"]}
    rows = metrics(data)
    require(
        len(nodes) == len(ir["nodes"]) == 18392
        and sum(n["support"] == "unsupported" for n in nodes.values()) == 349
        and len(ir["storages"]) == 17680
        and len(ir["tensors"]) == 18954
        and len(rows) == (98446 if case == "first" else 98470),
        case,
    )
    check_csv(source, nodes, rows)
    # History changes the 24 MLA caches; token rate does not change logical bytes.
    cache = history * 24 * 576 * 2
    expected = {CAP: 1560414980224 + cache, READ: 137462200816 + cache, WRITE: 464532232}
    for name, subtotal in expected.items():
        metric = rows[ROOT, name]["metric"]
        require(
            metric["status"] == "incomplete"
            and metric["value"] is None
            and metric["known_subtotal"] == subtotal,
            (case, name),
        )
    require(
        rows[HEAD, READ]["metric"]["value"] == 2348824576
        and rows[NORM + "affine", READ]["metric"]["known_subtotal"] == 14336,
        case,
    )
    evidence = {}
    for stage, count, total in (
        ("base_weights", 3234, 113958914176 + cache),
        ("expert_banks", 554, expected[CAP]),
        ("weight_reads", 3602, expected[READ]),
    ):
        record = read(root / f"{stage}-{case}.json")
        require(record["affected_nodes"] == count and record["root_bytes"] == total, (stage, case))
        if stage == "weight_reads":
            require(record["root_delta"] == 136341837056, case)
        else:
            require((record["history"], record["rate"]) == (history, rate), case)
        evidence[stage] = record
    config = read(root / f"configuration-{case}.json")
    require(config == dict(history=history, rate=rate, metrics=len(rows), csv_rows=len(rows)), case)
    return dict(history=history, rate=rate, metrics=len(rows), root=expected, increments=evidence)


def check_details(root, browser):
    ui = read(root / f"interaction-baseline-{browser}.json")
    expert = P + "layer.001.ffn.selected_experts."
    expected = {
        ROOT,
        P + "embedding.lookup",
        "language_model.model.layers.0.self_attention_res_norm.weight.storage",
        P + "layer.001.ffn.shared.gate_proj",
        expert + "w13_weight.storage",
        expert + "w13_weight_scale.storage",
        expert + "gate_gather",
        expert + "up_gather",
        expert + "down_gather",
        NORM + "affine",
        HEAD,
    }
    items = ui["f05_boundary_checks"]
    require(len(items) == len(expected) and {item["id"] for item in items} == expected, browser)
    require(
        len(ui["f04_boundary_checks"]) == 11
        and any(
            i["id"] == P + "layer.000.attention.output_norm.affine" and "256 B" in i["checked_text"]
            for i in ui["f04_boundary_checks"]
        ),
        browser,
    )


def audit(root, inputs):
    results = {}
    for case, (history, rate) in {**CASES, "first": (0, 20)}.items():
        result = check_case(root, inputs, case, history, rate)
        results[case] = result
        if case == "first":
            continue
        report = root / case
        require({p.name for p in report.iterdir()} == FILES, case)
        hashes = {name: digest(report / name) for name in FILES}
        receipt = read(root / f"delivery-{case}.json")
        require(
            receipt["status"] == "delivery_data_verified"
            and receipt["counts"]["binding"] == 0
            and receipt["metrics"] == result["metrics"]
            and {k: v["sha256"] for k, v in receipt["files"].items()} == hashes,
            case,
        )
        for name, source in (
            ("analysis.json", "kimi3_decode.json"),
            ("nodes.csv", "kimi3_decode.nodes.csv"),
        ):
            require(hashes[name] == digest(inputs / case / source), (case, name))
            if case == "baseline":
                require(hashes[name] == digest(inputs / "repeat" / source), name)
        result["sha256"] = hashes
        result["offline_browsers"] = {}
        for browser in ("chromium", "firefox"):
            result["offline_browsers"][browser] = browser_checks(root, case, browser, hashes)
            if case == "baseline":
                check_details(root, browser)
    require(
        {p.name: digest(p) for p in (root / "repeat").iterdir()} == results["baseline"]["sha256"],
        "repeat",
    )
    return dict(cases=results, repeat_identical=True, visual_acceptance="requires_human_review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    summary = audit(args.directory, args.inputs)
    with (args.directory / "acceptance.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(summary, indent=2, sort_keys=True), file=stream)
