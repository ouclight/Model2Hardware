"""Reconcile both I04 modes with independent data, delivery and browser receipts."""

import argparse
import json
from pathlib import Path

from audit_f03_delivery import CASES, FILES, browser_checks, digest, read
from audit_f04_gated_norm import READ, ROOT, WRITE, check_csv, load, metrics
from audit_f04_output import CAP, P
from audit_f06_delivery import check_details as inherited_checks

MODES = ("fused", "materialized")
TARGETS = {
    "first": (1560602590336, 137537747924, 532963332),
    "baseline": (1560602590336, 137650994132, 532963332),
    "rate": (1560602590336, 137650994132, 532963332),
    "history": (1560761842816, 137764240440, 532963336),
}


def require(ok, what):
    if not ok:
        raise ValueError(f"F07-I05 mismatch: {what}")


def check_case(root, inputs, mode, case, history, rate):
    source = inputs / case
    data = load(source)
    scenario = data["scenario"]
    require(
        scenario == read(inputs / f"scenario-{case}.json")
        and scenario["analysis_plan"] == f"kimi3.decode.vllm_0_34_0.latent_mla.activation_{mode}_v7"
        and scenario["formats_and_conditions"]["mla_sigmoid_case"]["value"] == mode
        and (scenario["history_tokens"], scenario["target_tokens_per_second"]) == (history, rate)
        and data["analysis"]["formula_version"] == "m2-resource-17-activation-attention"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified"
        and not data["runtime_bindings"],
        (mode, case, "profile"),
    )
    ir = data["ir"]
    nodes = {n["id"]: n for n in ir["nodes"]}
    rows = metrics(data)
    require(
        len(nodes) == len(ir["nodes"]) == 18392
        and sum(n["support"] == "unsupported" for n in nodes.values()) == 349
        and len(ir["storages"]) == 17683
        and len(ir["tensors"]) == 18954
        and len(rows) == (98446 if case == "first" else 98470),
        case,
    )
    check_csv(source, nodes, rows)
    receipt = dict(mode=mode, history=history, rate=rate, rows=len(rows))
    for route in ("audit", "v6"):
        require(read(root / f"{route}-{case}.json") == receipt, (mode, case, route))
    capacity, r, w = TARGETS[case]
    delta = 589824 if mode == "materialized" else 0
    expected = {CAP: capacity, READ: r + delta, WRITE: w + delta}
    for node in (ROOT, ROOT + ".decode"):
        for field, value in expected.items():
            m = rows[node, field]["metric"]
            require(
                m["status"] == "incomplete" and m["value"] is None and m["known_subtotal"] == value,
                (case, node, field),
            )
    return dict(history=history, rate=rate, metrics=len(rows), root=expected)


def details(root, mode, browser):
    inherited_checks(root, browser)
    ui = read(root / f"interaction-baseline-{browser}.json")
    items = ui["f07_boundary_checks"]
    kda = "layer.000.attention."
    mla = "layer.003.attention."
    separate = mode == "materialized"
    expected = {
        "": f"MLA sigmoid = {mode}",
        "layer.012.pre_ffn.cast_back": "无额外复制",
        "final_attnres.cast_back": "143360 B",
        "output.final_norm.square": "runtime.hidden_selection",
        "layer.001.ffn.selected_experts.combine": "无 finalize 复制",
        "layer.001.ffn.merge": "后续消费归 AttnRes",
        kda + "q_proj": "98752 B",
        kda + "recurrence.beta_sigmoid": "192 B",
        kda + "recurrence.cast_back": "runtime.copy_to_core",
        mla + "q_a_proj": "4224 B",
        mla + "g_proj": "独立 gate 投影",
        mla + "output_sigmoid": "单独物化 sigmoid" if separate else "unknown",
        mla + "gate_mul": "读取物化 sigmoid" if separate else "融合 sigmoid",
        "layer.092.attention.o_proj": "门控后输出投影",
    }
    by_id = {item["id"]: item["checked_text"] for item in items if item["kind"] == "node"}
    require(len(by_id) == len(items) == len(expected), browser)
    for name, text in expected.items():
        require(text in by_id.get((P + name).rstrip("."), []), (browser, name))
    return dict(
        functional=len(ui["functional_checks"]),
        activation=len(items),
        details=sum(len(v) for k, v in ui.items() if k.endswith("_boundary_checks")),
    )


def audit(root, inputs, mode):
    return verify_bundles(root, inputs, mode, check_case, details, require)


def verify_bundles(root, inputs, mode, check_case, details, require):
    """Common offline bundle checks with version-specific data and detail assertions."""
    results = {}
    for case, (history, rate) in {**CASES, "first": (0, 20)}.items():
        result = check_case(root, inputs, mode, case, history, rate)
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
            and receipt["counts"]["storage"] == 17683
            and receipt["metrics"] == result["metrics"]
            and {"canonical_downloads", "all_original_fields", "all_presentation_records"}
            <= set(receipt["checks"])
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
        result.update(sha256=hashes, blocks=receipt["blocks"], offline_browsers={})
        for browser in ("chromium", "firefox"):
            checks = {"version": browser_checks(root, case, browser, hashes)}
            if case == "baseline":
                checks.update(details(root, mode, browser))
            result["offline_browsers"][browser] = checks
    require(
        {p.name: digest(p) for p in (root / "repeat").iterdir()} == results["baseline"]["sha256"],
        "repeat",
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    reports = {mode: audit(args.directory / mode, args.inputs / mode, mode) for mode in MODES}
    require(
        len({reports[m][n]["sha256"]["report.html"] for m in MODES for n in CASES}) == 6,
        "distinct reports",
    )
    summary = dict(
        reports=reports,
        repeat_identical=True,
        visual_acceptance="requires_human_review",
        review_sha256=reports["fused"]["baseline"]["sha256"]["report.html"],
    )
    with (args.directory / "acceptance.json").open("x", encoding="utf-8") as f:
        print(json.dumps(summary, indent=2, sort_keys=True), file=f)
    print(summary["review_sha256"])
