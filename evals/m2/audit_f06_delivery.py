"""F06-I05: reconcile trusted I04 data, dual audit receipts and offline reports."""

import argparse
import json
from pathlib import Path

from audit_f03_delivery import CASES, FILES, browser_checks, digest, read
from audit_f04_gated_norm import READ, ROOT, WRITE, check_csv, load, metrics
from audit_f04_output import CAP, P
from audit_f05_delivery import check_details as check_inherited
from audit_f06_consumer import VERSION

TARGETS = {
    "first": (1560602590336, 137462201108, 464532292),
    "baseline": (1560602590336, 137575447316, 464532292),
    "rate": (1560602590336, 137575447316, 464532292),
    "history": (1560761842816, 137688693624, 464532296),
}


def require(ok, message):
    if not ok:
        raise ValueError(f"F06-I05 mismatch: {message}")


def audit_receipts(root):
    records = {}
    for mode in ("i03", "v5"):
        lines = (root / f"compare-{mode}.jsonl").read_text(encoding="utf-8").splitlines()
        items = [json.loads(line) for line in lines]
        records[mode] = {(row["history"], row["rate"]): row for row in items}
        require(len(items) == len(records[mode]) == 8, mode)
    require(records["i03"] == records["v5"], "independent comparisons")
    for s in range(5758, 5762):
        row = records["i03"][s, 20]
        require(row["added_read"] == (192 if s < 5760 else 288) and row["credited"] == 744, s)
    return records["i03"]


def check_case(root, source, name, history, rate, receipt):
    data = load(source)
    scenario = data["scenario"]
    require(
        scenario == read(root / f"scenario-{name}.json")
        and scenario["analysis_plan"].endswith(".kda_conv_mla_semantics_weights_hybrid_v6")
        and (scenario["history_tokens"], scenario["target_tokens_per_second"]) == (history, rate)
        and data["analysis"]["formula_version"] == VERSION
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified"
        and not data["runtime_bindings"],
        name,
    )
    ir = data["ir"]
    nodes = {node["id"]: node for node in ir["nodes"]}
    rows = metrics(data)
    require(
        len(nodes) == len(ir["nodes"]) == 18392
        and sum(n["support"] == "unsupported" for n in nodes.values()) == 349
        and len(ir["storages"]) == 17683
        and len(ir["tensors"]) == 18954
        and len(rows) == (98446 if name == "first" else 98470),
        name,
    )
    check_csv(source, nodes, rows)
    expected = dict(zip((CAP, READ, WRITE), TARGETS[name], strict=True))
    for key, value in expected.items():
        m = rows[ROOT, key]["metric"]
        require(
            m["status"] == "incomplete" and m["value"] is None and m["known_subtotal"] == value,
            (name, key),
        )
    require(
        receipt["rows"] == len(rows)
        and receipt["credited"] == 744
        and receipt["added_read"] == (288 if name == "history" else 192)
        and receipt["read"] == expected[READ]
        and receipt["write"] == expected[WRITE],
        receipt,
    )
    return dict(history=history, rate=rate, metrics=len(rows), root=expected, addressing=receipt)


def check_details(root, browser):
    check_inherited(root, browser)
    ui = read(root / f"interaction-baseline-{browser}.json")
    items = ui["f06_boundary_checks"]
    expected = {
        ("node", ROOT + ".decode"),
        ("storage", P + "hybrid.kda_padding"),
        ("storage", P + "hybrid.unused_layers"),
        ("storage", P + "hybrid.mla_tail"),
        ("node", P + "metadata.addressing"),
        ("node", P + "layer.003.attention.cache_read"),
        ("node", P + "layer.092.attention.cache_read"),
    }
    require(
        len(items) == len(expected) and {(i["kind"], i["id"]) for i in items} == expected, browser
    )
    for item in items:
        if item["id"].endswith(("addressing", "cache_read")):
            require({"incomplete", "unsupported"} <= set(item["checked_text"]), item["id"])


def audit(root, inputs):
    records = audit_receipts(root)
    results = {}
    for case, (history, rate) in {**CASES, "first": (0, 20)}.items():
        result = check_case(root, inputs / case, case, history, rate, records[history, rate])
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
        result["sha256"] = hashes
        result["blocks"] = receipt["blocks"]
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
