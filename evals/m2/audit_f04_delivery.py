"""F04-I05: check four rebuilt cases, three offline deliveries and a repeated export."""

import argparse
import json
from pathlib import Path

from audit_f03_delivery import CASES, FILES, browser_checks, digest, read
from audit_f04_gated_norm import READ, ROOT, WRITE, check_csv, load, metrics, require
from audit_f04_output import CAP, HEAD, NORM, POST, SAMPLE, P

# Fixed snapshot, from F04 §§3–4. The initial slot has 24 fewer max comparisons.
BASE = {"baseline": 1233609968, "rate": 1233609968, "history": 1346856176, "first": 1120363760}


def check_case(directory, scenario, case):
    data = load(directory)
    require(
        data["scenario"] == scenario
        and scenario["analysis_plan"].endswith(".kda_conv_mla_semantics_v4"),
        case,
    )
    require(
        data["analysis"]["formula_version"] == "m2-resource-8-decode-output"
        and data["analysis"]["completeness"] == "partial"
        and not data["runtime_bindings"]
        and data["semantic_coverage"] == "not_verified",
        case,
    )
    nodes = {n["id"]: n for n in data["ir"]["nodes"]}
    tensors = {t["id"]: t for t in data["ir"]["tensors"]}
    require(
        len(nodes) == 18392 and sum(n["support"] == "unsupported" for n in nodes.values()) == 349,
        case,
    )
    rows = metrics(data)
    require(len(rows) == (98446 if case == "first" else 98470), case)
    check_csv(directory, nodes, rows)

    def amount(key, name, value, status="known"):
        m = rows[key, name]["metric"]
        require(
            m["status"] == status
            and m["value"] == (value if status == "known" else None)
            and m["known_subtotal"] == (value if status == "incomplete" else None),
            (case, key, name),
        )

    def access(key, r, w):
        require(nodes[key]["support"] == "represented", key)
        amount(key, READ, r, "unknown" if r is None else "known")
        amount(key, WRITE, w)

    for i in range(92):
        if i % 4 == 3:
            continue
        a = P + f"layer.{i:03d}.attention."
        for op in ("square", "reduce", "epsilon", "rsqrt", "normalize", "affine"):
            access(
                a + "output_norm." + op,
                {"square": 24576, "affine": None}.get(op, 0),
                384 if op == "rsqrt" else 0,
            )
        access(a + "output_gate_heads", 0, 0)
        access(a + "output_sigmoid", 24576, 0)
        access(a + "output_gated", 0, 24576)
        for name in ("output_gated", "flatten"):
            require(
                tensors[a + name + ".out"]["storage_id"] == a + "recurrence.cast_back.out.storage",
                a,
            )
    for i in range(1, 93):
        r = P + f"layer.{i:03d}.ffn.router."
        for op in (
            "sigmoid",
            "corrected",
            "topk",
            "gather",
            "sum",
            "epsilon",
            "renormalize",
            "scale",
            "runtime_routing",
        ):
            access(
                r + op,
                3584 if op in ("sigmoid", "corrected") else 0,
                64 if op in ("topk", "runtime_routing") else 0,
            )
        require(
            tensors[r + "corrected.out"]["consumers"] == [r + "topk"]
            and r + "gather" in tensors[r + "sigmoid.out"]["consumers"]
            and tensors[r + "topk.out"]["storage_dtype"]["value"] == "INT32",
            r,
        )
        amount(r + "topk", "special_operations", None, "unknown")
    amount(NORM + "square", READ, 14336, "incomplete")
    amount(NORM + "affine", WRITE, 14336)
    amount(HEAD, READ, 14336, "incomplete")
    amount(HEAD, WRITE, 327680)
    amount(HEAD, "macs", 1174405120)
    amount(HEAD, "flops", 2348810240)
    access(POST, 0, 0)
    require(
        tensors[POST + ".out"]["storage_id"] == tensors[HEAD + ".out"]["storage_id"]
        and tensors[POST + ".out"]["storage_dtype"]["value"] == "BF16"
        and tensors[SAMPLE + ".out"]["storage_dtype"]["value"] == "INT64",
        POST,
    )
    amount(SAMPLE, READ, 327680 + 160 * 4 + 8, "incomplete")
    amount(SAMPLE, WRITE, 160 * 12 + 8)
    amount(SAMPLE, "special_operations", 163839)
    s = scenario["history_tokens"]
    expected = {READ: BASE[case], WRITE: 464532232, CAP: 1097825152 + s * 24 * 576 * 2}
    for name, value in expected.items():
        amount(ROOT, name, value, "incomplete")
    if s == 4096:
        amount(ROOT, "macs", 114661310464, "incomplete")
        amount(ROOT, "flops", 229826999403, "incomplete")
    return {
        "root": expected,
        "metrics": len(rows),
        "history": s,
        "rate": scenario["target_tokens_per_second"],
    }


def audit(root, inputs):
    require(
        read(root / "scenario-repeat.json") == read(root / "scenario-baseline.json"),
        "repeat scenario",
    )
    results = {}
    for case, (history, rate) in {**CASES, "first": (0, 20)}.items():
        scenario = read(root / f"scenario-{case}.json")
        require(
            (scenario["history_tokens"], scenario["target_tokens_per_second"]) == (history, rate),
            case,
        )
        result = check_case(inputs / case, scenario, case)
        results[case] = result
        if case == "first":
            continue
        report = root / case
        require({p.name for p in report.iterdir()} == FILES, case)
        hashes = {name: digest(report / name) for name in sorted(FILES)}
        receipt = read(root / f"delivery-{case}.json")
        require(
            receipt["status"] == "delivery_data_verified"
            and receipt["counts"]["binding"] == 0
            and receipt["metrics"] == result["metrics"]
            and {name: item["sha256"] for name, item in receipt["files"].items()} == hashes,
            (case, "delivery"),
        )
        for name, source in (
            ("analysis.json", "kimi3_decode.json"),
            ("nodes.csv", "kimi3_decode.nodes.csv"),
        ):
            require(hashes[name] == digest(inputs / case / source), (case, source))
            if case == "baseline":
                require(hashes[name] == digest(inputs / "repeat" / source), source)
        result["sha256"] = hashes
        result["offline_browsers"] = {}
        for browser in ("chromium", "firefox"):
            result["offline_browsers"][browser] = browser_checks(root, case, browser, hashes)
            if case == "baseline":
                ui = read(root / f"interaction-{case}-{browser}.json")
                checks = ui["f04_boundary_checks"]
                attention = P + "layer.000.attention."
                router = P + "layer.001.ffn.router."
                expected = {
                    attention + "output_norm.rsqrt",
                    attention + "output_norm.affine",
                    attention + "output_gated",
                    router + "corrected",
                    router + "topk",
                    router + "gather",
                    router + "runtime_routing",
                    NORM + "square",
                    HEAD,
                    POST,
                    SAMPLE,
                }
                require(
                    len(checks) == len(expected) and {item["id"] for item in checks} == expected,
                    browser,
                )
    require(
        {p.name: digest(p) for p in (root / "repeat").iterdir()} == results["baseline"]["sha256"],
        "repeat",
    )
    return {
        "cases": results,
        "repeat_identical": True,
        "visual_acceptance": "requires_human_review",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    summary = audit(args.directory, args.inputs)
    with (args.directory / "acceptance.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(summary, indent=2, sort_keys=True), file=stream)
