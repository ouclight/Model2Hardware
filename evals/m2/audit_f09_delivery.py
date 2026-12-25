"""Verify v9 product, legacy, export and offline browser receipts together."""

import argparse
import json
from pathlib import Path

from audit_f03_delivery import CASES, FILES, browser_checks, digest, read
from audit_f09_product import require

MODES = ("fused", "materialized")
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def legacy(root):
    old = root / "integration"
    new = root / "v9/compatibility"
    names = ["default", "c5", "v2", "v3", "v4", "v5", "v6", *MODES, "v8_fused", "v8_materialized"]
    for name in names:
        prior = old / "compatibility"
        case = name
        if name.startswith("v8_"):
            prior = old / name[3:]
            case = "baseline"
        for a, b in [
            (f"scenario-{name}.json", f"scenario-{case}.json"),
            (f"{name}/{JSON}", f"{case}/{JSON}"),
            (f"{name}/{CSV}", f"{case}/{CSV}"),
        ]:
            require(digest(new / a) == digest(prior / b), a)
    return names


def details(path):
    ui = read(path)
    n = sum(len(value) for key, value in ui.items() if key.endswith("_boundary_checks"))
    require(n == 88 and ui["visual_acceptance"] == "requires_human_review", "interaction")
    for group, suffix, terms in [
        ("f08", "metadata.addressing", {"active_slot_mapping", "16 count", "F-C-SLOT-1"}),
        ("f08", "layer.003.attention.cache_read", {"paged_kv_read", "24582 count", "F-C-PAGE-1"}),
        ("f06", "layer.092.attention.cache_read", {"incomplete", "represented"}),
    ]:
        found = [
            r
            for r in ui[group + "_boundary_checks"]
            if r["id"] == "kimi3.decode.baseline.decode." + suffix
        ]
        require(
            len(found) == 1
            and found[0]["kind"] == "node"
            and terms <= set(found[0]["checked_text"]),
            suffix,
        )
    return n


def audit(root):
    product = root / "v9"
    bundle = root / "acceptance"
    rows = 0
    reports = {}
    for mode in MODES:
        base = product / mode
        out = bundle / mode
        reports[mode] = {}
        for case in (*CASES, "first", "s5758", "s5759", "s5760", "s5761"):
            record = read(product / "audit" / f"{mode}-{case}.json")
            require(
                record["name"] == case
                and record["mode"] == mode
                and record["nodes"] == 18392
                and record["changed"] == 177
                and record["unsupported"] == 0
                and record["sha256"] == digest(base / case / JSON)
                and record["csv_sha256"] == digest(base / case / CSV),
                (mode, case),
            )
            rows += record["metric_rows"]
            if case not in CASES:
                continue
            receipt = read(out / f"delivery-{case}.json")
            hashes = {name: digest(out / case / name) for name in FILES}
            require(
                receipt["status"] == "delivery_data_verified"
                and receipt["visual_acceptance"] == "requires_human_review"
                and receipt["metrics"] == record["metric_rows"]
                and hashes == {k: v["sha256"] for k, v in receipt["files"].items()}
                and hashes["analysis.json"] == record["sha256"]
                and hashes["nodes.csv"] == record["csv_sha256"]
                and {"canonical_downloads", "all_original_fields", "all_presentation_records"}
                <= set(receipt["checks"]),
                case,
            )
            browsers = {}
            for browser in ("chromium", "firefox"):
                checks = {"version": browser_checks(out / "browser", case, browser, hashes)}
                if case == "baseline":
                    checks["details"] = details(
                        out / "browser" / f"interaction-baseline-{browser}.json"
                    )
                browsers[browser] = checks
            reports[mode][case] = dict(files=hashes, browsers=browsers)
        for name in FILES:
            require(digest(out / "repeat" / name) == reports[mode]["baseline"]["files"][name], name)
        for name in (JSON, CSV):
            require(digest(base / "repeat" / name) == digest(base / "baseline" / name), name)
        require(digest(base / "roundtrip.json") == digest(base / "baseline" / JSON), "roundtrip")
    require(
        rows == 1574704
        and len({v["files"]["report.html"] for m in reports.values() for v in m.values()}) == 6,
        "matrix",
    )
    return dict(
        reports=reports,
        legacy=legacy(root),
        metric_rows=rows,
        visual_acceptance="requires_human_review",
        review_sha256=reports["fused"]["baseline"]["files"]["report.html"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), sort_keys=True, indent=2))
