"""Cross-check trusted local F03-C04 exports and offline browser receipts."""

import argparse
import hashlib
import json
from pathlib import Path

from audit_f03_cache import check, require

CASES = {"baseline": (4096, 20), "rate": (4096, 40), "history": (8192, 20)}
FILES = {"analysis.json", "nodes.csv", "report.html", "export_manifest.json"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def browser_checks(root, case, browser, files):
    smoke = read(root / f"smoke-{case}-{browser}.json")
    html = files["report.html"]
    require(
        smoke["browser"] == browser
        and smoke["html_sha256"] == html
        and smoke["status"] == "functional_checks_passed"
        and smoke["offline"]
        and smoke["html_only"]
        and smoke["external_requests"] == smoke["console_errors"] == []
        and smoke["negative_checks"]
        == {"missing_native_api": "explicit_failure", "corrupted_index": "explicit_failure"},
        (case, browser, "smoke"),
    )
    for name in FILES - {"export_manifest.json"}:
        require(smoke["downloads"][name]["sha256"] == files[name], (case, browser, name))
    if case == "baseline":
        ui = read(root / f"interaction-{case}-{browser}.json")
        require(
            ui["browser"] == browser
            and ui["mode"] == "file"
            and ui["browser_version"] == smoke["browser_version"]
            and ui["html_sha256"] == html
            and ui["status"] == "interaction_checks_passed"
            and ui["errors"] == ui["external_requests"] == []
            and ui["mla_arrows"]["internal"] > 0
            and len(ui["functional_checks"]) >= 16
            and len(ui["kda_boundary_checks"]) == 18
            and len(ui["mla_boundary_checks"]) == 11,
            (case, browser, "interaction"),
        )
    return smoke["browser_version"]


def audit(root, inputs):
    results = {}
    for case, (history, rate) in CASES.items():
        report = root / case
        scenario = read(root / f"scenario-{case}.json")
        require(
            (scenario["history_tokens"], scenario["target_tokens_per_second"]) == (history, rate),
            case,
        )
        result = check(inputs / case, expected_scenario=scenario)
        require(result["leaves"] == 456, (case, "C03 coverage"))
        require({p.name for p in report.iterdir()} == FILES, (case, "file set"))
        hashes = {name: digest(report / name) for name in sorted(FILES)}
        receipt = read(root / f"delivery-{case}.json")
        require(
            receipt["status"] == "delivery_data_verified"
            and receipt["counts"]["binding"] == 0
            and receipt["metrics"] == 98563
            and {name: item["sha256"] for name, item in receipt["files"].items()} == hashes,
            (case, "delivery receipt"),
        )
        for name, source in (
            ("analysis.json", "kimi3_decode.json"),
            ("nodes.csv", "kimi3_decode.nodes.csv"),
        ):
            require(hashes[name] == digest(inputs / case / source), (case, name))
            if case == "baseline":
                require(hashes[name] == digest(inputs / "repeat" / source), ("rebuild", name))
        result["sha256"] = hashes
        result["offline_browsers"] = {
            browser: browser_checks(root, case, browser, hashes)
            for browser in ("chromium", "firefox")
        }
        results[case] = result
    repeat = {p.name: digest(p) for p in (root / "repeat").iterdir()}
    require(repeat == results["baseline"]["sha256"], "repeat export")
    return {
        "cases": results,
        "repeat_identical": True,
        "visual_acceptance": "requires_human_review",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--inputs", type=Path, required=True, help="C03 artifacts, including repeat"
    )
    args = parser.parse_args()
    summary = audit(args.directory, args.inputs)
    with (args.directory / "acceptance.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(summary, indent=2, sort_keys=True), file=stream)
