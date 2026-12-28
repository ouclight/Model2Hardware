"""Validate a fresh D10 run against the reviewed-candidate D09 bytes. No human sign-off."""

import hashlib
import json
import sys
from pathlib import Path

from evals.m3.browser_d10 import ENGINES, MODES, SUITES

PIN = {
    "fused": "d054e1f17e6082a08a663377792e3dbcaa7bce0c9e9ca6b11e2c6d296c44e1d7",
    "materialized": "bfd82895cd20edd08940a33b707076cd8eff75a301774c0a30aec4e6dc409909",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, label):
    if not condition:
        raise ValueError(f"D10 verification failed: {label}")


def check_browser(row, engine, html, suite):
    require(row["html_sha256"] == html and row["browser"] == engine, suite + " identity")
    if suite in ("interaction", "smoke"):
        status = "functional_checks_passed" if suite == "smoke" else "interaction_checks_passed"
        errors = "console_errors" if suite == "smoke" else "errors"
        require(
            row["status"] == status and row[errors] == [] and row["external_requests"] == [], suite
        )
    elif suite in ("learning", "layers"):
        require(row["status"] == "passed", suite)
    else:
        require(row["errors"] == [], suite)
    if suite == "layers":
        require(row["layers"] == 93, suite)
    if suite == "nodes":
        require(row["layers"] == [i for i in range(1, 93) if i % 4], suite)
    if suite == "modules":
        require(len(row["topics"]) == 93 and len(row["visited"]) == 6, suite)
    if suite == "data":
        require(len(set(row["categories"])) == 12, suite)
    if suite == "playback":
        require(len(row["visited"]) == 26, suite)
    if suite == "history":
        require(row["checked"] == 63, suite)


def verify(source, reports, run):
    from audit_f09_delivery import details

    result = {}
    for mode in MODES:
        html = PIN[mode]
        names = ("report.html", "analysis.json", "nodes.csv", "export_manifest.json")
        hashes = {name: digest(reports / mode / name) for name in names}
        require(hashes["report.html"] == html, mode + " candidate")
        rebuilt = run / "rebuild"
        for name in names:
            require(digest(rebuilt / mode / name) == hashes[name], mode + " repeat " + name)
        for name, original in (
            ("analysis.json", "kimi3_decode.json"),
            ("nodes.csv", "kimi3_decode.nodes.csv"),
        ):
            require(
                digest(source / mode / "baseline" / original) == hashes[name], mode + " " + name
            )
        sidecar = f"history-{mode}.json"
        comparison = digest(reports / sidecar)
        require(comparison == digest(rebuilt / sidecar), sidecar)
        delivery = read(rebuilt / f"{mode}-delivery.json")
        require(
            delivery["status"] == "delivery_data_verified"
            and delivery["metrics"] == 98422
            and delivery["html_sha256"] == html
            and delivery["analysis_sha256"] == hashes["analysis.json"],
            mode + " delivery",
        )
        audits = {
            name: read(run / "audits" / f"{name}-{mode}.json")
            for name in ("lessons", "modules", "data", "playback", "history")
        }
        for key, row in audits.items():
            if key != "lessons":
                require(row["html_sha256"] == html, key)
        require(
            audits["lessons"]["chapters"] == 233
            and audits["lessons"]["plan"].endswith(f"fusion_{mode}_v20"),
            "D02",
        )
        require(audits["modules"]["links"] == 3827 and audits["modules"]["steps"] == 1181, "D06")
        require(
            sum(audits["data"]["counts"].values()) == 18954
            and audits["data"]["state_pairs"] == 162,
            "D07",
        )
        require(audits["playback"]["tracks"] == 373 and audits["playback"]["links"] == 4401, "D08")
        require(
            audits["history"]["comparison_sha256"] == comparison
            and audits["history"]["csv_records"] == 63,
            "D09",
        )
        browser = {}
        for engine in ENGINES:
            versions = set()
            receipts = {}
            for suite in SUITES:
                key = f"{suite}-{mode}-{engine}"
                file = (
                    run
                    / "browser"
                    / (key + ".json" if suite in ("interaction", "smoke") else key + "/result.json")
                )
                row = read(file)
                check_browser(row, engine, html, suite)
                if suite == "interaction":
                    require(details(file, "v20") == 301, key)
                if suite == "smoke":
                    require(row["offline"] and row["html_only"], key)
                    for name in names[:3]:
                        require(row["downloads"][name]["sha256"] == hashes[name], key + " " + name)
                if suite == "history":
                    require(row["comparison_sha256"] == comparison, key)
                if "browser_version" in row or "version" in row:
                    versions.add(row.get("browser_version", row.get("version")))
                receipts[suite] = digest(file)
            require(len(versions) == 1, engine + " version")
            browser[engine] = {
                "version": versions.pop(),
                "receipts": receipts,
                "boundary_checks": 301,
            }
        result[mode] = {
            "files": hashes,
            "history": comparison,
            "browser": browser,
            "metrics": delivery["metrics"],
            "audits": audits,
        }
    return {
        "technical": "passed",
        "visual_review": "pending",
        "novice_trial": "pending",
        "m3_closed": False,
        "reports": result,
    }


if __name__ == "__main__":
    print(json.dumps(verify(*map(Path, sys.argv[1:])), ensure_ascii=False, indent=2))
