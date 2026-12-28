"""F09-Q: bind the v20 rebuild, offline checks and independent audits to one review."""

import argparse
import hashlib
import json
from pathlib import Path

MODES = ("fused", "materialized")
REVIEW = "b07b61ea0eee4514e303df745fd3b4ecdfb24cf080105525ba7e32e955f04103"
PRODUCTS = (
    "",
    "merge",
    "contractions",
    "ffn",
    "remaining",
    "expert-workspace",
    "mla-linear",
    "mla-bmm",
    "mla-attention",
    "kda-recurrence",
    "expert-down",
    "fusion",
)
STUDIES = {
    "lifetime": ("LIFETIME", "35460679f92b9e452183c98938b71e09ecc9ce8c14e3add8c75e4016e168953c"),
    "precision": ("PRECISION", "9eeb93701a8288d51f0acf026d7ce7b09d6b00ab0af15468ec3ea1215e76ee43"),
    "resources": ("RESOURCE", "1e73464571528930f3781e19bceebd69c3ad73d3bb73b8a5627a1468d1f791af"),
}
OPEN = (
    "complete_logical_read",
    "complete_logical_write",
    "complete_resident_bytes",
    "physical_traffic_bytes",
    "temporary_peak_bytes",
)


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-Q mismatch: {label}")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def compare_study(fresh, prior, doc):
    require(
        {p.name for p in fresh.iterdir()} == {p.name for p in prior.iterdir()}
        and (fresh / "summary.json").is_file(),
        fresh,
    )
    hashes = {}
    for path in sorted(fresh.iterdir()):
        h = digest(path)
        require(h == digest(prior / path.name) and h in doc, path.name)
        hashes[path.name] = h
    return hashes


def check_matrix(resources, pins, records):
    require(
        resources["completeness"] == "partial"
        and resources["semantic_coverage"] == "not_verified"
        and all(resources[k] is None for k in OPEN),
        "scope",
    )
    scenes = resources["scenarios"]
    require(
        len(scenes) == len(pins) == 16
        and {r["mode"] + "-" + r["scene"] for r in scenes} == pins.keys(),
        "scenarios",
    )
    for row in scenes:
        key = row["mode"] + "-" + row["scene"]
        proof = records[key]
        require(
            row["sha256"] == proof["sha256"] == pins[key]
            and proof["mode"] == row["mode"]
            and proof["name"] == row["scene"]
            and proof["unsupported"] == 0
            and proof["unknown"] == [254, 1324, 1462]
            and proof["nodes"] == 18392
            and proof["metric_rows"] == row["metric_rows"],
            key,
        )
    require(sum(r["metric_rows"] for r in scenes) == 1574704, "metric rows")


def report_history(root):
    results = {}
    for version, folder in enumerate(PRODUCTS, 9):
        path = root / folder / "acceptance"
        sha = read(path / "acceptance.json")["review_sha256"]
        spec = (folder or "addressing").upper().replace("-", "_")
        doc = Path(f"docs/M2_F09_{spec}_REVIEW.md")
        require(
            digest(path / "fused/baseline/report.html") == sha and sha in doc.read_text(), folder
        )
        results[f"v{version}"] = sha
    require(results["v20"] == REVIEW and len(set(results.values())) == 12, "review identity")
    return results


def audit(root, run):
    # These stand-alone audit scripts import their siblings from evals/m2.
    from audit_f03_delivery import FILES, browser_checks
    from audit_f09_delivery import details
    from audit_f09_evidence import history

    previous = root / "integration/evidence-final.json"
    require(
        digest(previous) == "ed3cb3074924334b1560c2efbdc1abda0210a12ba3f3d47ac17ea1b6b0550466",
        "F09-A",
    )
    proofs = history(root.parent)
    for stage, old in read(previous)["evidence"].items():
        require(proofs[stage]["sha256"] == old["sha256"], stage)
    delivery = read(run / "delivery.json")
    require(
        delivery == read(root / "fusion/acceptance/acceptance.json")
        and delivery["review_sha256"] == REVIEW
        and delivery["metric_rows"] == 1574704
        and delivery["visual_acceptance"] == "requires_human_review"
        and len(set(delivery["legacy"])) == 33,
        "delivery",
    )
    studies = {}
    for name, (slug, expected) in STUDIES.items():
        spec = Path(f"docs/M2_F09_{slug}_REVIEW.md")
        require(digest(spec) == expected, name)
        hashes = compare_study(run / name, root / name / "verified", spec.read_text())
        studies[name] = dict(document=expected, artifacts=hashes)
    pins = read(Path(__file__).with_name("f09n_v20_inputs.json"))
    records = {k: read(root / f"v20/audit/{k}.json") for k in pins}
    resources = read(run / "resources/summary.json")
    check_matrix(resources, pins, records)
    for name in ("lifetime", "precision"):
        require(resources["inputs"][name] == studies[name]["artifacts"]["summary.json"], name)
    rebuilt = {}
    for mode in MODES:
        directory = run / mode
        ref = root / "v20" / mode
        files = {k: digest(directory / "report" / k) for k in sorted(FILES)}
        receipt = read(directory / "delivery.json")
        require(
            receipt == read(root / "fusion/acceptance" / mode / "delivery-baseline.json")
            and receipt["status"] == "delivery_data_verified"
            and receipt["visual_acceptance"] == "requires_human_review"
            and files == {k: v["sha256"] for k, v in receipt["files"].items()}
            and files == delivery["reports"][mode]["baseline"]["files"]
            and files["analysis.json"]
            == pins[mode + "-baseline"]
            == digest(directory / "roundtrip.json")
            == digest(directory / "kimi3_decode.json")
            and files["nodes.csv"] == digest(directory / "kimi3_decode.nodes.csv")
            and digest(directory / "scenario.json") == digest(ref / "scenario-baseline.json"),
            mode,
        )
        browsers = {}
        for browser in ("chromium", "firefox"):
            folder = directory / "browser"
            version = browser_checks(folder, "baseline", browser, files)
            count = details(folder / f"interaction-baseline-{browser}.json", "v20")
            require(count == 301, (mode, browser))
            browsers[browser] = dict(version=version, details=count)
        rebuilt[mode] = dict(files=files, browsers=browsers)
    return dict(
        scope="F09-Q",
        technical_checks="passed",
        human_review="pending",
        m2_closed=False,
        completeness="partial",
        semantic_coverage="not_verified",
        historical_evidence=proofs,
        report_hashes=report_history(root),
        legacy=delivery["legacy"],
        rebuild=rebuilt,
        studies=studies,
        metric_rows=delivery["metric_rows"],
        open_fields=list(OPEN),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.run), indent=2, sort_keys=True))
