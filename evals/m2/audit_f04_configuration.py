"""Compare trusted, same-scenario F03-C3 and F04-I01 exports without product imports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

SPEC = "docs/M2_F04_INTEGRATION_SPEC.md"
PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla"
BASE = "kimi3.decode.unsharded.kda_conv_mla"
MANIFEST = Path("evals/m2/kimi3_semantics_conditions.json")
DIGEST = "8988c930c7957ef9edf7a8235777af8768563ff6977718a9fcf170c48799c08a"


def require(ok, context):
    if not ok:
        raise ValueError(f"F04-I01 mismatch: {context}")


def compare(previous, current):
    raw = MANIFEST.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "conditions")
    case = json.loads(raw)
    old_hash = case["base_profile_sha256"]
    new_hash = case["profile_sha256"]

    def update_provenance(obj):
        # Only evidence text may reference the new profile in inherited data.
        if "assumptions" in obj and "explanation" in obj:
            obj["assumptions"] = [line.replace(old_hash, new_hash) for line in obj["assumptions"]]
            obj["explanation"] = (
                obj["explanation"]
                .replace(old_hash, new_hash)
                .replace(BASE + ".v3", case["profile_id"])
            )
        return obj

    with (previous / "kimi3_decode.json").open(encoding="utf-8") as stream:
        expected = json.load(stream, object_hook=update_provenance)
    with (current / "kimi3_decode.json").open(encoding="utf-8") as stream:
        actual = json.load(stream)
    scenario = expected["scenario"]
    require(scenario["analysis_plan"] == PLAN + "_v3", "expected v3 input")
    scenario["analysis_plan"] = PLAN + "_semantics_v4"
    formats = scenario["formats_and_conditions"]
    require(formats["runtime_profile_sha256"]["value"] == old_hash, "base profile")
    require(formats["runtime_profile"]["value"] == BASE + ".v3", "base identity")
    for key, value in {
        "runtime_profile": case["profile_id"],
        "runtime_profile_sha256": new_hash,
        "semantics_manifest_sha256": DIGEST,
        "gated_norm_case": case["gated_norm_case"],
        "routing_case": case["routing_case"],
        "output_case": case["output_case"],
    }.items():
        formats[key] = {"value": value, "reason": None}
    evidence = actual["scenario"]["evidence"][-1]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and "F04-I01" in evidence["explanation"]
        and evidence["assumptions"]
        == [
            f"{MANIFEST} SHA-256={DIGEST}",
            f"Triton reference commit={case['triton_reference_commit']}",
            *case["conditions"],
        ],
        "v4 evidence",
    )
    scenario["evidence"].append(evidence)
    root = expected["ir"]["nodes"][0]
    require(
        root["id"] == scenario["id"]
        and root["evidence"][-1]["reference"] == "docs/M2_F03C_INTEGRATION_SPEC.md",
        "inherited MLA evidence",
    )
    root["evidence"].append(evidence)
    require(expected["analysis"]["formula_version"] == "m2-resource-5-mla-projection", "formula")
    require(expected == actual, "artifact outside permitted profile and evidence changes")
    count = 0
    with (
        (previous / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as a,
        (current / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as b,
    ):
        left, right = csv.DictReader(a), csv.DictReader(b)
        require(left.fieldnames == right.fieldnames, "CSV headers")
        for row, new in zip(left, right, strict=True):
            require(row["analysis_plan"] == PLAN + "_v3", "CSV base plan")
            row["analysis_plan"] = scenario["analysis_plan"]
            if row["node_id"] == root["id"]:
                row["node_source"] += ";" + SPEC
            require(row == new, (row["node_id"], row["metric"]))
            count += 1
    # S=0 has a one-element softmax in 24 MLA layers, hence no max comparisons.
    expected_rows = 98539 if scenario["history_tokens"] == 0 else 98563
    metrics = expected["analysis"]["metrics"]
    require(count == len(metrics) == expected_rows, "metric count")
    require(len(expected["ir"]["nodes"]) == 18392, "node count")
    maxima = [
        m
        for m in metrics
        if m["node_id"].endswith(".attention.softmax.max") and m["name"] == "special_operations"
    ]
    require(
        len(maxima) == (0 if scenario["history_tokens"] == 0 else 24), "MLA max comparison rows"
    )
    return {
        "history": scenario["history_tokens"],
        "rate": scenario["target_tokens_per_second"],
        "nodes": len(expected["ir"]["nodes"]),
        "metrics": count,
        "csv_rows": count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v3", type=Path)
    parser.add_argument("v4", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.v3, args.v4), sort_keys=True))
