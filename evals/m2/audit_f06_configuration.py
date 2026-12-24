"""Independent v5 vs F06-I01 comparison for trusted local exports, no product imports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

SPEC = "docs/M2_F06_INTEGRATION_SPEC.md"
MANIFEST = Path("evals/m2/kimi3_hybrid_conditions.json")
DIGEST = "b4b433369016c0d2d50d90ab11d95a567a3620f9942e80223664059c30b7e451"
BASE = "kimi3.decode.unsharded.kda_conv_mla_semantics_weights.v5"
PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_semantics_weights"
SCOPE = "F06-I01 仅选择混合缓存和寻址条件，沿用 v5 公式，尚未计入请求块余量和新增寻址读写。"


def require(condition, label):
    if not condition:
        raise ValueError(f"F06-I01 mismatch: {label}")


def expected_configuration(previous, *, scope=SCOPE, normalize=None):
    raw = MANIFEST.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "manifest")
    case = json.loads(raw)
    old, new = case["base_profile_sha256"], case["profile_sha256"]

    def update_evidence(obj):
        if "assumptions" in obj and "explanation" in obj:
            obj["assumptions"] = [line.replace(old, new) for line in obj["assumptions"]]
            obj["explanation"] = (
                obj["explanation"].replace(old, new).replace(BASE, case["profile_id"])
            )
        return normalize(obj) if normalize else obj

    with (previous / "kimi3_decode.json").open(encoding="utf-8") as stream:
        expected = json.load(stream, object_hook=update_evidence)
    scenario = expected["scenario"]
    fields = scenario["formats_and_conditions"]
    require(
        scenario["analysis_plan"] == PLAN + "_v5"
        and fields["runtime_profile"]["value"] == BASE
        and fields["runtime_profile_sha256"]["value"] == old
        and fields["weight_manifest_sha256"]["value"] == case["base_conditions_sha256"],
        "base",
    )
    scenario["analysis_plan"] = PLAN + "_hybrid_v6"
    for key, value in {
        "runtime_profile": case["profile_id"],
        "runtime_profile_sha256": new,
        "hybrid_manifest_sha256": DIGEST,
        "hybrid_pool_case": case["hybrid_pool_case"],
        "request_block_overhead": case["request_block_overhead"],
        "addressing_case": case["addressing_case"],
    }.items():
        fields[key] = {"value": value, "reason": None}
    evidence = dict(
        status="conditional",
        reference=SPEC,
        explanation=scope,
        assumptions=[
            f"{MANIFEST} SHA-256={DIGEST}",
            *(f"{path} SHA-256={sha}" for path, sha in case["receipts"].items()),
            *case["conditions"],
        ],
    )
    root = expected["ir"]["nodes"][0]
    for record in (scenario, root):
        require(
            record["evidence"][-1]["reference"] == "docs/M2_F05_INTEGRATION_SPEC.md", "v5 evidence"
        )
        record["evidence"].append(evidence)
    require(root["id"] == scenario["id"], "root")
    require(expected["analysis"]["formula_version"] == "m2-resource-11-weight-reads", "formula")
    return expected


def compare(previous, current):
    expected = expected_configuration(previous)
    scenario = expected["scenario"]
    root = expected["ir"]["nodes"][0]
    with (current / "kimi3_decode.json").open(encoding="utf-8") as stream:
        actual = json.load(stream)
    standalone = current.parent / f"scenario-{current.name}.json"
    require(json.loads(standalone.read_bytes()) == scenario, "standalone scenario")
    for key in expected:
        require(expected[key] == actual[key], key)
    require(expected.keys() == actual.keys(), "fields")
    count = 0
    with (
        (previous / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as before,
        (current / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as after,
    ):
        left, right = csv.DictReader(before), csv.DictReader(after)
        require(left.fieldnames == right.fieldnames, "CSV headers")
        for row, target in zip(left, right, strict=True):
            require(row["analysis_plan"] == PLAN + "_v5", "CSV base")
            row["analysis_plan"] = scenario["analysis_plan"]
            if row["node_id"] == root["id"]:
                row["node_source"] += ";" + SPEC
            require(row == target, (row["node_id"], row["metric"]))
            count += 1
    require(
        count
        == len(expected["analysis"]["metrics"])
        == (98446 if scenario["history_tokens"] == 0 else 98470),
        "row count",
    )
    return dict(
        history=scenario["history_tokens"],
        rate=scenario["target_tokens_per_second"],
        metrics=count,
        csv_rows=count,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v5", type=Path)
    parser.add_argument("v6", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.v5, args.v6), sort_keys=True))
