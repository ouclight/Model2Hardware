"""Independent v4 vs F05-I01 comparison for trusted local exports, no product imports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

SPEC = "docs/M2_F05_INTEGRATION_SPEC.md"
MANIFEST = Path("evals/m2/kimi3_weight_conditions.json")
DIGEST = "8ac9e3e17fbe91e06c7655278a8bf151ed17ac0f5e4dbbfad26403afcac30c9f"
BASE = "kimi3.decode.unsharded.kda_conv_mla_semantics.v4"
PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_semantics"
SCOPE = "F05-I01 仅选择权重布局与必要读取条件，沿用 v4 公式，尚未新增权重容量或读取计费。"


def require(condition, label):
    if not condition:
        raise ValueError(f"F05-I01 mismatch: {label}")


def compare(previous, current):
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
        return obj

    with (previous / "kimi3_decode.json").open(encoding="utf-8") as stream:
        expected = json.load(stream, object_hook=update_evidence)
    scenario = expected["scenario"]
    fields = scenario["formats_and_conditions"]
    require(
        scenario["analysis_plan"] == PLAN + "_v4"
        and fields["runtime_profile"]["value"] == BASE
        and fields["runtime_profile_sha256"]["value"] == old
        and fields["semantics_manifest_sha256"]["value"] == case["base_conditions_sha256"],
        "base",
    )
    scenario["analysis_plan"] = PLAN + "_weights_v5"
    for key, value in {
        "runtime_profile": case["profile_id"],
        "runtime_profile_sha256": new,
        "weight_manifest_sha256": DIGEST,
        "weight_layout_case": case["weight_layout_case"],
        "weight_read_case": case["weight_read_case"],
    }.items():
        fields[key] = {"value": value, "reason": None}
    evidence = dict(
        status="conditional",
        reference=SPEC,
        explanation=SCOPE,
        assumptions=[f"{MANIFEST} SHA-256={DIGEST}", *case["conditions"]],
    )
    root = expected["ir"]["nodes"][0]
    for record in (scenario, root):
        require(
            record["evidence"][-1]["reference"] == "docs/M2_F04_INTEGRATION_SPEC.md", "v4 evidence"
        )
        record["evidence"].append(evidence)
    require(root["id"] == scenario["id"], "root")
    require(expected["analysis"]["formula_version"] == "m2-resource-8-decode-output", "formula")
    with (current / "kimi3_decode.json").open(encoding="utf-8") as stream:
        actual = json.load(stream)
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
            require(row["analysis_plan"] == PLAN + "_v4", "CSV base")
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
    parser.add_argument("v4", type=Path)
    parser.add_argument("v5", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.v4, args.v5), sort_keys=True))
