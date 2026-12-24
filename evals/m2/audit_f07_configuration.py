"""Independent v6 vs F07-I01 comparison for trusted local exports, no product imports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

SPEC = "docs/M2_F07_INTEGRATION_SPEC.md"
MANIFEST = Path("evals/m2/kimi3_activation_access_conditions.json")
DIGEST = "024564c7701c3fa293504a583dbc0f5400993a0d8eea14f55d1933e42777708a"
BASE = "kimi3.decode.unsharded.kda_conv_mla_semantics_weights_hybrid.v6"
PLAN = "kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_semantics_weights_hybrid_v6"
SCOPE = "F07-I01 仅选择激活访问条件，沿用 v6 公式，尚未增加激活读写。"


def require(condition, label):
    if not condition:
        raise ValueError(f"F07-I01 mismatch: {label}")


def expected_configuration(previous, mode, *, scope=SCOPE, normalize=None):
    raw = MANIFEST.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DIGEST, "manifest")
    case = json.loads(raw)
    profile = case["profiles"][mode]
    old, new = case["base_profile_sha256"], profile["profile_sha256"]
    raw_profile = Path(f"evals/m2/kimi3_runtime_activation_{mode}.json").read_bytes()
    require(hashlib.sha256(raw_profile).hexdigest() == new, "profile")
    expected_profile = json.loads(Path("evals/m2/kimi3_runtime_hybrid.json").read_bytes())
    expected_profile["profile_id"] = profile["profile_id"]
    expected_profile["settings"].update(
        activation_access_case=case["activation_access_case"], mla_sigmoid_case=mode
    )
    require(json.loads(raw_profile) == expected_profile, "v6 inheritance")

    def update_evidence(obj):
        if "assumptions" in obj and "explanation" in obj:
            obj["assumptions"] = [line.replace(old, new) for line in obj["assumptions"]]
            obj["explanation"] = (
                obj["explanation"].replace(old, new).replace(BASE, profile["profile_id"])
            )
        return normalize(obj) if normalize else obj

    with (previous / "kimi3_decode.json").open(encoding="utf-8") as stream:
        expected = json.load(stream, object_hook=update_evidence)
    scenario = expected["scenario"]
    fields = scenario["formats_and_conditions"]
    require(
        scenario["analysis_plan"] == PLAN
        and fields["runtime_profile"]["value"] == BASE
        and fields["runtime_profile_sha256"]["value"] == old
        and fields["hybrid_manifest_sha256"]["value"] == case["base_conditions_sha256"],
        "base",
    )
    scenario["analysis_plan"] = profile["plan"]
    for key, value in {
        "runtime_profile": profile["profile_id"],
        "runtime_profile_sha256": new,
        "activation_access_manifest_sha256": DIGEST,
        "activation_access_case": case["activation_access_case"],
        "mla_sigmoid_case": mode,
    }.items():
        fields[key] = {"value": value, "reason": None}
    evidence = dict(
        status="conditional",
        reference=SPEC,
        explanation=scope,
        assumptions=[
            f"MLA sigmoid = {mode}",
            f"{MANIFEST} SHA-256={DIGEST}",
            *(f"{path} SHA-256={sha}" for path, sha in case["receipts"].items()),
            *case["conditions"],
        ],
    )
    root = expected["ir"]["nodes"][0]
    for record in (scenario, root):
        require(
            record["evidence"][-1]["reference"] == "docs/M2_F06_INTEGRATION_SPEC.md", "v6 evidence"
        )
        record["evidence"].append(evidence)
    require(root["id"] == scenario["id"], "root")
    require(
        expected["analysis"]["formula_version"] == "m2-resource-14-addressing-consumer", "formula"
    )
    return expected


def compare(previous, current, mode):
    expected = expected_configuration(previous, mode)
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
            require(row["analysis_plan"] == PLAN, "CSV base")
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
        mode=mode,
        history=scenario["history_tokens"],
        rate=scenario["target_tokens_per_second"],
        metrics=count,
        csv_rows=count,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v6", type=Path)
    parser.add_argument("v7", type=Path)
    parser.add_argument("mode", choices=("fused", "materialized"))
    args = parser.parse_args()
    print(json.dumps(compare(args.v6, args.v7, args.mode), sort_keys=True))
