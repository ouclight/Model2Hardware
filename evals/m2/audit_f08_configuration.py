"""Independently rebuild F08-I01 configuration deltas from trusted v7 exports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

MANIFEST = Path("evals/m2/kimi3_counts_conditions.json")
DIGEST = "e812bc9005739072d4673a85eb890aded2b9608efcbe445b5cfe74a45e6aff81"
SPEC = "docs/M2_F08_INTEGRATION_SPEC.md"
SCOPE = "F08-I01 仅接入算子计数条件，沿用 v7 资源公式。未新增解码或 Top-K 计数。"


def require(condition, label):
    if not condition:
        raise ValueError(f"F08-I01 mismatch: {label}")


def read(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, path)
    return json.loads(raw)


def expected_configuration(previous, mode):
    case = read(MANIFEST, DIGEST)
    profile = case["profiles"][mode]
    old, new = profile["base_profile_sha256"], profile["profile_sha256"]
    base = read(Path(f"evals/m2/kimi3_runtime_activation_{mode}.json"), old)
    require(base["profile_id"] == profile["base_profile_id"], "v7 identity")
    base["profile_id"] = profile["profile_id"]
    base["settings"]["operator_count_case"] = "k3_decode_counts_v1"
    require(
        read(Path(f"evals/m2/kimi3_runtime_counts_{mode}.json"), new) == base, "profile inheritance"
    )
    for name, digest in case["receipts"].items():
        require(read(Path(name), digest)["commit"] == base["runtime_commit"], name)

    def update(obj):
        if "assumptions" in obj and "explanation" in obj:
            obj["assumptions"] = [s.replace(old, new) for s in obj["assumptions"]]
            obj["explanation"] = (
                obj["explanation"]
                .replace(old, new)
                .replace(profile["base_profile_id"], profile["profile_id"])
            )
        return obj

    with (previous / "kimi3_decode.json").open() as stream:
        expected = json.load(stream, object_hook=update)
    scenario = expected["scenario"]
    fields = scenario["formats_and_conditions"]
    require(
        scenario["analysis_plan"] == profile["base_plan"]
        and fields["runtime_profile"]["value"] == profile["base_profile_id"]
        and fields["runtime_profile_sha256"]["value"] == old
        and fields["activation_access_manifest_sha256"]["value"] == case["base_conditions_sha256"]
        and fields["mla_sigmoid_case"]["value"] == mode,
        "v7 case",
    )
    scenario["analysis_plan"] = profile["plan"]
    for key, value in dict(
        runtime_profile=profile["profile_id"],
        runtime_profile_sha256=new,
        operator_count_case=case["operator_count_case"],
        counts_manifest_sha256=DIGEST,
    ).items():
        fields[key] = dict(value=value, reason=None)
    evidence = dict(
        status="conditional",
        reference=SPEC,
        explanation=SCOPE,
        assumptions=[
            f"{MANIFEST} SHA-256={DIGEST}",
            f"{profile['base_profile_id']} SHA-256={old}",
            *(f"{name} SHA-256={digest}" for name, digest in case["receipts"].items()),
            *case["conditions"],
        ],
    )
    root = expected["ir"]["nodes"][0]
    require(root["id"] == scenario["id"], "root")
    for obj in (scenario, root):
        require(
            obj["evidence"][-1]["reference"] == "docs/M2_F07_INTEGRATION_SPEC.md", "v7 evidence"
        )
        obj["evidence"].append(evidence)
    require(
        expected["analysis"]["formula_version"] == "m2-resource-17-activation-attention", "formula"
    )
    return expected


def compare(previous, current, mode):
    expected = expected_configuration(previous, mode)
    scenario = expected["scenario"]
    with (current / "kimi3_decode.json").open() as stream:
        actual = json.load(stream)
    require(expected.keys() == actual.keys(), "artifact keys")
    for key in expected:
        require(expected[key] == actual[key], key)
    require(
        json.loads((current.parent / f"scenario-{current.name}.json").read_bytes()) == scenario,
        "scenario",
    )
    count = 0
    with (
        (previous / "kimi3_decode.nodes.csv").open(newline="") as before,
        (current / "kimi3_decode.nodes.csv").open(newline="") as after,
    ):
        left, right = csv.DictReader(before), csv.DictReader(after)
        require(left.fieldnames == right.fieldnames, "headers")
        for a, b in zip(left, right, strict=True):
            require(
                a["analysis_plan"] == f"kimi3.decode.vllm_0_34_0.latent_mla.activation_{mode}_v7",
                "old plan",
            )
            a["analysis_plan"] = scenario["analysis_plan"]
            if a["node_id"] == scenario["id"]:
                a["node_source"] += ";" + SPEC
            require(a == b, (count, a["node_id"], a["metric"]))
            count += 1
    require(
        count
        == len(actual["analysis"]["metrics"])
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
    parser.add_argument("v7", type=Path)
    parser.add_argument("v8", type=Path)
    parser.add_argument("mode", choices=("fused", "materialized"))
    args = parser.parse_args()
    print(json.dumps(compare(args.v7, args.v8, args.mode), sort_keys=True))
