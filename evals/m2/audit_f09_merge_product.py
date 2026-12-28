"""Reconstruct every v10 field from v9 and the independent F09-C ledger."""

import argparse
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_MERGE_REVIEW.md"
PROOF = "7de42cf05df5f8214f1c4183f18490d82314ee554d5e0c5fe8c4e51fa8067203"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "merge/verified/merge.json"
    require(digest(path) == PROOF, "F09-C ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v9" / mode
    new = root / "v10" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v9 input")
    profile = Path(f"evals/m2/kimi3_runtime_merge_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_address_{mode}.json")
    old_id = json.loads(prior.read_bytes())["profile_id"]
    new_id = json.loads(profile.read_bytes())["profile_id"]
    raw = (
        src.read_bytes()
        .replace(old_id.encode(), new_id.encode())
        .replace(digest(prior).encode(), digest(profile).encode())
    )
    expected = json.loads(raw)
    del raw
    actual = json.loads((new / name / JSON).read_bytes())
    s = expected["scenario"]
    plan = s["analysis_plan"]
    s["analysis_plan"] = plan.replace(f"address_{mode}_v9", f"merge_{mode}_v10")
    s["formats_and_conditions"]["merge_storage_case"] = {
        "value": "k3_eager_bf16_merge_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    refs = ledger["sources"]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][:3]
        == [
            f"{old_id} SHA-256={digest(prior)}",
            f"PyTorch 2.14.0 {refs['torch']}，"
            f"evals/m2/torch_merge_sources.json SHA-256={refs['torch_manifest']}",
            f"vllm/models/kimi_k3/nvidia/latent_moe_runner.py SHA-256={refs['latent_runner']}",
        ]
        and "独立 BF16" in evidence["explanation"],
        "scenario evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-22-merge-storage"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    targets = {t["id"]: t for t in actual["ir"]["tensors"] if t["id"].endswith(".ffn.merge.out")}
    require(len(targets) == 92, "coverage")
    for row in ledger["layers"]:
        tid = row["tensor"]
        t = tensors[tid]
        note = targets[tid]["evidence"]
        require(
            len(note) == 1
            and note[0]["reference"] == SPEC
            and note[0]["status"] == "conditional"
            and "有效载荷" in note[0]["explanation"]
            and "AttnRes" in str(note[0]["assumptions"]),
            tid,
        )
        t.update(
            storage_dtype=dict(value=row["conditional_storage_dtype"], reason=None),
            stored_shape=dict(value=row["conditional_stored_shape"], reason=None),
            evidence=note,
        )
        stores[row["storage"]]["capacity"] = dict(
            status="known",
            value=row["conditional_payload_B"],
            unit="B",
            formula_ref="F-C-MERGE-1",
            reason=None,
            known_subtotal=None,
            evidence=note[0],
        )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_ADDRESSING_REVIEW.md,"
    lines = raw.splitlines(keepends=True)
    root_id = ir["nodes"][0]["id"].encode()
    for i, line in enumerate(lines):
        if b"," + root_id + b",,scenario," in line:
            lines[i] = line.replace(marker, marker[:-1] + b";" + SPEC.encode() + b",")
    require(b"".join(lines) == (new / name / CSV).read_bytes(), "CSV")
    return dict(
        mode=mode,
        name=name,
        changed=len(targets),
        nodes=len(ir["nodes"]),
        unsupported=sum(n["support"] == "unsupported" for n in ir["nodes"]),
        metric_rows=len(expected["analysis"]["metrics"]),
        sha256=digest(new / name / JSON),
        csv_sha256=digest(new / name / CSV),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("fused", "materialized"))
    parser.add_argument("name")
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.mode, args.name)))
