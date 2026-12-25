"""Reconstruct every v11 field from v10 and the independent F09-D ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_CONTRACTIONS_REVIEW.md"
PROOF = "ea43b1b1ab64eb19d59049d9a9a02297866998ec53d676cb76ed50a3f4f767ad"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "contractions/verified/summary.json"
    require(digest(path) == PROOF, "F09-D ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v10" / mode
    new = root / "v11" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v10 input")
    profile = Path(f"evals/m2/kimi3_runtime_projection_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_merge_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"merge_{mode}_v10", f"projection_{mode}_v11")
    s["formats_and_conditions"]["projection_storage_case"] = {
        "value": "k3_eager_bf16_linear_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    refs = ledger["sources"]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][:2]
        == [f"{old_id} SHA-256={digest(prior)}", f"PyTorch 2.14.0 {refs['torch']}"]
        and set(evidence["assumptions"][2:5])
        == {f"evals/m2/{k}.json SHA-256={v}" for k, v in refs["receipts"].items()}
        and "F.linear" in evidence["assumptions"][5]
        and "FP32" in evidence["assumptions"][6]
        and "独立 BF16" in evidence["explanation"],
        "scenario evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-23-moe-projection-storage"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("projections.csv")
    require(
        digest(records) == "ceb23d2bc98455fe31274948e86fb7f27e4e452385de34444c830831a3d9dff6",
        "projection ledger",
    )
    with records.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    targets = {row["node"] + ".out" for row in rows}
    require(len(targets) == len(rows) == 184, "coverage")
    actual_tensors = {t["id"]: t for t in actual["ir"]["tensors"]}
    contracts = [
        actual_tensors[m["node_id"] + ".out"]
        for m in actual["analysis"]["metrics"]
        if m["name"] == "macs" and (m["metric"]["formula_ref"] or "").endswith("/F-C-CONTRACT-1")
    ]
    unknown = [
        sum(t[k]["value"] is None for t in contracts)
        for k in ("storage_dtype", "compute_dtype", "accumulation_dtype")
    ]
    require(len(contracts) == 1738 and unknown == [1185, 1324, 1462], "precision totals")
    for row in rows:
        tid = row["node"] + ".out"
        t = tensors[tid]
        note = actual_tensors[tid]["evidence"]
        require(
            len(note) == 1
            and note[0]["reference"] == SPEC
            and note[0]["status"] == "conditional"
            and "有效载荷" in note[0]["explanation"]
            and "FP32" in str(note[0]["assumptions"])
            and "内部归约精度未知" in str(note[0]["assumptions"])
            and t["storage_id"] == row["storage"]
            and t["consumers"] == [row["consumer"]]
            and t["storage_dtype"]["value"] is None
            and t["stored_shape"]["value"] is None
            and stores[row["storage"]]["capacity"]["status"] == "unknown",
            tid,
        )
        t.update(
            storage_dtype=dict(value=row["conditional_storage_dtype"], reason=None),
            stored_shape=dict(value=json.loads(row["conditional_stored_shape"]), reason=None),
            evidence=note,
        )
        stores[row["storage"]]["capacity"] = dict(
            status="known",
            value=int(row["conditional_payload_B"]),
            unit="B",
            formula_ref="F-C-MOE-PROJ-1",
            reason=None,
            known_subtotal=None,
            evidence=note[0],
        )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_MERGE_REVIEW.md,"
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
        unknown=unknown,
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
