"""Reconstruct every v14 field from v13 and the independent F09-G ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_EXPERT_WORKSPACE_REVIEW.md"
PROOF = "6129b2210575920973f5f922921b2b0e08c7601b38e83bc74b56ed90788d7ddc"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "expert-workspace/verified/summary.json"
    require(digest(path) == PROOF, "F09-G ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v13" / mode
    new = root / "v14" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v13 input")
    profile = Path(f"evals/m2/kimi3_runtime_expert_workspace_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_kda_projection_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"kda_projection_{mode}_v13", f"expert_workspace_{mode}_v14")
    s["formats_and_conditions"]["expert_workspace_case"] = {
        "value": "k3_marlin_bf16_strided_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][0] == f"{old_id} SHA-256={digest(prior)}"
        and "直接归约" in evidence["assumptions"][1]
        and "按行交错" in evidence["explanation"],
        "expert evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-26-expert-workspace"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("projections.csv")
    require(
        digest(records) == "d7c84aee6b8b7e4e5f8f682145ff5f7fd3a60a1c7a1fffcd1f15a92ed2a90f6d",
        "expert ledger",
    )
    with records.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["role"] in ("gate", "up")]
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
    require(len(contracts) == 1738 and unknown == [446, 1324, 1462], "precision totals")
    spans = path.with_name("slices.csv")
    require(
        digest(spans) == "60bea56a47fc510411bf0066e7bab3e72ce1b5ba336d8890dd9c0c4c00a46219", "spans"
    )
    with spans.open(newline="") as stream:
        slices = list(csv.DictReader(stream))
    require(
        digest(path.with_name("windows.csv"))
        == "c3ed5296e47d2e3c1f24a16b6541730533868afb9d9a4009d19aca037b61d9ba",
        "windows",
    )
    result = {s["id"]: s for s in actual["ir"]["storages"]}
    removed = set()
    orphans = set(stores) - {t["storage_id"] for t in tensors.values()}
    require(len(orphans) == 327, "original orphans")
    for row in rows:
        tid = row["node"] + ".out"
        t = tensors[tid]
        old_sid = row["storage"]
        sid = row["candidate_storage"]
        require(t["storage_id"] == old_sid and t["storage_dtype"]["value"] is None, tid)
        parts = [r for r in slices if r["role"] == row["role"]]
        note = actual_tensors[tid]["evidence"][0]
        text = note["explanation"]
        require(
            note["status"] == "conditional"
            and note["reference"] == SPEC
            and f"偏移 {row['offset_B']} B" in text
            and f"行跨度 {row['stride_B']} B" in text
            and f"有效 {row['view_B']} B" in text
            and "非连续" in text
            and len(parts) == 16
            and all(
                f"[{r['local_start_B']}, {r['local_end_B']}) B" in text
                for r in (parts[0], parts[-1])
            ),
            tid,
        )
        t.update(
            storage_id=sid,
            storage_dtype=dict(value=row["conditional_dtype"], reason=None),
            stored_shape=dict(value=[int(row["rows"]), int(row["columns"])], reason=None),
            evidence=[note, *t["evidence"][1:]],
        )
        if row["role"] == "up":
            removed.add(old_sid)
            continue
        cap = result[sid]["capacity"]["evidence"]
        require(
            cap["reference"] == SPEC
            and cap["status"] == "conditional"
            and "196608 B" in cap["explanation"]
            and "复用前 114688 B" in cap["assumptions"][0]
            and "总峰值未知" in cap["assumptions"][1],
            sid,
        )
        stores[old_sid].update(
            id=sid,
            capacity=dict(
                status="known",
                value=196608,
                unit="B",
                formula_ref="F-C-EXPERT-PROJ-1",
                reason=None,
                known_subtotal=None,
                evidence=cap,
            ),
        )
    ir["storages"] = [v for v in ir["storages"] if v["id"] not in removed]
    refs = {t["storage_id"] for t in actual_tensors.values()}
    require(
        len(result) == 17153 and refs <= result.keys() and result.keys() - refs == orphans,
        "storage references",
    )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_REMAINING_REVIEW.md,"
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
