"""Reconstruct every v18 field from v17 and the independent F09-K ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_KDA_RECURRENCE_REVIEW.md"
PROOF = "34fa28f8a79cbcb3e04d530f713a515baddd08a7524142a528e6087c2f76f04b"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "kda-recurrence/verified/summary.json"
    require(digest(path) == PROOF, "F09-K ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v17" / mode
    new = root / "v18" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v17 input")
    profile = Path(f"evals/m2/kimi3_runtime_kda_recurrence_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_mla_attention_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"mla_attention_{mode}_v17", f"kda_recurrence_{mode}_v18")
    s["formats_and_conditions"]["kda_recurrence_case"] = {
        "value": "k3_packed_kda_internal_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][0] == f"{old_id} SHA-256={digest(prior)}"
        and "有效正 slot" in evidence["assumptions"][1]
        and "KDA 内部归约" in evidence["explanation"],
        "KDA evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-30-kda-recurrence"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("reductions.csv")
    require(
        digest(records) == "aa7cef95d6c7af3f863aba76e9a9eb4512cd9140b9f466e157abd8da6179a3ac",
        "KDA ledger",
    )
    with records.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    targets = {row["node"] + ".out" for row in rows}
    require(len(targets) == len(rows) == 138, "coverage")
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
    require(len(contracts) == 1738 and unknown == [254, 1324, 1462], "precision totals")
    result = {v["id"]: v for v in actual["ir"]["storages"]}
    orphans = set(stores) - {t["storage_id"] for t in tensors.values()}
    require(len(orphans) == 327, "original orphans")
    labels = {"prediction": "更新前预测", "readout": "更新后读出"}
    for row in rows:
        tid = row["node"] + ".out"
        sid = row["storage"]
        t = tensors[tid]
        note = actual_tensors[tid]["evidence"][0]
        text = note["explanation"]
        acc = actual_tensors[tid]["accumulation_dtype"]["reason"]
        require(
            t["storage_id"] == sid
            and row["materialization"] == "internal_reduction"
            and t["compute_dtype"]["value"] == "FP32"
            and stores[sid]["capacity"]["status"] == "unknown"
            and note == dict(evidence, explanation=text)
            and labels[row["role"]] in text
            and "未独立写出" in text
            and "溢出未知" in text
            and "tl.sum" in acc
            and "FP32" in acc
            and "实际累加精度" in acc
            and acc in text,
            tid,
        )
        t["evidence"][0] = note
        t["storage_dtype"]["reason"] = t["stored_shape"]["reason"] = text
        t["accumulation_dtype"]["reason"] = acc
        stores[sid]["capacity"].update(reason=text, evidence=note)
    refs = {t["storage_id"] for t in actual_tensors.values()}
    require(
        len(result) == 17033 and refs <= result.keys() and result.keys() - refs == orphans,
        "storage references",
    )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_MLA_ATTENTION_REVIEW.md,"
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
