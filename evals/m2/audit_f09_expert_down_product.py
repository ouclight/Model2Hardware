"""Reconstruct every v19 field from v18 and the independent F09-L ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_EXPERT_DOWN_REVIEW.md"
PROOF = "01d71ff9f73b83b1086c6508ab952ffba54112f71a01e512e9174334eacf0268"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "expert-down/verified/summary.json"
    require(digest(path) == PROOF, "F09-L ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v18" / mode
    new = root / "v19" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v18 input")
    profile = Path(f"evals/m2/kimi3_runtime_expert_down_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_kda_recurrence_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"kda_recurrence_{mode}_v18", f"expert_down_{mode}_v19")
    s["formats_and_conditions"]["expert_down_case"] = {
        "value": "k3_marlin_weighted_direct_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][0] == f"{old_id} SHA-256={digest(prior)}"
        and "无 expert_map" in evidence["assumptions"][1]
        and "GEMM2 输出端加权" in evidence["explanation"],
        "Marlin evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-31-expert-down"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("down.csv")
    require(
        digest(records) == "96ba30b7af582ffc13e464a9089ba98beae6af9cb14be8a44212960e9bfe7044",
        "Marlin ledger",
    )
    with records.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    targets = {row["node"] + ".out" for row in rows}
    require(len(targets) == len(rows) == 92, "coverage")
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
    proofs = {f"{path} SHA-256={sha}" for path, sha in ledger["sources"]["marlin_files"].items()}
    require(proofs == set(evidence["assumptions"][3:]), "native sources")
    changed = set()
    for row in rows:
        require(
            row["node"] == row["write_owner"]
            and row["down_materialization"] == "internal_before_weighting",
            "Down owner",
        )
        for role, terms in [
            ("", ("加权前投影", "未独立写出", "写小计 114688 B")),
            ("weighted", ("FP32 路由权重转 BF16", "复用 workspace2", "写入已归 down_proj")),
            ("combine", ("FP32 累加", "直接写入 BF16", "控制依赖")),
        ]:
            prefix = role + "_" if role else ""
            tid = row[prefix + "node"] + ".out"
            changed.add(tid)
            sid = row[prefix + "storage"]
            t = tensors[tid]
            note = actual_tensors[tid]["evidence"][0]
            text = note["explanation"]
            require(
                t["storage_id"] == sid
                and stores[sid]["capacity"]["status"] == "unknown"
                and note == dict(evidence, explanation=text)
                and all(x in text for x in terms),
                tid,
            )
            t["evidence"][0] = note
            if not role:
                t["storage_dtype"]["reason"] = t["stored_shape"]["reason"] = text
                stores[sid]["capacity"].update(reason=text, evidence=note)
                continue
            t["storage_dtype"] = dict(value=row[prefix + "dtype"], reason=None)
            t["stored_shape"] = dict(value=json.loads(row[prefix + "shape"]), reason=None)
            if role == "weighted":
                t["compute_dtype"] = dict(value="BF16", reason=None)
            else:
                t["accumulation_dtype"] = dict(value=row["combine_accumulator"], reason=None)
            stores[sid]["capacity"] = dict(
                status="known",
                unit="B",
                value=int(row[prefix + "payload_B"]),
                formula_ref=f"F-C-EXPERT-{role.upper()}-1",
                reason=None,
                known_subtotal=None,
                evidence=note,
            )
    require(len(changed) == 276, "unique outputs")
    refs = {t["storage_id"] for t in actual_tensors.values()}
    require(
        len(result) == 17033 and refs <= result.keys() and result.keys() - refs == orphans,
        "storage references",
    )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_KDA_RECURRENCE_REVIEW.md,"
    lines = raw.splitlines(keepends=True)
    root_id = ir["nodes"][0]["id"].encode()
    for i, line in enumerate(lines):
        if b"," + root_id + b",,scenario," in line:
            lines[i] = line.replace(marker, marker[:-1] + b";" + SPEC.encode() + b",")
    require(b"".join(lines) == (new / name / CSV).read_bytes(), "CSV")
    return dict(
        mode=mode,
        name=name,
        changed=len(changed),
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
