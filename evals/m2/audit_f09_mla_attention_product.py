"""Reconstruct every v17 field from v16 and the independent F09-J ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_MLA_ATTENTION_REVIEW.md"
PROOF = "7e99b59bcc3a7f53bc45de18a12542f566fddbfccf4ae8e892ba7cfaed631fac"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "mla-attention/verified/summary.json"
    require(digest(path) == PROOF, "F09-J ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v16" / mode
    new = root / "v17" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v16 input")
    profile = Path(f"evals/m2/kimi3_runtime_mla_attention_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_mla_bmm_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"mla_bmm_{mode}_v16", f"mla_attention_{mode}_v17")
    s["formats_and_conditions"]["mla_attention_case"] = {
        "value": "k3_grouped_triton_mla_bf16_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][0] == f"{old_id} SHA-256={digest(prior)}"
        and "TRITON_MLA" in evidence["assumptions"][1]
        and "分组注意力" in evidence["explanation"],
        "MLA evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-29-mla-attention"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("attention.csv")
    require(
        digest(records) == "9c1cb8616129c7cf736f9fcecd3564fe23f4e13ad4ac42aef29eac174667f27c",
        "MLA ledger",
    )
    with records.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["scene"] == name]
    targets = {row["node"] + ".out" for row in rows}
    require(len(targets) == len(rows) == 48, "coverage")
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
    filled = 0
    for row in rows:
        tid = row["node"] + ".out"
        sid = row["storage"]
        t = tensors[tid]
        require(
            t["storage_id"] == sid
            and t["storage_dtype"]["value"] is None
            and stores[sid]["capacity"]["status"] == "unknown",
            tid,
        )
        note = actual_tensors[tid]["evidence"][0]
        text = note["explanation"]
        require(
            note["status"] == "conditional"
            and note["reference"] == SPEC
            and "FP32" in note["assumptions"][0],
            tid,
        )
        t["evidence"][0] = note
        if row["role"] == "qk":
            require(
                "完整分数矩阵未独立写出" in text
                and "片上用量与溢出未知" in text
                and row["materialization"] == "internal_tile",
                tid,
            )
            t["storage_dtype"]["reason"] = text
            t["stored_shape"]["reason"] = text
            stores[sid]["capacity"].update(reason=text, evidence=note)
        else:
            require(
                row["role"] == "pv"
                and "BF16 latent O 98304 B" in text
                and "独立 LSE 192 B" in text
                and "V 扩展只读 O 和权重" in text,
                tid,
            )
            t.update(
                storage_dtype=dict(value=row["conditional_dtype"], reason=None),
                stored_shape=dict(value=json.loads(row["stored_shape"]), reason=None),
            )
            stores[sid]["capacity"] = dict(
                status="known",
                unit="B",
                value=int(row["standalone_payload_B"]),
                formula_ref="F-C-MLA-ATTENTION-1",
                reason=None,
                known_subtotal=None,
                evidence=note,
            )
            filled += 1
    require(filled == 24, "PV coverage")
    refs = {t["storage_id"] for t in actual_tensors.values()}
    require(
        len(result) == 17033 and refs <= result.keys() and result.keys() - refs == orphans,
        "storage references",
    )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_MLA_BMM_REVIEW.md,"
    lines = raw.splitlines(keepends=True)
    root_id = ir["nodes"][0]["id"].encode()
    for i, line in enumerate(lines):
        if b"," + root_id + b",,scenario," in line:
            lines[i] = line.replace(marker, marker[:-1] + b";" + SPEC.encode() + b",")
    require(b"".join(lines) == (new / name / CSV).read_bytes(), "CSV")
    return dict(
        mode=mode,
        name=name,
        changed=filled,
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
