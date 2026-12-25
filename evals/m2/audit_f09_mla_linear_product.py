"""Reconstruct every v15 field from v14 and the independent F09-H ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_MLA_LINEAR_REVIEW.md"
PROOF = "0e6993832a383b35cb3fa5f595c23d73f91bf55d3d53adc5f7d38b8a2fad31c0"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "mla-linear/verified/summary.json"
    require(digest(path) == PROOF, "F09-H ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v14" / mode
    new = root / "v15" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v14 input")
    profile = Path(f"evals/m2/kimi3_runtime_mla_linear_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_expert_workspace_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"expert_workspace_{mode}_v14", f"mla_linear_{mode}_v15")
    s["formats_and_conditions"]["mla_linear_case"] = {
        "value": "k3_split_mla_bf16_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][0] == f"{old_id} SHA-256={digest(prior)}"
        and "辅助流事件" in evidence["assumptions"][1]
        and "分开投影" in evidence["explanation"],
        "MLA evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-27-mla-linear"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("projections.csv")
    require(
        digest(records) == "d0e7ca366cccbe425b56e559f9d3831f7530054a7cfd411a63e4e1775d2fa6e1",
        "MLA ledger",
    )
    with records.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    targets = {row["node"] + ".out" for row in rows}
    require(len(targets) == len(rows) == 120, "coverage")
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
    require(len(contracts) == 1738 and unknown == [326, 1324, 1462], "precision totals")
    views = path.with_name("views.csv")
    require(
        digest(views) == "7254925b77c9337aa113a5a17be539d35ee25e432a7e36a43de99e271666473c", "views"
    )
    with views.open(newline="") as stream:
        rows.extend(csv.DictReader(stream))
    require(len(rows) == len({r["node"] for r in rows}) == 240, "all views")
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
        note = actual_tensors[tid]["evidence"][0]
        text = note["explanation"]
        count, offset, size, stride, total = (
            int(row[f]) for f in ("rows", "offset_B", "row_slice_B", "stride_B", "allocation_B")
        )
        last = offset + (count - 1) * stride
        require(
            note["status"] == "conditional"
            and note["reference"] == SPEC
            and f"偏移 {offset} B" in text
            and f"行跨度 {stride} B" in text
            and f"有效 {row['payload_B']} B" in text
            and f"首行 [{offset}, {offset + size}) B" in text
            and f"末行 [{last}, {last + size}) B" in text,
            tid,
        )
        t.update(
            storage_id=sid,
            storage_dtype=dict(value=row["conditional_dtype"], reason=None),
            stored_shape=dict(value=[count, size // 2], reason=None),
            evidence=[note, *t["evidence"][1:]],
        )
        if row["node"] != row["write_owner"]:
            if old_sid != sid:
                removed.add(old_sid)
            continue
        cap = result[sid]["capacity"]["evidence"]
        require(
            cap["reference"] == SPEC
            and cap["status"] == "conditional"
            and f"{total} B" in cap["explanation"]
            and f"写入归 {row['role']}" in cap["explanation"]
            and "完整峰值未知" in cap["assumptions"][0],
            sid,
        )
        stores[old_sid].update(
            id=sid,
            capacity=dict(
                status="known",
                value=total,
                unit="B",
                formula_ref="F-C-MLA-LINEAR-1",
                reason=None,
                known_subtotal=None,
                evidence=cap,
            ),
        )
    require(len(removed) == 120, "obsolete placeholders")
    ir["storages"] = [v for v in ir["storages"] if v["id"] not in removed]
    refs = {t["storage_id"] for t in actual_tensors.values()}
    require(
        len(result) == 17033 and refs <= result.keys() and result.keys() - refs == orphans,
        "storage references",
    )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_EXPERT_WORKSPACE_REVIEW.md,"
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
