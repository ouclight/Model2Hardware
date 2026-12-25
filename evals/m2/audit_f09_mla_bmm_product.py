"""Reconstruct every v16 field from v15 and the independent F09-I ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_MLA_BMM_REVIEW.md"
PROOF = "a9b91c17f5de4cba0544afbb5cfc7c08d74c75d405a60d99b8a2d23f91a81624"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "mla-bmm/verified/summary.json"
    require(digest(path) == PROOF, "F09-I ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v15" / mode
    new = root / "v16" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v15 input")
    profile = Path(f"evals/m2/kimi3_runtime_mla_bmm_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_mla_linear_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"mla_linear_{mode}_v15", f"mla_bmm_{mode}_v16")
    s["formats_and_conditions"]["mla_bmm_case"] = {
        "value": "k3_cold_mla_bmm_bf16_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][0] == f"{old_id} SHA-256={digest(prior)}"
        and "TRITON_MLA" in evidence["assumptions"][1]
        and "双 BMM" in evidence["explanation"],
        "MLA evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-28-mla-bmm"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("projections.csv")
    require(
        digest(records) == "c4b2d6c50b58a8a1e53c166d39487eb0b42d6e7490bfa85bba6b8ef9bbcf7355",
        "MLA ledger",
    )
    with records.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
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
    require(len(contracts) == 1738 and unknown == [278, 1324, 1462], "precision totals")
    layouts = path.with_name("layouts.csv")
    require(
        digest(layouts) == "f714b39e8d2bba4f8c2e24c75e0734497ba5776de819c022323c897a6106539e",
        "layouts",
    )
    with layouts.open(newline="") as stream:
        offsets = {r["role"]: r["weight_offset_elements"] for r in csv.DictReader(stream)}
    result = {s["id"]: s for s in actual["ir"]["storages"]}
    orphans = set(stores) - {t["storage_id"] for t in tensors.values()}
    require(len(orphans) == 327, "original orphans")
    changed = set()
    for row in rows:
        sid = row["storage"]
        total = int(row["allocation_B"])
        for tid in json.loads(row["aliases"]):
            t = tensors[tid]
            require(
                tid not in changed
                and t["storage_id"] == sid
                and t["storage_dtype"]["value"] is None,
                tid,
            )
            changed.add(tid)
            note = actual_tensors[tid]["evidence"][0]
            text = note["explanation"]
            require(note["status"] == "conditional" and note["reference"] == SPEC, tid)
            if tid in targets:
                shape = [int(row["rows"]), int(row["columns"])]
                require(
                    f"调用 [96,1,{shape[1]}]" in text
                    and f"输入头跨度 {row['input_stride_B']} B" in text
                    and f"输出头跨度 {row['output_stride_B']} B" in text
                    and f"权重偏移 {offsets[row['role']]} 元素" in text,
                    tid,
                )
                if row["role"] == "v_expand":
                    require("不读 LSE" in text and "直接写入预分配 attn_out" in text, tid)
            else:
                shape = [1, 12288]
                require(tid.endswith(".flatten.out") and "共享" in text and "24576 B" in text, tid)
            t.update(
                storage_dtype=dict(value=row["conditional_dtype"], reason=None),
                stored_shape=dict(value=shape, reason=None),
                evidence=[note, *t["evidence"][1:]],
            )
        cap = result[sid]["capacity"]["evidence"]
        require(
            cap["status"] == "conditional"
            and cap["reference"] == SPEC
            and f"{total} B" in cap["explanation"],
            sid,
        )
        stores[sid]["capacity"] = dict(
            status="known",
            value=total,
            unit="B",
            formula_ref="F-C-MLA-BMM-1",
            reason=None,
            known_subtotal=None,
            evidence=cap,
        )
    require(len(changed) == 72, "alias coverage")
    refs = {t["storage_id"] for t in actual_tensors.values()}
    require(
        len(result) == 17033 and refs <= result.keys() and result.keys() - refs == orphans,
        "storage references",
    )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_MLA_LINEAR_REVIEW.md,"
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
