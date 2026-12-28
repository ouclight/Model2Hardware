"""Reconstruct every v13 field from v12 and the independent F09-F ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_REMAINING_REVIEW.md"
PROOF = "7a5ecd303fa7eb532f04584444d5eab2509c6608eda07dd669febcd8e7ec11c9"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "remaining/final/summary.json"
    require(digest(path) == PROOF, "F09-F ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v12" / mode
    new = root / "v13" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v12 input")
    profile = Path(f"evals/m2/kimi3_runtime_kda_projection_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_ffn_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"ffn_{mode}_v12", f"kda_projection_{mode}_v13")
    s["formats_and_conditions"]["kda_projection_case"] = {
        "value": "k3_eager_bf16_qkvgfab_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][0] == f"{old_id} SHA-256={digest(prior)}"
        and "F.linear" in evidence["assumptions"][1]
        and "六个切片" in evidence["explanation"],
        "KDA evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-25-kda-projection-storage"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("outputs.csv")
    require(
        digest(records) == "785c3fe632ff24560e0a56fddc76195c31b48ec6802f3be67ef1e8a70303fa46",
        "KDA ledger",
    )
    with records.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["group"] in ("kda_packed", "kda_linear")]
    targets = {row["node"] + ".out" for row in rows}
    require(len(targets) == len(rows) == 276, "coverage")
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
    require(len(contracts) == 1738 and unknown == [630, 1324, 1462], "precision totals")
    path = path.with_name("layouts.csv")
    require(
        digest(path) == "0c87f3723d7ff0a05121bf94a1cdea9e009680634003687590daeaf1ba09b19d",
        "layouts",
    )
    with path.open(newline="") as stream:
        layouts = [
            r for r in csv.DictReader(stream) if not r["role"].startswith("selected_experts.")
        ]
    layers = {r["node"].rsplit(".", 1)[0] for r in rows}
    require(len(layers) == 69 and len(layouts) == 8, "KDA count")
    result = {s["id"]: s for s in actual["ir"]["storages"]}
    removed = set()
    orphans = set(stores) - {t["storage_id"] for t in tensors.values()}
    for base in sorted(layers):
        cursor = 0
        for row in layouts:
            role = row["role"]
            tid = base + "." + role + ".out"
            t = tensors[tid]
            old_sid = tid + ".storage"
            packed = row["local_buffer"] == "in_proj_qkvgfab"
            sid = base + "." + row["local_buffer"] + ".out.storage"
            start, size, total = (int(row[f]) for f in ("offset_B", "row_slice_B", "stride_B"))
            require(
                start == (cursor if packed else 0)
                and size == 2 * t["shape"]["value"][-1]
                and t["storage_id"] == old_sid
                and stores[old_sid]["capacity"]["status"] == "unknown"
                and (t["storage_dtype"]["value"] is None) == (tid in targets),
                tid,
            )
            if packed:
                cursor += size
            note = actual_tensors[tid]["evidence"][0]
            require(
                note["reference"] == SPEC
                and note["status"] == "conditional"
                and f"{role} [{start}, {start + size}) B" in note["explanation"]
                and f"整行 {total} B" in note["explanation"],
                tid,
            )
            t.update(
                storage_id=sid,
                storage_dtype=dict(value="BF16", reason=None),
                stored_shape=dict(value=[1, size // 2], reason=None),
                evidence=[note, *t["evidence"][1:]],
            )
            if role == "g_proj":
                tensors[base + ".output_gate_heads.out"]["storage_id"] = sid
            if start:
                removed.add(old_sid)
                continue
            cap = result[sid]["capacity"]["evidence"]
            require(
                cap["reference"] == SPEC
                and cap["status"] == "conditional"
                and f"整行 {total} B" in cap["explanation"],
                sid,
            )
            stores[old_sid].update(
                id=sid,
                capacity=dict(
                    status="known",
                    value=total,
                    unit="B",
                    formula_ref="F-C-KDA-PROJ-1",
                    reason=None,
                    known_subtotal=None,
                    evidence=cap,
                ),
            )
        require(cursor == 98752, base)
    ir["storages"] = [v for v in ir["storages"] if v["id"] not in removed]
    refs = {t["storage_id"] for t in actual_tensors.values()}
    require(
        len(result) == 17245 and refs <= result.keys() and result.keys() - refs == orphans,
        "storage references",
    )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_FFN_REVIEW.md,"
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
