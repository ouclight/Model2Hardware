"""Reconstruct every v12 field from v11 and the independent F09-E ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_FFN_REVIEW.md"
PROOF = "c16d1825231dd9b89666190051ead5ace94477c6a1e5ca63dd5443c342eb8f74"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "ffn/verified/summary.json"
    require(digest(path) == PROOF, "F09-E ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v11" / mode
    new = root / "v12" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v11 input")
    profile = Path(f"evals/m2/kimi3_runtime_ffn_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_projection_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"projection_{mode}_v11", f"ffn_{mode}_v12")
    s["formats_and_conditions"]["ffn_storage_case"] = {
        "value": "k3_eager_bf16_situ_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    situ = ledger["sources"]["situ_receipt"]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][:2]
        == [f"{old_id} SHA-256={digest(prior)}", f"evals/m2/ffn_situ_sources.json SHA-256={situ}"]
        and "F.linear" in evidence["assumptions"][2]
        and "Gate、Up" in evidence["explanation"],
        "FFN evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-24-ffn-storage"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("outputs.csv")
    require(
        digest(records) == "7fd17c5313d2e9a39a4c47583dca53d35e07802dad5918a41d2048e9caa979d9",
        "FFN ledger",
    )
    with records.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    targets = {row["node"] + ".out" for row in rows}
    require(len(targets) == len(rows) == 279, "coverage")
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
    require(len(contracts) == 1738 and unknown == [906, 1324, 1462], "precision totals")
    path = path.with_name("buffers.csv")
    require(
        digest(path) == "6f55460bc7d5647502d760cdbc371626a5253d72ede544515b81e3f200566703",
        "buffers",
    )
    with path.open(newline="") as stream:
        groups = {r["storage"]: r for r in csv.DictReader(stream)}
    require(
        len(groups) == 186 and sum(int(r["payload_B"]) for r in groups.values()) == 3069952,
        "payload",
    )
    result = {v["id"]: v for v in actual["ir"]["storages"]}
    offsets = dict.fromkeys(groups, 0)
    for row in rows:
        tid = row["node"] + ".out"
        t = tensors[tid]
        sid = row["candidate_storage"]
        old_sid = row["current_storage"]
        size = int(groups[sid]["payload_B"])
        start = offsets[sid]
        end = start + int(row["slice_B"])
        offsets[sid] = end
        note = actual_tensors[tid]["evidence"]
        require(
            len(note) == 1
            and note[0]["reference"] == SPEC
            and note[0]["status"] == "conditional"
            and f"[{start}, {end}) B" in note[0]["explanation"]
            and f"整行 {size} B" in note[0]["explanation"]
            and int(row["offset_B"]) == start
            and row["owner"] == groups[sid]["write_owner"]
            and t["storage_id"] == old_sid
            and stores[old_sid]["capacity"]["status"] == "unknown",
            tid,
        )
        t.update(
            storage_dtype=dict(value="BF16", reason=None),
            stored_shape=dict(value=json.loads(row["stored_shape"]), reason=None),
            storage_id=sid,
            evidence=note,
        )
        if start:
            require(row["role"] == "up" and sid in stores, tid)
            del stores[old_sid]
        else:
            cap = result[sid]["capacity"]["evidence"]
            require(
                cap["reference"] == SPEC
                and cap["status"] == "conditional"
                and f"整行 {size} B" in cap["explanation"],
                sid,
            )
            stores[old_sid].update(
                id=sid,
                capacity=dict(
                    status="known",
                    value=size,
                    unit="B",
                    formula_ref="F-C-FFN-1",
                    reason=None,
                    known_subtotal=None,
                    evidence=cap,
                ),
            )
            if old_sid != sid:
                stores[sid] = stores[old_sid]
    require(all(offsets[k] == int(v["payload_B"]) for k, v in groups.items()), "partition")
    ir["storages"] = [v for v in ir["storages"] if v["id"] in stores]
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_CONTRACTIONS_REVIEW.md,"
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
