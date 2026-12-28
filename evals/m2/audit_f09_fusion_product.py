"""Reconstruct every v20 field from v19 and the independent F09-M ledger."""

import argparse
import csv
import json
from pathlib import Path

from audit_f09_product import digest, require

SPEC = "docs/M2_F09_FUSION_REVIEW.md"
PROOF = "c68c0760c3aab89fb2856cac1e61ca99637336dd25dfb203d2404629d7f48085"
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def audit(root, mode, name):
    path = root / "fusion/verified/summary.json"
    require(digest(path) == PROOF, "F09-M ledger")
    ledger = json.loads(path.read_bytes())
    old = root / "v19" / mode
    new = root / "v20" / mode
    src = old / name / JSON
    require(digest(src) == ledger["inputs"][mode + "-" + name], "v19 input")
    profile = Path(f"evals/m2/kimi3_runtime_fusion_{mode}.json")
    prior = Path(f"evals/m2/kimi3_runtime_expert_down_{mode}.json")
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
    s["analysis_plan"] = plan.replace(f"expert_down_{mode}_v19", f"fusion_{mode}_v20")
    s["formats_and_conditions"]["fusion_case"] = {
        "value": "k3_attnres_situ_boundary_v1",
        "reason": None,
    }
    evidence = actual["scenario"]["evidence"][-1]
    require(
        evidence["reference"] == SPEC
        and evidence["status"] == "conditional"
        and evidence["assumptions"][0] == f"{old_id} SHA-256={digest(prior)}"
        and "未选择后端" in evidence["assumptions"][1]
        and "AttnRes 与普通 CUDA SiTU" in evidence["explanation"],
        "fusion evidence",
    )
    s["evidence"].append(evidence)
    require(s == json.loads((new / f"scenario-{name}.json").read_bytes()), "standalone scenario")
    ir = expected["ir"]
    ir["nodes"][0]["evidence"].append(evidence)
    expected["analysis"]["formula_version"] = "m2-resource-32-fusion"
    tensors = {t["id"]: t for t in ir["tensors"]}
    stores = {v["id"]: v for v in ir["storages"]}
    records = path.with_name("leaves.csv")
    require(
        digest(records) == "5df959a9aa2f1e3255b46c0d661812d367008bf2e5a1a50aef2b69638490f992",
        "fusion ledger",
    )
    with records.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    targets = {row["node"] + ".out" for row in rows}
    require(len(targets) == len(rows) == 7438, "coverage")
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
    source = ledger["sources"]
    require(
        evidence["assumptions"][2:]
        == [
            f"evals/m2/ffn_situ_sources.json SHA-256={source['situ_receipt']}",
            *(f"{r['path']} SHA-256={r['sha256']}" for r in source["attnres"]),
        ],
        "fusion receipts",
    )
    bounds = path.with_name("regions.csv")
    require(
        digest(bounds) == "4f84aafc675952839b30a1eee4acf8f919144a3fe472641ac0f482a1c36f031d",
        "boundaries",
    )
    with bounds.open(newline="") as stream:
        regions = {r["owner"]: r for r in csv.DictReader(stream)}
    require(len(regions) == 372, "owners")
    shapes = {
        "attnres": [1, 7168],
        "dense": [1, 33792],
        "shared": [1, 6144],
        "selected_experts": [16, 3072],
    }
    changed = set()
    for row in rows:
        key = row["node"]
        r = regions[row["owner"]]
        tid = key + ".out"
        t = tensors[tid]
        sid = row["storage"]
        require(t["storage_id"] == sid and stores[sid]["capacity"]["status"] == "unknown", tid)
        note = actual_tensors[tid]["evidence"][0]
        text = note["explanation"]
        require(
            note
            == dict(
                status="conditional",
                reference=SPEC,
                explanation=text,
                assumptions=["仅计逻辑边界，物理流量未知。"],
            ),
            key,
        )
        changed.add(tid)
        t["evidence"].insert(0, note)
        if row["role"] != "output":
            term = {
                "inplace_update": "前缀原位更新",
                "block_save": "保存更新后的前缀",
                "reset_alias": "前缀引用替换",
                "view": "融合内部视图",
                "internal": "融合内部计算",
            }[row["role"]]
            require(
                term in text
                and r["owner"] in text
                and ("保留权重读取 14336 B" in text) == (row["weight_read_B"] == "14336"),
                key,
            )
            t["storage_dtype"]["reason"] = t["stored_shape"]["reason"] = text
            if not key.endswith(".weights_view"):
                stores[sid]["capacity"].update(reason=text, evidence=note)
            continue
        attn = r["family"] == "attnres"
        terms = [r[k] + " B" for k in ("read_B", "write_B", "output_B")]
        if attn:
            terms.extend(
                [
                    r["blocks"] + " 个历史块",
                    str(int(bool(r["delta"]))) + " 次原位更新",
                    str(int(bool(r["save_slot"]))) + " 次槽写入",
                ]
            )
            if r["reset"] == "True":
                terms.append("前缀引用替换")
        else:
            terms.append("Gate/Up")
            if r["family"] == "selected_experts":
                terms.append("复用 workspace13")
        require(all(v in text for v in terms), key)
        t["storage_dtype"] = dict(value="BF16", reason=None)
        t["stored_shape"] = dict(value=shapes[r["family"]], reason=None)
        stores[sid]["capacity"] = dict(
            status="known",
            unit="B",
            value=int(r["output_B"]),
            formula_ref="F-C-ATTNRES-1" if attn else "F-C-SITU-1",
            reason=None,
            known_subtotal=None,
            evidence=note,
        )
    refs = {t["storage_id"] for t in actual_tensors.values()}
    require(
        len(result) == 17033 and refs <= result.keys() and result.keys() - refs == orphans,
        "storage references",
    )
    for section in expected:
        require(expected[section] == actual[section], (mode, name, section))
    require(expected.keys() == actual.keys(), "fields")
    raw = (old / name / CSV).read_bytes().replace(plan.encode(), s["analysis_plan"].encode())
    marker = b"docs/M2_F09_EXPERT_DOWN_REVIEW.md,"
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
