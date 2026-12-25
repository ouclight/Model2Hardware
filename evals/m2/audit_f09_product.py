"""Independent v8 to v9 ledger. Requires the pinned F09-B evidence directory."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

SPEC = "docs/M2_F09_ADDRESSING_REVIEW.md"
B_DIGEST = "2b37dc22e25b96eb54942bf4e72395a45864dc24a9ef709a45dd14e058d932b1"


def require(ok, what):
    if not ok:
        raise ValueError(f"F09 product mismatch: {what}")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(old, new, proof):
    mode, name = proof["mode"], proof["name"]
    prior = old / mode / name
    current = new / mode / name
    src = prior / "kimi3_decode.json"
    require(digest(src) == proof["artifact_sha256"], "v8 identity")
    before = json.loads(src.read_bytes())
    after = json.loads((current / "kimi3_decode.json").read_bytes())
    s, t = before["scenario"], after["scenario"]
    require(t == json.loads((new / mode / f"scenario-{name}.json").read_bytes()), "scenario")
    plan = f"kimi3.decode.vllm_0_34_0.latent_mla.address_{mode}_v9"
    require(
        t["analysis_plan"] == plan
        and after["semantic_coverage"] == "not_verified"
        and after["analysis"]["completeness"] == "partial",
        "scope",
    )
    f = t["formats_and_conditions"]
    profile = Path(f"evals/m2/kimi3_runtime_address_{mode}.json")
    require(
        f["runtime_profile_sha256"]["value"] == digest(profile)
        and f["runtime_profile"]["value"] == json.loads(profile.read_bytes())["profile_id"]
        and f["address_count_case"] == {"reason": None, "value": "k3_active_addresses_v1"},
        "profile",
    )
    # Profile identities occur in storage, tensor and traffic evidence as well.
    mapping = {
        s["formats_and_conditions"][k]["value"]: f[k]["value"]
        for k in ("runtime_profile_sha256", "runtime_profile")
    }
    del before, s
    raw = src.read_bytes()
    for key, value in mapping.items():
        raw = raw.replace(key.encode(), value.encode())
    expected = json.loads(raw)
    del raw
    s = expected["scenario"]
    s["analysis_plan"] = plan
    s["formats_and_conditions"]["address_count_case"] = f["address_count_case"]
    nodes = {r["id"]: r for r in after["ir"]["nodes"]}
    for prev, actual in [(s, t), (expected["ir"]["nodes"][0], after["ir"]["nodes"][0])]:
        require(
            actual["evidence"][-1]["reference"] == SPEC
            and actual["evidence"][-1]["status"] == "conditional",
            "scope evidence",
        )
        prev["evidence"][-1]["explanation"] = actual["evidence"][-2]["explanation"]
        prev["evidence"].append(actual["evidence"][-1])
    events = {r["node"]: sum(r["proposed_events"].values()) for r in proof["nodes"]}
    require(len(events) == 25, "F09-B targets")
    ancestors = set()
    for r in expected["ir"]["nodes"]:
        key = r["id"]
        if key not in events:
            continue
        producer = key.endswith(".metadata.addressing")
        require(r["support"] == "unsupported" and nodes[key]["support"] == "represented", key)
        r.update(
            support="represented",
            unsupported_reason=None,
            operator="active_slot_mapping" if producer else "paged_kv_read",
            label="有效行块表与槽位生成" if producer else "分页 KV 读取（含当前行）",
        )
        r["evidence"] = nodes[key]["evidence"]
        require(len(r["evidence"]) == 1 and r["evidence"][0]["reference"] == SPEC, key)
        parent = r["parent_id"]
        while parent:
            ancestors.add(parent)
            parent = nodes[parent]["parent_id"]
    require(
        len(ancestors) == 51 and all(n["support"] == "represented" for n in nodes.values()),
        "rollup set",
    )
    expected["analysis"]["formula_version"] = "m2-resource-21-active-addresses"
    metrics = after["analysis"]["metrics"]
    rows = expected["analysis"]["metrics"]
    changed = 0
    for r, actual in zip(rows, metrics, strict=True):
        key, field, m = r["node_id"], r["name"], r["metric"]
        if field not in ("macs", "flops", "special_operations"):
            continue
        if key in events:
            require(m["status"] == "unknown", key)
            value = events[key] if field == "special_operations" else 0
            rule = "F-C-SLOT-1" if key.endswith(".metadata.addressing") else "F-C-PAGE-1"
            m["formula_ref"] = m["formula_ref"].rsplit("/", 1)[0] + "/" + rule
            m["evidence"]["explanation"] = nodes[key]["evidence"][0]["explanation"]
        elif key in ancestors and field != "special_operations":
            require(m["status"] == "incomplete" and type(m["known_subtotal"]) is int, key)
            value = m["known_subtotal"]
            m["evidence"]["explanation"] = "仅相加直接子节点，包含后代一次。"
        else:
            continue
        m.update(status="known", value=value, reason=None, known_subtotal=None)
        require(r == actual, (key, field))
        changed += 1
    require(changed == 177 and expected == after, "unexpected JSON delta")
    filename = "kimi3_decode.nodes.csv"
    with (prior / filename).open(newline="") as a, (current / filename).open(newline="") as b:
        for left, right, r in zip(csv.DictReader(a), csv.DictReader(b), rows, strict=True):
            key, field, m = r["node_id"], r["name"], r["metric"]
            require((left["node_id"], left["metric"]) == (key, field), key)
            left["analysis_plan"] = plan
            node = nodes[key]
            if key in events or not node["parent_id"]:
                left.update(
                    node_source=";".join(e["reference"] for e in node["evidence"]),
                    label=node["label"],
                    support="represented",
                    unsupported_reason="",
                )
            if (
                (key in events or key in ancestors)
                and field in ("macs", "flops", "special_operations")
                and m["status"] == "known"
            ):
                left.update(
                    value=str(m["value"]),
                    status="known",
                    known_subtotal="",
                    reason="",
                    formula=m["formula_ref"],
                )
            require(left == right, (key, field, "csv"))
    return dict(
        mode=mode,
        name=name,
        metric_rows=len(rows),
        nodes=len(nodes),
        changed=changed,
        unsupported=0,
        sha256=digest(current / "kimi3_decode.json"),
        csv_sha256=digest(current / filename),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="outputs/m2f09")
    p.add_argument("mode", choices=("fused", "materialized"))
    p.add_argument("name")
    args = p.parse_args()
    folder = args.root / "addressing/verified"
    summary = folder / "summary.json"
    require(digest(summary) == B_DIGEST, "F09-B receipt")
    filename = f"{args.mode}-{args.name}.json"
    require(
        digest(folder / filename) == json.loads(summary.read_bytes())["files"][filename],
        "F09-B scene",
    )
    proof = json.loads((folder / filename).read_bytes())
    print(json.dumps(compare(args.root / "integration", args.root / "v9", proof)))
