"""F09-A: independently trace persistent storage owners to every ancestor of v8."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def require(condition, label):
    if not condition:
        raise ValueError(f"F09-A mismatch: {label}")


def amount(metric):
    field = "value" if metric["status"] == "known" else "known_subtotal"
    value = metric[field]
    require(metric["unit"] == "B" and type(value) is int and value >= 0, "resident bytes")
    return value


def propagate(parents, owners):
    """Walk upwards from each storage independently. Do not sum siblings."""
    used = {k: set() for k in parents}
    for sid, keys in owners.items():
        require(keys, sid)
        for key in keys:
            seen = set()
            while key is not None:
                require(key in parents and key not in seen, (sid, key))
                seen.add(key)
                used[key].add(sid)
                key = parents[key]
    return used


def implicit_owners(sid, phase):
    if sid.endswith(".runtime.decode_weight"):
        return {sid.removesuffix(".runtime.decode_weight")}
    if sid.startswith(phase + ".hybrid."):
        return {phase}
    if sid.endswith("_weight_scale.storage"):
        root, part = sid.rsplit(".", 2)[:2]
        require(part in ("w13_weight_scale", "w2_weight_scale"), sid)
        roles = ("gate", "up") if part == "w13_weight_scale" else ("down",)
        return {root + "." + role + "_gather" for role in roles}
    if sid in {
        f"language_model.model.layers.0.self_attention_res_{name}.weight.storage"
        for name in ("norm", "proj")
    }:
        return {phase + ".layer.000"}
    raise ValueError("unowned persistent object: " + sid)


def reconcile(data):
    ir = data["ir"]
    history = data["scenario"]["history_tokens"]
    root = data["scenario"]["id"]
    phase = root + ".decode"
    parents = {n["id"]: n["parent_id"] for n in ir["nodes"]}
    require(
        len(parents) == len(ir["nodes"]) == 18392
        and [k for k, v in parents.items() if v is None] == [root],
        "tree",
    )
    stores = {s["id"]: s for s in ir["storages"] if s["category"] in ("weight", "persistent_state")}
    require(len(stores) == 2507, "storage count")
    owners = defaultdict(set)
    aliases = Counter()
    tensors = ir["tensors"]
    for t in tensors:
        sid = t["storage_id"]
        if sid in stores:
            aliases[sid] += 1
            owners[sid].update(t["consumers"])
            if t["producer"]:
                owners[sid].add(t["producer"])
    implicit = stores.keys() - owners.keys()
    require(len(implicit) == 327, "implicit objects")
    for sid in implicit:
        owners[sid] = implicit_owners(sid, phase)
    used = propagate(parents, owners)
    require(used[root] == used[phase] == stores.keys(), "missing persistent storage")
    amounts = {k: amount(s["capacity"]) for k, s in stores.items()}
    weights = sum(amounts[k] for k, s in stores.items() if s["category"] == "weight")
    active = [k for k, s in stores.items() if s["category"] == "persistent_state" and aliases[k]]
    require(len(active) == 162 and all(aliases[k] == 2 for k in active), "state aliases")
    active_bytes = sum(amounts[k] for k in active)
    require(active_bytes == 69 * (221184 + 6291456) + 24 * (history + 1) * 1152, "active payload")
    request = (4 + history // 5760) * 159252480
    require(sum(amounts.values()) == weights + request, "hybrid pages")
    require(weights == 1559965580416, "weight bytes")
    partial = {
        k
        for k, s in stores.items()
        if s["capacity"]["status"] != "known"
        or s["capacity"]["formula_ref"].startswith("docs/M2_F05_")
    }
    # F09-B resolved addressing arithmetic only. Extra residency is still unverified.
    gaps = {
        n["id"]
        for n in ir["nodes"]
        if n["support"] == "unsupported"
        or n["operator"] in ("active_slot_mapping", "paged_kv_read")
    }
    blocked = propagate(parents, {"unresolved": gaps})
    metrics = {
        r["node_id"]: r["metric"]
        for r in data["analysis"]["metrics"]
        if r["name"] == "resident_capacity"
    }
    require(metrics.keys() == parents.keys(), "capacity rows")
    for key, sids in used.items():
        m = metrics[key]
        expected_status = "incomplete" if blocked[key] or partial.intersection(sids) else "known"
        require(amount(m) == sum(amounts[s] for s in sids) and m["status"] == expected_status, key)
    unknown = {
        k: sum(t[k]["value"] is None for t in tensors)
        for k in ("compute_dtype", "accumulation_dtype", "storage_dtype", "stored_shape")
    }
    merges = [t for t in tensors if t["id"].endswith(".ffn.merge.out")]
    require(len(merges) == 92, "MoE exits")
    return dict(
        nodes=len(metrics),
        persistent=len(stores),
        implicit=len(implicit),
        weight_bytes=weights,
        active_bytes=active_bytes,
        request_bytes=request,
        request_overhead=request - active_bytes,
        root_subtotal=amount(metrics[root]),
        tensor_unknown=unknown,
        moe_merge_storage_unknown=sum(t["storage_dtype"]["value"] is None for t in merges),
        capacity_status=Counter(m["status"] for m in metrics.values()),
    )


def check(directory, reference):
    for filename in ("kimi3_decode.json", "kimi3_decode.nodes.csv"):
        with (
            (directory / filename).open("rb") as current,
            (reference / filename).open("rb") as previous,
        ):
            require(
                hashlib.file_digest(current, "sha256").digest()
                == hashlib.file_digest(previous, "sha256").digest(),
                filename,
            )
    with (directory / "kimi3_decode.json").open() as stream:
        data = json.load(stream)
    require(
        data["analysis"]["formula_version"] == "m2-resource-20-decode-counts"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        "v8",
    )
    return dict(
        plan=data["scenario"]["analysis_plan"],
        history=data["scenario"]["history_tokens"],
        rate=data["scenario"]["target_tokens_per_second"],
        **reconcile(data),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.reference), indent=2, sort_keys=True))
