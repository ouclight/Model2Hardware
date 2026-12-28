"""F09-P: reconcile v20 against the F09-A leaf ledger and F05/N/O evidence."""

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evals.m2.audit_f05_weight_reads import slices
from evals.m2.audit_f09_integration import reconcile
from evals.m2.audit_f09_lifetime import MLA, MODES, PINS, pinned, splits
from evals.m2.audit_f09_merge import HISTORY, PHASE
from evals.m2.audit_f09_precision import write_csv

LEAVES = "e1c412f56262ec9077eed3e6ea27ffef10614c5e1e57c50ba567a1496c1a1baa"
LIFE = "caf52500a41b040d8369c0c4cce89d9478c2234c2ec340a526c148cc6787b0ff"
PRECISION = "0c5ce9ac1d58d14fdc6a04ca9a926e9eb531915b897ff2270613c4ec3ecf98c8"
SUMS = ("macs", "flops", "logical_read", "logical_write")
SPECIAL = "special_operations"
CAP = "resident_capacity"
UNITS = dict(zip((*SUMS, SPECIAL, CAP), ("MAC", "FLOPs", "B", "B", "count", "B"), strict=True))


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-P mismatch: {label}")


def value(m):
    state = m["status"]
    v, sub = m["value"], m["known_subtotal"]
    if state == "unknown":
        require(v is sub is None, "unknown value")
        return state, None
    require((state == "known" and sub is None) or (state == "incomplete" and v is None), "status")
    amount = v if state == "known" else sub
    require(type(amount) is int and amount >= 0, "amount")
    return state, amount


def rollup(values):
    status = "known" if all(s == "known" for s, _ in values) else "incomplete"
    return status, sum(n for _, n in values if n is not None)


def expected(row, history, mode):
    key = row["node_id"]
    op = row["operator"]
    fields = {}
    for f in UNITS:
        status = row[f + "_status"]
        if status != "not_emitted":
            raw = row[f] or row[f + "_subtotal"]
            fields[f] = (status, int(raw) if raw else None)
    n = history + 1
    extra = history // 5760
    if key == PHASE + ".metadata.addressing":
        op = "active_slot_mapping"
        fields.update(
            macs=("known", 0),
            flops=("known", 0),
            special_operations=("known", 16),
            logical_read=("incomplete", 100 + 4 * extra),
            logical_write=("incomplete", 60 + 4 * extra),
        )
    elif ".attention." in key and int(key.split(".layer.")[1][:3]) in MLA:
        role = key.split(".attention.")[1]
        if role == "cache_read":
            op = "paged_kv_read"
            fields.update(
                macs=("known", 0),
                flops=("known", 0),
                special_operations=("known", 6 * n),
                logical_read=("incomplete", 1152 * n + 8 + 4 * extra),
            )
        elif role in ("cache_append", "latent_kv_write"):
            fields[CAP] = (fields[CAP][0], 1152 * n)
        elif role in ("qk", "pv"):
            macs = 96 * n * (576 if role == "qk" else 512)
            fields.update(macs=("known", macs), flops=("known", 2 * macs))
        elif role in ("score_scale", "softmax.shift", "softmax.divide", "softmax.sum"):
            fields["flops"] = ("known", 96 * (history if role == "softmax.sum" else n))
        elif role == "softmax.exp":
            fields[SPECIAL] = ("known", 96 * n)
        elif role == "softmax.max":
            if history:
                fields[SPECIAL] = ("known", 96 * history)
            else:
                del fields[SPECIAL]
        elif role == "output_sigmoid" and mode == "materialized":
            fields["logical_read"] = fields["logical_write"] = ("incomplete", 24576)
    return op, fields


def group(key):
    tail = key.removeprefix(PHASE + ".")
    if tail.startswith("layer."):
        _, i, part, *_ = tail.split(".")
        if part == "attention":
            return "MLA" if int(i) in MLA else "KDA"
        if part == "ffn":
            return "MoE" if int(i) else "dense"
        return "AttnRes_and_residual"
    if tail.startswith("final_attnres."):
        return "AttnRes_and_residual"
    return tail.split(".")[0]


def verify_csv(path, data):
    with path.open(newline="") as stream:
        for row, r in zip(csv.DictReader(stream), data["analysis"]["metrics"], strict=True):
            m = r["metric"]
            require(
                (row["node_id"], row["metric"], row["unit"], row["status"])
                == (r["node_id"], r["name"], m["unit"], m["status"])
                and row["analysis_plan"] == data["scenario"]["analysis_plan"]
                and all(
                    row[f] == ("" if m[f] is None else str(m[f]))
                    for f in ("value", "known_subtotal")
                ),
                ("csv", r["node_id"], r["name"]),
            )


def check_weight(weight, read, key):
    require(read is not None and read >= weight, (key, "weight read"))
    return read - weight


def inspect(task):
    root, mode, name, digest = task
    history = HISTORY[name]
    folder = root / "v20" / mode / name
    data = json.loads(pinned(folder / "kimi3_decode.json", digest))
    s = data["scenario"]
    require(
        s["analysis_plan"].endswith(f".fusion_{mode}_v20")
        and s["history_tokens"] == history
        and s["target_tokens_per_second"] == (40 if name == "rate" else 20)
        and data["analysis"]["formula_version"] == "m2-resource-32-fusion"
        and data["analysis"]["completeness"] == "partial"
        and data["semantic_coverage"] == "not_verified",
        name,
    )
    capacity = reconcile(data)
    ir = data["ir"]
    additions, credited = slices(ir)
    require(additions.keys().isdisjoint(credited), "duplicate weight")
    weights = additions | {k: v[0] for k, v in credited.items()}
    nodes = {n["id"]: n for n in ir["nodes"]}
    children = defaultdict(list)
    for k, node in nodes.items():
        require(node["support"] == "represented", k)
        children[node["parent_id"]].append(k)
    metrics = defaultdict(dict)
    for r in data["analysis"]["metrics"]:
        key, f, m = r["node_id"], r["name"], r["metric"]
        require(key in nodes and f not in metrics[key] and m["unit"] == UNITS[f], (key, f))
        metrics[key][f] = value(m)
    rows = pinned(root / "integration/fused/ledger/baseline/operators.csv", LEAVES)
    groups = defaultdict(Counter)
    specials = Counter()
    seen = set()
    for r in csv.DictReader(io.StringIO(rows.decode())):
        key = r["node_id"]
        op, fields = expected(r, history, mode)
        node = nodes[key]
        require(
            key not in seen
            and node["operator"] == op
            and node["parent_id"] == r["parent_id"]
            and not children[key],
            key,
        )
        require(metrics[key] == fields, (key, metrics[key], fields))
        seen.add(key)
        g = groups[group(key)]
        g["operators"] += 1
        for f in SUMS:
            status, amount = fields[f]
            g[f] += amount or 0
            if f.startswith("logical"):
                g[f + "_" + status] += 1
        if SPECIAL in fields:
            specials[op] += fields[SPECIAL][1]
        if key in weights:
            check_weight(weights[key], fields["logical_read"][1], key)
            g["weight_read"] += weights[key]
    require(
        len(seen) == 16195
        and seen == {k for k, n in nodes.items() if n["kind"] == "operator"}
        and weights.keys() <= seen,
        "leaf coverage",
    )
    layers = []
    for key in sorted(nodes.keys() - seen):
        ms = metrics[key]
        require(
            children[key] and ms.keys() == UNITS.keys() and ms[SPECIAL] == ("unknown", None), key
        )
        for f in SUMS:
            require(ms[f] == rollup([metrics[c][f] for c in children[key]]), (key, f))
        if nodes[key]["kind"] == "layer_group":
            layers.append(
                dict(node=key, **{f: ms[f][1] for f in SUMS}, resident_subtotal=ms[CAP][1])
            )
    require(len(layers) == 93, "layers")
    totals = metrics[s["id"]]
    for f in SUMS:
        require(
            totals[f]
            == ("known" if f in SUMS[:2] else "incomplete", sum(g[f] for g in groups.values())),
            f,
        )
    verify_csv(folder / "kimi3_decode.nodes.csv", data)
    return (
        dict(
            mode=mode,
            scene=name,
            history=history,
            rate=s["target_tokens_per_second"],
            **{f: totals[f][1] for f in SUMS},
            weight_read=sum(weights.values()),
            resident_subtotal=capacity["root_subtotal"],
            active_state=capacity["active_bytes"],
            request_blocks=capacity["request_bytes"],
            page_overhead=capacity["request_overhead"],
            weight_resident=capacity["weight_bytes"],
            metric_rows=len(data["analysis"]["metrics"]),
            sha256=digest,
        ),
        groups,
        layers,
        specials,
    )


def crosscheck(row, life, precision):
    mode, name, h = row["mode"], row["scene"], row["history"]
    extra = h // 5760
    gate = 589824 if mode == "materialized" else 0
    expected_totals = dict(
        macs=114661310464 + (h - 4096) * 24 * 96 * (576 + 512),
        flops=278447371371 + (h - 4096) * 24 * 96 * (2 * (576 + 512) + 4),
        logical_read=137650994132 + (h - 4096) * 24 * 1152 + 100 * extra + gate,
        logical_write=532963332 + 4 * extra + gate,
        weight_read=136990262400,
        weight_resident=1559965580416,
        active_state=69 * (221184 + 6291456) + 24 * (h + 1) * 1152,
        request_blocks=(4 + extra) * 159252480,
    )
    for field, num in expected_totals.items():
        require(row[field] == num, (mode, name, field))
    require(
        row["request_blocks"] == row["active_state"] + row["page_overhead"]
        and row["resident_subtotal"] == row["weight_resident"] + row["request_blocks"],
        "residency",
    )
    p = precision["scenarios"][mode + "-" + name]
    matches = [x for x in life["inputs"] if x["mode"] == mode and x["scene"] == name]
    require(
        len(matches) == 1
        and matches[0]["sha256"] == p["sha256"] == row["sha256"]
        and matches[0]["history"] == p["history"] == h
        and matches[0]["splits"] == splits(h)
        and p["macs"] == row["macs"],
        "N/O inputs",
    )
    peaks = [
        v["all"]["bytes"]
        for k, v in life["conditional_peaks"].items()
        if k.startswith(f"{mode}-k{splits(h)}-")
    ]
    require(
        len(peaks) == 20
        and life["temporary_peak_bytes"] is None
        and life["physical_traffic_bytes"] is None,
        "conditional scope",
    )
    return dict(
        **row,
        other_read_subtotal=row["logical_read"] - row["weight_read"],
        conditional_min_peak=min(peaks),
        conditional_max_peak=max(peaks),
        unknown_compute_macs=p["compute_dtype"]["unknown_macs"],
        unknown_accumulation_macs=p["accumulation_dtype"]["unknown_macs"],
    )


def audit(root, out, jobs):
    pins = json.loads(pinned(Path(__file__).with_name("f09n_v20_inputs.json"), PINS))
    life = json.loads(pinned(root / "lifetime/verified/summary.json", LIFE))
    precision = json.loads(pinned(root / "precision/verified/summary.json", PRECISION))
    tasks = [(root, m, n, pins[m + "-" + n]) for m in MODES for n in HISTORY]
    totals, modules, layers, specials = [], [], [], []
    baseline = {}
    counts = [f + "_" + status for f in SUMS[2:] for status in ("known", "unknown", "incomplete")]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for row, groups, layer_rows, operations in pool.map(inspect, tasks):
            totals.append(crosscheck(row, life, precision))
            case = {k: row[k] for k in ("mode", "scene", "history", "rate")}
            details = (groups, layer_rows, operations)
            if row["scene"] == "baseline":
                baseline[row["mode"]] = details
            if row["scene"] == "rate":
                require(baseline[row["mode"]] == details, "rate drift")
            for group_name, g in sorted(groups.items()):
                modules.append(
                    dict(
                        **case,
                        group=group_name,
                        **{f: g[f] for f in ("operators", *SUMS, "weight_read", *counts)},
                    )
                )
            layers.extend(case | r for r in layer_rows)
            specials.extend(
                dict(**case, operator=k, count=v) for k, v in sorted(operations.items())
            )
    require(
        len(totals) == 16
        and len(layers) == 1488
        and sum(t["metric_rows"] for t in totals) == 1574704,
        "matrix",
    )
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [
        ("scenarios", totals),
        ("modules", modules),
        ("layers", layers),
        ("special_operations", specials),
    ]:
        write_csv(out / (name + ".csv"), rows)
    report = dict(
        scope="F09-P",
        version="v20",
        completeness="partial",
        semantic_coverage="not_verified",
        per_scene=dict(nodes=18392, operators=16195, persistent=2507, implicit=327),
        inputs=dict(ledger=LEAVES, v20=PINS, lifetime=LIFE, precision=PRECISION),
        units="MAC and FLOP per token, sizes in bytes, logical traffic per token",
        subtotal_fields=[
            "resident_subtotal",
            "logical_read",
            "logical_write",
            "other_read_subtotal",
        ],
        complete_resident_bytes=None,
        complete_logical_read=None,
        complete_logical_write=None,
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
        scenarios=totals,
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    audit(args.root, args.output_dir, args.jobs)
