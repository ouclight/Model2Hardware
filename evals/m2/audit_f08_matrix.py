"""Compare both F08-A ledgers and the independent per-scene receipts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from audit_f08_coverage import CASES, FIELDS, TYPES, require

MODES = ("fused", "materialized")
PREFIX = "kimi3.decode.baseline.decode.layer."


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def statuses(items, field):
    return Counter("specified" if t[field]["value"] is not None else "unknown" for t in items)


def check_expert_edges(rows):
    by_id = {r["node_id"]: r for r in rows}
    for i in range(1, 93):
        for name in ("gate", "up", "down"):
            path = f"{PREFIX}{i:03d}.ffn.selected_experts.{name}"
            fmt = by_id[path + "_format"]
            proj = by_id[path + "_proj"]
            require(
                fmt["support"] == "unsupported"
                and fmt["output"] in proj["inputs"]
                and proj["operator"] == "expert_batched_matmul"
                and proj["status"]["compute_dtype"]
                == proj["status"]["accumulation_dtype"]
                == "unknown",
                path,
            )


def check_summary(report):
    rows = report["operators"]
    check_expert_edges(rows)
    summary = report["summary"]
    require(
        summary["operators"] == len(rows) == 16195
        and summary["operator_types"] == len({r["operator"] for r in rows}) == 44
        and summary["groups"] == len(report["groups"]) == 45,
        "family counts",
    )
    require(
        Counter(r["support"] for r in rows)
        == summary["support"]
        == {"represented": 15846, "unsupported": 349},
        "support",
    )
    require(Counter(r["rule"] for r in rows) == summary["formulas"], "formulas")
    missing = Counter(r["operator"] for r in rows if r["support"] == "unsupported")
    require(missing == summary["unsupported_by_type"] and len(missing) == 7, "unsupported")
    require(
        missing
        == {
            "unexpanded.gate_format": 92,
            "unexpanded.up_format": 92,
            "unexpanded.down_format": 92,
            "unexpanded.query_format": 24,
            "unexpanded.cache_format": 24,
            "unexpanded.cache_read": 24,
            "unexpanded.cache_addressing": 1,
        },
        "unsupported families",
    )
    missing["topk_indices"] += 92
    require(
        missing
        == summary["special_unknown_by_type"]
        == Counter(r["operator"] for r in rows if r["status"]["special_operations"] == "unknown"),
        "special",
    )
    require(
        sum(
            r["support"] == "represented"
            and any(r["status"][k] == "unknown" for k in ("logical_read", "logical_write"))
            for r in rows
        )
        == summary["represented_with_unknown_access"],
        "unknown access",
    )
    tensors = report["tensors"]
    require(len(tensors) == summary["tensors"] == 18954, "tensor count")
    contractions = [tensors[r["output"]] for r in rows if r["rule"] == "F-C-CONTRACT-1"]
    for k in ("shape", "stored_shape", *TYPES):
        require(statuses(tensors.values(), k) == summary["tensor_fields"][k], k)
        if k in TYPES:
            require(statuses(contractions, k) == summary["contraction_outputs"][k], k)


def check_modes(fused, materialized):
    require(fused["tensors"] == materialized["tensors"], "tensor drift")
    changed = set()
    for a, b in zip(fused["operators"], materialized["operators"], strict=True):
        if a == b:
            continue
        key = a["node_id"]
        changed.add(key)
        require({k for k in a if a[k] != b[k]} <= {"metrics", "status"}, key)
        for field in FIELDS:
            if field not in ("logical_read", "logical_write"):
                require(a["metrics"].get(field) == b["metrics"].get(field), key)
                continue
            x, y = a["metrics"][field], b["metrics"][field]
            if key.endswith(".output_sigmoid"):
                require(
                    a["status"][field] == "unknown"
                    and b["status"][field] == "incomplete"
                    and x["known_subtotal"] is None
                    and y["known_subtotal"] == 24576,
                    key,
                )
            else:
                require({k for k in x if x[k] != y[k]} == {"reason"}, key)
    require(
        changed
        == {
            f"{PREFIX}{i:03d}.attention.{op}"
            for i in (*range(3, 92, 4), 92)
            for op in ("output_sigmoid", "gate_mul")
        },
        "gate coverage",
    )


def verify(directory):
    results = {}
    for mode in MODES:
        root = directory / mode
        for name in ("operators.csv", "groups.csv", "coverage.json", "summary.json"):
            require(
                digest(root / "baseline" / name) == digest(root / "repeat" / name), (mode, name)
            )
        for name in ("operators.csv", "groups.csv"):
            require(digest(root / "baseline" / name) == digest(root / "rate" / name), (mode, name))
    for case in CASES:
        reports = []
        totals = {}
        for mode in MODES:
            root = directory / mode
            report = read(root / case / "coverage.json")
            check_summary(report)
            receipt = read(root / f"verified-{case}.json")
            require(
                (receipt["mode"], receipt["case"], receipt["artifact_sha256"])
                == (mode, case, report["artifact_sha256"]),
                "receipt",
            )
            totals[mode] = receipt["known_subtotals"]
            reports.append(report)
        check_modes(*reports)
        require(
            {k: totals["materialized"][k] - v for k, v in totals["fused"].items()}
            == dict(macs=0, flops=0, logical_read=589824, logical_write=589824),
            case,
        )
        results[case] = totals
    require(results["baseline"] == results["rate"], "rate")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory), indent=2, sort_keys=True))
