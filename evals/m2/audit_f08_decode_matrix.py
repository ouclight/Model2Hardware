"""Cross-check both I04 ledgers and their boundary scenes. No runtime dependencies."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from audit_f08_coverage import CASES, require

SCENES = {**CASES, **{f"s{s}": (s, 20) for s in range(5758, 5762)}}
# Section 5 of the integration spec, before materializing MLA sigmoid.
BASE = {
    0: (104393654272, 257874310251, 137537747924, 532963332),
    4096: (114661310464, 278447371371, 137650994132, 532963332),
    8192: (124928966656, 299020432491, 137764240440, 532963336),
}
SUMS = ("macs", "flops", "logical_read", "logical_write")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_ledger(path, mode, name):
    directory = path / mode / "ledger" / name
    summary = json.loads((directory / "summary.json").read_bytes())
    require(
        (summary["history"], summary["rate"]) == SCENES[name]
        and summary["mode"] == mode
        and summary["formula_version"] == "m2-resource-20-decode-counts",
        directory,
    )
    require(
        summary["artifact_sha256"] == digest(path / mode / name / "kimi3_decode.json"), "digest"
    )
    groups = Counter()
    unsupported = []
    ids = set()
    total = Counter()
    statuses = Counter()
    selection = 0
    with (directory / "operators.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["node_id"]
            require(key not in ids and row["test"] and json.loads(row["sources"]), key)
            ids.add(key)
            groups[row["operator"], row["rule"], row["special_rule"], row["support"]] += 1
            statuses[row["special_operations_status"]] += 1
            gaps = json.loads(row["gaps"])
            if row["support"] == "unsupported":
                require("unsupported" in gaps and row["unsupported_reason"], key)
                unsupported.append(row)
            if row["operator"] == "topk_indices":
                require(
                    row["special_rule"] == "F-C-COMPARE-2"
                    and row["special_operations"] == "5584"
                    and row["storage_dtype"] == "INT32"
                    and row["macs"] == row["flops"] == "0"
                    and row["logical_write"] == "64",
                    key,
                )
                selection += int(row["special_operations"])
            for field in SUMS:
                total[field] += int(row[field] or row[field + "_subtotal"] or 0)
    require(
        len(ids) == 16195
        and len(unsupported) == 25
        and selection == summary["topk_comparisons"] == 513728,
        "coverage",
    )
    require(statuses == summary["special"], "special statuses")
    with (directory / "unsupported.csv").open(newline="") as stream:
        require(list(csv.DictReader(stream)) == unsupported, "unsupported rows")
    with (directory / "groups.csv").open(newline="") as stream:
        actual = list(csv.DictReader(stream))
        require(
            len(actual) == summary["groups"] == len(groups)
            and {
                (r["operator"], r["rule"], r["special_rule"], r["support"]): int(r["leaves"])
                for r in actual
            }
            == groups,
            "groups",
        )
    root = summary["root_subtotals"]
    require(
        root["special_operations"] is None and all(root[k] == total[k] for k in SUMS), "root sums"
    )
    return summary


def check(path):
    rows = 0
    seen = set()
    for name, (history, _) in SCENES.items():
        pair = [check_ledger(path, mode, name) for mode in ("fused", "materialized")]
        rows += sum(r["rows"] for r in pair)
        seen.update(r["artifact_sha256"] for r in pair)
        a, b = (r["root_subtotals"] for r in pair)
        if history in BASE:
            require(tuple(a[k] for k in SUMS) == BASE[history], name)
        require(
            b
            == {
                **a,
                "logical_read": a["logical_read"] + 589824,
                "logical_write": a["logical_write"] + 589824,
            },
            name,
        )
    for mode in ("fused", "materialized"):
        ledgers = path / mode / "ledger"
        for filename in ("operators.csv", "unsupported.csv", "groups.csv"):
            require(
                digest(ledgers / "baseline" / filename) == digest(ledgers / "rate" / filename),
                "rate invariance",
            )
    require(rows == 1574704 and len(seen) == 16, "matrix size")
    return dict(
        artifacts=len(seen), metric_rows=rows, operators=len(seen) * 16195, rate_invariant=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory), indent=2))
