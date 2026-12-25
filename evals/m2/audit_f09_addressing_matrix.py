"""Cross-check F09-B against the independent F09-A operator ledgers."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-B matrix mismatch: {label}")


def check_producers(rows, owner, pages):
    table = 4 * (3 + pages)
    expected = {
        "prepare_pos_seq_lens": (
            {"idx_mapping": 8, "query_start_loc": 8, "num_computed_tokens": 4},
            {"positions": 8, "seq_lens": 4},
        ),
        "gather_block_tables": (
            {"idx_mapping": 8, "num_blocks": 16, "block_tables": table},
            {"input_block_tables": table},
        ),
        "compute_slot_mappings": (
            {"idx_mapping": 8, "query_start_loc": 8, "positions": 8, "block_tables": 16},
            {"slot_mappings": 32},
        ),
    }
    remaining = {
        (boundary, direction, field): size
        for boundary, pair in expected.items()
        for direction, fields in zip(("read", "write"), pair, strict=True)
        for field, size in fields.items()
    }
    for row in rows:
        key = (row["boundary"], row["direction"], row["field"])
        require(
            row["owner"] == owner
            and key in remaining
            and remaining.pop(key) == row["credited_bytes"],
            key,
        )
    require(not remaining, "missing producer fields")


def check(record, ledger):
    s = record["history"]
    n = s + 1
    pages = 1 if s < 5760 else 2  # finite F09-A matrix only
    summary = json.loads((ledger / "summary.json").read_bytes())
    require(summary["artifact_sha256"] == record["artifact_sha256"], "ledger identity")
    with (ledger / "unsupported.csv").open(newline="") as f:
        leaves = {r["node_id"]: r for r in csv.DictReader(f)}
    rows = {r["node"]: r for r in record["nodes"]}
    require(
        len(rows) == len(record["nodes"]) == len(leaves) == 25 and rows.keys() == leaves.keys(),
        "owners",
    )
    producer = record["totals"]["owner"]
    phase = producer.removesuffix(".metadata.addressing")
    for node, row in rows.items():
        old = leaves[node]
        require(
            all(old[k + "_status"] == "unknown" for k in ("macs", "flops", "special_operations")),
            node,
        )
        if node == producer:
            read, write = 96 + 4 * pages, 56 + 4 * pages
            expected = {"quotient": 4, "remainder": 4, "slot_multiply": 4, "slot_add": 4}
        else:
            require(node.endswith(".attention.cache_read"), "unexpected placeholder")
            read, write = 1152 * n + 4 * pages + 4, 0
            expected = dict.fromkeys(
                (
                    "quotient",
                    "remainder",
                    "page_i32_to_i64",
                    "page_stride_multiply",
                    "token_stride_multiply",
                    "offset_add",
                ),
                n,
            )
        require(row["proposed_events"] == expected, "events")
        require(read == row["credited_read_B"] == int(old["logical_read_subtotal"]), "read")
        require(
            write
            == row["credited_write_B"]
            == int(old["logical_write_subtotal"] if node == producer else old["logical_write"]),
            "write",
        )
    # Each row is one credited field, never an additional operation or charge.
    fields = record["fields"]
    producer_rows = [r for r in fields if r["side"] == "producer"]
    require(len(producer_rows) == 14 and len(fields) == 224, "field count")
    check_producers(producer_rows, producer, pages)
    totals = record["totals"]
    require(
        totals["producer_read_bytes"] == 96 + 4 * pages
        and totals["producer_write_bytes"] == 56 + 4 * pages
        and totals["consumer_read_bytes"] == 744 + 24 * (4 * pages + 4)
        and totals["product_length_additions"] == 1
        and totals["address_integer_operations"] is None,
        "existing credits",
    )
    consumers = {
        (r["owner"], r["field"]): r["credited_bytes"]
        for r in fields
        if r["side"] == "consumer" and r["direction"] == "read"
    }
    for i in range(93):
        root = f"{phase}.layer.{i:03d}.attention."
        if i % 4 == 3 or i == 92:
            expected = [
                ("cache_append", "slot_mappings", 8),
                ("cache_read", "seq_lens", 4),
                ("cache_read", "input_block_tables", 4 * pages),
            ]
        else:
            expected = [
                ("convolution.window", "state_indices", 4),
                ("recurrence.state_float", "state_indices", 4),
            ]
        for node, field, size in expected:
            require(consumers.pop((root + node, field), None) == size, (i, field))
    require(not consumers and record["totals"]["control_edges"] == 93, "control edges")
    require(set(record["examples"]) == {"1", "2", "4"}, "split cases")
    for k, trace in record["examples"].items():
        width = (n + int(k) - 1) // int(k)
        lanes = sum(((min(n - i, width) + 31) // 32) * 32 for i in range(0, n, width))
        require(
            trace["masked_lanes_per_head_group"] == lanes - n
            and trace["active"] == n
            and trace["distinct_columns"] == pages
            and trace["kda_indices"] == [1, 2, 3]
            and trace["kda_unused_slots"] == [16384 + s, 32768 + s, 49152 + s]
            and trace["mla_slot"] == 57600 + s
            and trace["last"] == [pages - 1, 9 + pages, s - 5760 * (pages - 1)],
            "synthetic trace",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("integration", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / "summary.json").read_bytes())
    require(report["scope"] == "F09-B" and report["product_updated"] is False, "scope")
    seen = set()
    for filename, digest in report["files"].items():
        require(Path(filename).name == filename, "file name")
        raw = (args.directory / filename).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, filename)
        row = json.loads(raw)
        mode, name = row["mode"], row["name"]
        require(filename == f"{mode}-{name}.json" and mode in ("fused", "materialized"), "scene")
        check(row, args.integration / mode / "ledger" / name)
        seen.add((mode, row["history"], row["rate"]))
    cases = {(s, 20) for s in (0, 4096, 5758, 5759, 5760, 5761, 8192)} | {(4096, 40)}
    require(
        len(report["files"]) == 16
        and seen == {(m, s, r) for m in ("fused", "materialized") for s, r in cases},
        "coverage",
    )
    print(
        json.dumps(
            dict(
                scenes=len(seen),
                nodes=len(seen) * 25,
                fields=len(seen) * 224,
                controls=len(seen) * 93,
            )
        )
    )


if __name__ == "__main__":
    main()
