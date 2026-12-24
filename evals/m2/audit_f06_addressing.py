"""Independently reconcile active-row addressing with F06-B and original v5 CSV."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from audit_f06_active import require

PREFIX = "kimi3.decode.baseline.decode."
META = PREFIX + "metadata.addressing"
SHA = "35e41f56a9d0ef114e55942a4b1f487be12564292dfa9877f5fd2a0e40de1102"


def check_case(directory, pool, source, history, rate, receipt):
    report = json.loads((directory / "addressing.json").read_bytes())
    prior = json.loads((pool / "pool.json").read_bytes())
    require(
        report["scope"] == "F06-C"
        and report["selected"] is False
        and report["addressing_sources"] == receipt
        and report["pool_sources"] == prior["sources"],
        directory,
    )
    for field in ("model_commit", "runtime_commit", "profile_sha256", "snapshot_files"):
        require(report[field] == prior[field], field)
    require(
        (report["history_tokens"], report["target_tokens_per_second"]) == (history, rate), directory
    )
    n = history + 1
    pages = history // 5760 + 1
    require(
        report["manager_block_tokens"]
        == report["conditional_kernel_block_tokens"]
        == prior["case"]["manager_block_tokens"]
        == 5760,
        "page size",
    )
    require(
        prior["case"]["request_blocks"] == pages + 3 and prior["case"]["selected"] is False, "pool"
    )
    expected = {}

    def entry(owner, kernel, field, count, width, write=False, credited=False):
        key = (owner, kernel, field, "write" if write else "read")
        require(key not in expected, key)
        expected[key] = (count * width, count * width if credited else 0)

    prepare, gather, slot = "prepare_pos_seq_lens", "gather_block_tables", "compute_slot_mappings"
    for fn in (prepare, gather, slot):
        entry(META, fn, "idx_mapping", 1, 8)
    for fn in (prepare, slot):
        entry(META, fn, "query_start_loc", 2, 4)
    entry(META, prepare, "num_computed_tokens", 1, 4)
    entry(META, prepare, "seq_lens", 1, 4, write=True)
    entry(META, prepare, "positions", 1, 8, write=True)
    entry(META, gather, "num_blocks", 4, 4)
    entry(META, gather, "block_tables", pages + 3, 4)
    entry(META, gather, "input_block_tables", pages + 3, 4, write=True)
    entry(META, slot, "positions", 1, 8)
    entry(META, slot, "block_tables", 4, 4)
    entry(META, slot, "slot_mappings", 4, 8, write=True)
    previous = {META: ("unknown", "", "")}
    for i in range(93):
        prefix = PREFIX + f"layer.{i:03d}.attention."
        if i % 4 == 3 or i == 92:
            append = prefix + "cache_append"
            cache = prefix + "cache_read"
            previous[append] = ("known", "8", "")
            previous[cache] = ("incomplete", "", str(n * 1152))
            entry(append, "mla_insert", "slot_mappings", 1, 8, credited=True)
            entry(cache, "decode_attention_fwd", "seq_lens", 1, 4)
            entry(cache, "decode_attention_fwd", "input_block_tables", pages, 4)
        else:
            for op, kernel, size in (
                ("convolution.window", "causal_conv1d_update", 221188),
                ("recurrence.state_float", "fused_recurrent_kda_packed_decode", 6291460),
            ):
                previous[prefix + op] = ("known", str(size), "")
                entry(prefix + op, kernel, "state_indices", 1, 4, credited=True)
    with (source / "kimi3_decode.nodes.csv").open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["metric"] == "logical_read" and r["node_id"] in previous:
                require(
                    previous.pop(r["node_id"]) == (r["status"], r["value"], r["known_subtotal"]),
                    r["node_id"],
                )
    require(not previous, "missing v5 credits")
    with (directory / "accesses.csv").open(encoding="utf-8", newline="") as stream:
        for row, item in zip(csv.DictReader(stream), report["accesses"], strict=True):
            key = tuple(item[k] for k in ("owner", "boundary", "field", "direction"))
            require(expected.pop(key, None) == (item["size_bytes"], item["credited_bytes"]), key)
            require(row == {k: str(v) for k, v in item.items()}, key)
    require(not expected, "missing access")
    for field in (
        "align_precopy_bytes",
        "align_postcopy_bytes",
        "partial_hit_cow_bytes",
        "decode_prefill_gather_scatter_bytes",
    ):
        require(report["state_copy"][field] == 0, field)
    require(report["state_copy"]["all_copy_bytes"] is None, "copies")
    summary = report["summary"]
    for key, value in dict(
        active_metadata_read_bytes=1036 + 100 * (pages - 1),
        active_metadata_write_bytes=60 + 4 * (pages - 1),
        v5_index_read_bytes=744,
        uncredited_read_bytes=292 + 100 * (pages - 1),
        uncredited_write_bytes=60 + 4 * (pages - 1),
        total_metadata_read_bytes=None,
        total_metadata_write_bytes=None,
    ).items():
        require(summary[key] == value, key)
    return report


def audit(root, pool, inputs):
    raw = Path("evals/m2/addressing_sources.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SHA, "receipt")
    reports = {
        name: check_case(root / name, pool / name, inputs / name, h, r, json.loads(raw))
        for name, h, r in (
            ("first", 0, 20),
            ("baseline", 4096, 20),
            ("rate", 4096, 40),
            ("history", 8192, 20),
        )
    }
    reports["rate"]["target_tokens_per_second"] = 20
    require(reports["baseline"] == reports["rate"], "rate invariance")
    for file in ("addressing.json", "accesses.csv"):
        require(
            (root / "baseline" / file).read_bytes() == (root / "repeat" / file).read_bytes(), file
        )
    return {name: item["summary"]["uncredited_read_bytes"] for name, item in reports.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.pool, args.inputs), sort_keys=True))
