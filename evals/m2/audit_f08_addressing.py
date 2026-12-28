"""Verify F08-D field ownership against independent F08-A/C exports."""

import argparse
import csv
import json
from pathlib import Path

CASES = {"first": (0, 20), "baseline": (4096, 20), "history": (8192, 20), "rate": (4096, 40)}


def check(inventory: Path, mla: Path, directory: Path, mode: str, name: str) -> str:
    a = json.loads((inventory / "coverage.json").read_bytes())
    c = json.loads((mla / "mla.json").read_bytes())
    d = json.loads((directory / "addressing.json").read_bytes())
    assert d["scope"] == "F08-D" and c["scope"] == "F08-C" and a["scope"] == "F08-A"
    for key in (
        "artifact_sha256",
        "mode",
        "rate",
        "history",
        "model_commit",
        "runtime_commit",
        "formula_version",
        "completeness",
        "semantic_coverage",
    ):
        assert a[key] == c[key] == d[key], key
    assert d["mode"] == mode and (d["history"], d["rate"]) == CASES[name]
    assert d["product_updated"] is False
    fields = d["fields"]
    with (directory / "fields.csv").open(newline="") as stream:
        assert list(csv.DictReader(stream)) == [{k: str(v) for k, v in r.items()} for r in fields]
    assert len(fields) == 224
    charges = {
        (r["side"], r["owner"], r["boundary"], r["field"], r["direction"]): r["credited_bytes"]
        for r in fields
    }
    assert len(charges) == 224
    leaves = {r["node_id"]: r for r in a["operators"]}
    (owner,) = [k for k in leaves if k.endswith(".metadata.addressing")]
    phase = owner.removesuffix(".metadata.addressing")
    op = leaves[owner]
    assert set(op["inputs"]) == {phase + ".metadata." + n + ".out" for n in ("position", "length")}
    assert op["support"] == "unsupported" and op["operator"] == "unexpanded.cache_addressing"
    controls = {k for k, r in leaves.items() if op["output"] in r["inputs"]}
    assert len(controls) == 93
    summary = d["summary"]
    assert summary["owner"] == owner and summary["control_edges"] == 93
    assert (
        summary["product_length_additions"]
        == leaves[phase + ".metadata.length"]["metrics"]["special_operations"]["value"]
        == 1
    )
    for item in ("macs", "flops", "special_operations"):
        assert summary["product_" + item] == op["metrics"][item]["value"] is None
    pages = 2 if name == "history" else 1
    assert d["mla_pages"] == pages and d["request_blocks"] == 3 + pages
    table = 20 if pages == 2 else 16
    for boundary, reads, writes in (
        (
            "prepare_pos_seq_lens",
            dict(idx_mapping=8, query_start_loc=8, num_computed_tokens=4),
            dict(positions=8, seq_lens=4),
        ),
        (
            "gather_block_tables",
            dict(idx_mapping=8, num_blocks=16, block_tables=table),
            dict(input_block_tables=table),
        ),
        (
            "compute_slot_mappings",
            dict(idx_mapping=8, query_start_loc=8, positions=8, block_tables=16),
            dict(slot_mappings=32),
        ),
    ):
        for direction, entries in (("read", reads), ("write", writes)):
            for field, amount in entries.items():
                assert charges.pop(("producer", owner, boundary, field, direction)) == amount
    for direction, amount in (("read", 84 + table), ("write", 44 + table)):
        metric = op["metrics"]["logical_" + direction]
        assert (
            summary["product_" + direction + "_status"]
            == op["status"]["logical_" + direction]
            == "incomplete"
        )
        assert summary["producer_" + direction + "_bytes"] == metric["known_subtotal"] == amount
        assert summary["total_" + direction + "_bytes"] == metric["value"] is None
    cache = {r["node_id"]: r for r in c["nodes"] if r["kind"] == "cache_read"}
    assert len(cache) == 24
    for ctrl in controls:
        if ctrl.endswith(".cache_append"):
            assert (
                charges.pop(("consumer", ctrl, "mla_insert", "slot_mappings", "read"))
                == leaves[ctrl]["metrics"]["logical_read"]["value"]
                == 8
            )
            key = ctrl.removesuffix("append") + "read"
            r = cache.pop(key)
            for field, label in (
                ("input_block_tables", "page_id_bytes"),
                ("seq_lens", "length_bytes"),
            ):
                assert (
                    charges.pop(("consumer", key, "decode_attention_fwd", field, "read"))
                    == r[label]
                )
            assert r["credited_read_bytes"] - r["kv_bytes"] == 4 * pages + 4
        else:
            assert ctrl.endswith(".convolution.window")
            for key, boundary, state in (
                (ctrl, "causal_conv1d_update", 3 * 36864 * 2),
                (
                    ctrl.removesuffix("convolution.window") + "recurrence.state_float",
                    "fused_recurrent_kda_packed_decode",
                    96 * 128 * 128 * 4,
                ),
            ):
                assert (
                    charges.pop(("consumer", key, boundary, "state_indices", "read"))
                    == leaves[key]["metrics"]["logical_read"]["value"] - state
                    == 4
                )
    assert not cache and not charges
    assert summary["consumer_read_bytes"] == (1032 if pages == 2 else 936)
    assert summary["active_read_bytes"] == (1136 if pages == 2 else 1036)
    assert summary["active_write_bytes"] == (64 if pages == 2 else 60)
    assert summary["address_integer_operations"] is None
    receipt = json.loads(Path("evals/m2/addressing_sources.json").read_bytes())
    assert d["source_receipt"] == receipt
    files = {r["path"] for r in receipt["files"]}
    assert len({r["item"] for r in d["excluded"]}) == 10
    for item in d["excluded"]:
        assert item["source"].split(":")[0] in files
        assert item["actual_transfer_bytes"] is None and item["credited"] is False
    return d["artifact_sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inventory", "mla", "addressing"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    results = {}
    for mode in ("fused", "materialized"):
        for name in CASES:
            path = Path(mode) / name
            results[str(path)] = check(
                args.inventory / path, args.mla / path, args.addressing / path, mode, name
            )
        for file in ("addressing.json", "fields.csv"):
            base = args.addressing / mode
            assert (base / "baseline" / file).read_bytes() == (base / "repeat" / file).read_bytes()
    assert len(set(results.values())) == 8
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
