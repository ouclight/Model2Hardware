"""Reconcile F07-D with F07-A leaf metrics and F07-B calls using only stdlib."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def verify(report, inventory, attnres):
    assert report["scope"] == "F07-D" and report["selected"] is False
    for key in ("profile_sha256", "artifact_sha256", "model_commit", "runtime_commit"):
        assert report[key] == inventory[key] == attnres[key]
    by_layer = defaultdict(dict)
    for row in inventory["operators"]:
        if row["module"] == "KDA":
            layer, name = row["node_id"].split(".attention.")
            assert name not in by_layer[layer]
            by_layer[layer][name] = row
    indices = [i for i in range(92) if i % 4 != 3]
    assert len(report["layers"]) == len(by_layer) == 69
    for i, layer in zip(indices, report["layers"], strict=True):
        root = f"kimi3.decode.baseline.decode.layer.{i:03d}"
        assert layer["module"] == root + ".attention"
        leaves = by_layer.pop(root)
        assert len(leaves) == 64
        assert layer["input"] == attnres["calls"][2 * i]["activation_owner"]
        post = attnres["calls"][2 * i + 1]
        source = post["delta_source"] or post["prefix_backing"]
        assert layer["output"] == source == root + ".attention.o_proj"
        assert layer["consumer"] == (post["inplace_update"] or post["reset_alias"])
        old = {
            k: [
                v[direction + "_bytes"]
                if v[direction + "_bytes"] is not None
                else v[direction + "_subtotal"]
                for direction in ("read", "write")
            ]
            for k, v in leaves.items()
        }
        assert layer["existing_read_write_subtotals"] == old
        assert sum(r or 0 for r, _ in old.values()) == 894509704
        assert sum(w or 0 for _, w in old.values()) == 6611328
        assert leaves["recurrence.cast_back"]["read_status"] == "known"
        assert leaves["recurrence.cast_back"]["write_status"] == "incomplete"
        assert old["recurrence.cast_back"] == [0, 0]
        assert (
            len(
                {
                    leaves[x]["storage_id"]
                    for x in ("flatten", "recurrence.cast_back", "output_gated")
                }
            )
            == 1
        )
        assert "runtime.copy_to_core" not in leaves
    widths = [12288] * 4 + [128, 96]
    names = ["q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj"]
    assert report["projection"] == dict(
        padding_bytes=0,
        row_bytes=2 * sum(widths),
        slices={
            name: dict(offset_bytes=2 * sum(widths[:i]), size_bytes=2 * widths[i])
            for i, name in enumerate(names)
        },
    )
    # Independently count BF16 elements from the projected dimensions.
    h, d = 96, 128
    x = h * d
    expected = [
        ("in_proj_qkvgfab", "q_proj", 7168, 4 * x + d + h),
        ("f_b_proj", "f_b_proj", d, x),
        ("raw_g", "recurrence.gate_bias", x, 0),
        ("raw_beta", "recurrence.beta_sigmoid", h, 0),
        ("recurrent_tmp", "recurrence.cast_back", 0, x),
        ("copy_to_core", "runtime.copy_to_core", x, x),
        ("o_proj", "o_proj", x, 7168),
    ]
    assert report["additional_per_layer"] == [
        dict(operation=name, owner=owner, read_bytes=2 * r, write_bytes=2 * w)
        for name, owner, r, w in expected
    ]
    assert report["summary"] == dict(
        layers=69,
        operators=4416,
        existing_read_subtotal_bytes=61721169576,
        existing_write_subtotal_bytes=456181632,
        additional_read_bytes=6107328,
        additional_write_bytes=12890304,
        conditional_read_subtotal_bytes=61727276904,
        conditional_write_subtotal_bytes=469071936,
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
    )
    usage = report["usage"]
    assert usage["steps"] == [
        "in_proj_qkvgfab",
        "f_b_proj",
        "allocate_core",
        "conv",
        "recurrence",
        "copy_to_core",
        "gated_norm",
        "o_proj",
    ]
    expected_sets = [
        {"merged"},
        {"merged", "raw_gate"},
        {"merged", "raw_gate", "core"},
        {"merged", "raw_gate", "core", "conv_out"},
        {"merged", "raw_gate", "core", "conv_out", "recurrent_tmp"},
        {"merged", "core", "recurrent_tmp"},
        {"merged", "core", "rstd"},
        {"core", "projected"},
    ]
    sizes = dict(
        merged=98752,
        raw_gate=24576,
        core=24576,
        conv_out=73728,
        recurrent_tmp=24576,
        rstd=384,
        projected=14336,
    )
    intervals = usage["intervals"]
    assert len(intervals) == len(sizes)
    for i, active in enumerate(expected_sets):
        assert {name: size for name, a, b, size in intervals if a <= i < b} == {
            key: sizes[key] for key in active
        }
    peaks = [sum(sizes[k] for k in active) for active in expected_sets]
    assert usage["local"] == dict(max_live_ids=5, first_step=4, peak_bytes=max(peaks))


def main():
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--attnres", type=Path, required=True)
    args = parser.parse_args()
    baseline = (args.directory / "baseline.json").read_bytes()
    assert baseline == (args.directory / "repeat.json").read_bytes()
    reference = json.loads(baseline)
    for case in ("first", "baseline", "rate", "history"):
        report = json.loads((args.directory / f"{case}.json").read_bytes())
        inventory = json.loads((args.inventory / case / "inventory.json").read_bytes())
        attnres = json.loads((args.attnres / f"{case}.json").read_bytes())
        verify(report, inventory, attnres)
        assert report == dict(reference, artifact_sha256=inventory["artifact_sha256"])
        print(case, "69 KDA layers, 4416 leaves, buffer windows OK")


if __name__ == "__main__":
    main()
