"""Cross-check F07-C using F07-A leaves and F07-B call boundaries, without product imports."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def verify(report, inventory, attnres):
    assert report["scope"] == "F07-C"
    for key in ("profile_sha256", "artifact_sha256", "model_commit", "runtime_commit"):
        assert inventory[key] == report[key] == attnres[key]
    groups = defaultdict(dict)
    for row in inventory["operators"]:
        if row["module"] == "MoE":
            name, leaf = row["node_id"].split(".ffn.")
            groups[name + ".ffn"][leaf] = row
    assert len(groups) == len(report["layers"]) == 92
    weights = read = written = 0
    for i, r in enumerate(report["layers"], 1):
        prefix = r["module"]
        assert prefix.endswith(f".layer.{i:03d}.ffn")
        members = groups.pop(prefix)
        assert len(members) == len(r["members"]) == 59 and set(members) == set(r["members"])
        assert r["input"] == attnres["calls"][2 * i + 1]["activation_owner"]
        call = attnres["calls"][2 * i + 2]
        assert r["output"] == call["delta_source"] == prefix + ".merge"
        assert r["next_attnres"] == call["module"]
        assert call["delta_read"] == 14336
        old = {
            name: x["read_subtotal"]
            for name, x in members.items()
            if x["read_status"] == "incomplete"
        }
        route = {
            name: [x["read_bytes"], x["write_bytes"]]
            for name, x in members.items()
            if x["read_status"] == "known"
        }
        assert old == r["existing_weight_reads"] and len(old) == 10
        assert route == r["existing_router_read_write"] and len(route) == 9
        weights += sum(old.values())
        read += sum(x for x, _ in route.values())
        written += sum(y for _, y in route.values())
    assert report["summary"] == dict(
        layers=92,
        members=5428,
        unsupported=276,
        existing_weight_read_bytes=weights,
        existing_router_read_bytes=read,
        existing_router_write_bytes=written,
        complete_traffic_bytes=None,
        temporary_peak_bytes=None,
    )
    assert (read, written) == (92 * 7168, 92 * 128)
    assert report["workspace"] == dict(
        workspace13_bytes=114688,
        workspace2_bytes=196608,
        simultaneous_payload_bytes=311296,
        workspace13_views=dict(situ=98304, fallback_reduction=7168),
        workspace2_views=dict(gate_up=196608, weighted_down=114688),
        separate_output_bytes=7168,
        lock_bytes_per_sm_per_stream_lane=16,
        actual_reservation_bytes=None,
        temporary_peak_bytes=None,
    )
    # Ordered BF16 vector lengths in one module. Gate logits are FP32.
    pairs = [
        (7168, 896 * 2),
        (7168, 3584),
        (3584, 98304),
        (98304, 49152),
        (49152, 57344),
        (57344, 3584),
        (3584, 3584),
        (3584, 7168),
        (7168, 12288),
        (12288, 6144),
        (6144, 7168),
        (14336, 7168),
    ]
    owners = [
        "router.projection",
        "routed_down_proj",
        "selected_experts.gate_proj",
        "selected_experts.situ.cast_back",
        "selected_experts.down_proj",
        "selected_experts.combine",
        "routed_norm.affine",
        "routed_up_proj",
        "shared.gate_proj",
        "shared.situ.cast_back",
        "shared.down_proj",
        "merge",
    ]
    entries = [
        dict(owner=name, operation=name, read_bytes=x * 2, write_bytes=y * 2)
        for name, (x, y) in zip(owners, pairs, strict=True)
    ]
    for case, alias in zip(report["cases"], (True, False), strict=True):
        if not alias:
            entries.insert(
                6,
                dict(owner=owners[5], operation="finalize_copy", read_bytes=7168, write_bytes=7168),
            )
        assert case["output_alias"] is alias and case["selected"] is False
        assert case["merge_live_payload_bytes"] == 3 * 7168 * 2
        expected_windows = [
            ["gate_up", "workspace2", 0, 2],
            ["situ", "workspace13", 1, 3],
            ["weighted_down", "workspace2", 2, 4],
        ]
        if not alias:
            expected_windows.append(["staged", "workspace13", 3, 5])
        assert case["workspace_uses"] == expected_windows
        branch = {"hidden": 14336}
        for op, expected in zip(case["operations"], entries, strict=True):
            assert {k: v for k, v in op.items() if k not in ("inputs", "output")} == expected
            assert sum(branch[x] for x in op["inputs"]) == op["read_bytes"]
            assert op["output"] not in branch
            branch[op["output"]] = op["write_bytes"]
        assert case["operations"][-1]["inputs"] == ["projected", "shared_output"]
        assert branch["merged"] == 14336 and branch["reduced"] == 7168
        assert ("staged" in branch) != alias
        assert branch["logits"] == 3584
        for name, sid, _, _ in expected_windows:
            assert branch[name] <= report["workspace"][sid + "_bytes"]
        assert case["activation_read_bytes"] == (49647616 if alias else 50307072)
        assert case["activation_write_bytes"] == (47339520 if alias else 47998976)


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
        print(case, "92 MoE layers, 5428 leaves, two finalize cases OK")


if __name__ == "__main__":
    main()
