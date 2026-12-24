"""Cross-check F07-E with F07-A and F07-B, without importing product code."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def verify_cases(cases, mid_bytes):
    # Independent activation vector lengths, excluding existing UK/UV and KV traffic.
    for case, (split, temp) in zip(
        cases, [(False, False), (False, True), (True, False), (True, True)], strict=True
    ):
        assert case["selected"] is False
        usage = case["ordered_usage"]
        if split:
            assert usage is None
        else:
            assert usage["first_payload_peak_step"] == 7
            assert usage["local"] == dict(
                max_live_ids=6, first_step=5, peak_bytes=262464 + mid_bytes
            )
            live = [
                {name: size for name, start, end, size in usage["intervals"] if start <= j < end}
                for j in range(13)
            ]
            assert live[7] == dict(
                qkv_gate=28800,
                attn_out=24576,
                query=110592,
                latent_out=98304,
                lse=192,
                mid=mid_bytes,
            )
            assert live[10] == dict(
                qkv_gate=28800, attn_out=24576, **({"sigmoid": 24576} if temp else {"gated": 24576})
            )
            assert live[12] == dict(gated=24576, output=14336)
            assert max(sum(x.values()) for x in live) == usage["local"]["peak_bytes"]
        assert case["split_gate_projection"] is split
        assert case["materialized_sigmoid"] is temp
        assert case["projection_views"] == {
            "q_a_proj": ["qkv", 0, 3072],
            "kv_latent": ["qkv", 3072, 1024],
            "kv_shared": ["qkv", 4096, 128],
            "g_proj": ["gate", 0, 24576] if split else ["qkv", 4224, 24576],
        }
        rows = {r["owner"]: (r["read_bytes"], r["write_bytes"]) for r in case["operations"]}
        assert len(rows) == len(case["operations"])
        expected = {
            "q_a_proj": (7168, 2112 if split else 14400),
            "q_norm.affine": (1536, 1536),
            "kv_norm.affine": (512, 512),
            "q_b_proj": (1536, 18432),
            "gate_mul": (24576, 12288),
            "o_proj": (12288, 7168),
        }
        if split:
            expected["g_proj"] = (7168, 12288)
        if temp:
            expected["output_sigmoid"] = (12288, 12288)
        assert rows == {name: (2 * x, 2 * y) for name, (x, y) in expected.items()}
        assert case["read_per_layer"] == 95232 + 14336 * split + 24576 * temp
        assert case["write_per_layer"] == 108672 + 24576 * temp
        for i, key in enumerate(("read", "write")):
            assert case["additional_" + key + "_bytes"] == 24 * sum(row[i] for row in rows.values())


def verify(report, inventory, attnres):
    assert report["scope"] == "F07-E"
    for key in ("profile_sha256", "artifact_sha256", "model_commit", "runtime_commit"):
        assert report[key] == inventory[key] == attnres[key]
    tokens = inventory["history_tokens"] + 1
    groups = defaultdict(dict)
    for row in inventory["operators"]:
        if row["module"] == "MLA":
            layer, name = row["node_id"].split(".attention.")
            assert name not in groups[layer]
            groups[layer][name] = row
    assert len(groups) == len(report["layers"]) == 24
    old_read = old_write = unsupported = 0
    for i, layer in zip([*range(3, 92, 4), 92], report["layers"], strict=True):
        root = f"kimi3.decode.baseline.decode.layer.{i:03d}"
        assert layer["module"] == root + ".attention"
        leaves = groups.pop(root)
        assert len(leaves) == 46
        unsupported += sum(r["support"] == "unsupported" for r in leaves.values())
        assert layer["input"] == attnres["calls"][2 * i]["activation_owner"]
        post = attnres["calls"][2 * i + 1]
        assert layer["output"] == post["delta_source"] == root + ".attention.o_proj"
        assert layer["consumer"] == post["inplace_update"] and post["delta_read"] == 14336
        old = {
            k: [
                v[direction + "_bytes"]
                if v[direction + "_status"] == "known"
                else v[direction + "_subtotal"]
                for direction in ("read", "write")
            ]
            for k, v in leaves.items()
        }
        assert layer["existing_read_write_subtotals"] == old
        assert old["q_absorb"] == [96 * 128 * (512 + 1) * 2, 98304]
        assert old["v_expand"] == [96 * 512 * (128 + 1) * 2, 24576]
        assert old["q_concat"] == [96 * 576 * 2] * 2
        assert old["kv_concat"] == [1152, 0] and old["latent_kv_write"] == [0, 1152]
        assert old["cache_append"] == [8, 0]
        assert old["cache_read"] == [1152 * tokens + 4 * ((tokens + 5759) // 5760 + 1), 0]
        assert leaves["cache_read"]["read_status"] == "incomplete"
        assert old["pv"] == [0, 98496]
        old_read += sum(r or 0 for r, _ in old.values())
        old_write += sum(w or 0 for _, w in old.values())
    assert unsupported == 72
    assert report["summary"] == dict(
        layers=24,
        operators=1104,
        unsupported=unsupported,
        rope_applied=False,
        shared_width=64,
        existing_read_subtotal_bytes=old_read,
        existing_write_subtotal_bytes=old_write,
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
    )
    verify_cases(report["cases"], inventory["workspace_example"]["call"]["logits_B"])
    example = inventory["workspace_example"]
    call = example["call"]
    assert report["scratch"] == dict(
        selected=False,
        visible_tokens=tokens,
        minimum_sms=example["minimum_sms"],
        splits=call["splits"],
        nonempty_splits=call["nonempty_splits"],
        mid_read_bytes=call["mid_read_B"],
        mid_write_bytes=call["mid_write_B"],
        request_aligned_bytes=call["manager_aligned_request_B"],
        three_buffer_payload_bytes=example["three_buffers"]["peak_bytes"],
        initialization_payload_bytes=example["zeros_payload_bytes"],
        initialization_traffic_bytes=None,
        actual_reservation_bytes=None,
        buffers=[
            ["query", 0, 2, 110592],
            ["attn_out", 0, 4, 24576],
            ["latent_out", 0, 4, 98304],
            ["lse", 0, 3, 192],
            ["mid", 1, 3, call["logits_B"]],
        ],
    )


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
        assert report["sources"] == reference["sources"]
        for case_row, ref in zip(report["cases"], reference["cases"], strict=True):
            assert case_row == dict(ref, ordered_usage=case_row["ordered_usage"])
        if case == "rate":
            assert report == dict(reference, artifact_sha256=inventory["artifact_sha256"])
        print(case, "24 MLA layers, 1104 leaves, four projection and gate cases OK")


if __name__ == "__main__":
    main()
