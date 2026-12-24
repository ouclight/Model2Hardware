"""Validate F07-B against independently checked F07-A inventories using only stdlib."""

import argparse
import json
from pathlib import Path

BASE = "kimi3.decode.baseline.decode."
FAMILIES = {
    "pre_attention",
    "pre_ffn",
    "final_attnres",
    "attention_prefix",
    "residual",
    "block_write",
}
VECTOR = 14336


def layer(index):
    return BASE + f"layer.{index:03d}."


def verify(report, inventory):
    assert report["selected"] is False and report["scope"] == "F07-B"
    for key in ("artifact_sha256", "profile_sha256", "model_commit", "runtime_commit"):
        assert report[key] == inventory[key]
    leaves = {r["node_id"]: r for r in inventory["operators"] if r["module"] in FAMILIES}
    assert len(leaves) == 5218
    norm = next(
        r for r in inventory["operators"] if r["node_id"] == BASE + "output.final_norm.square"
    )
    assert norm["read_status"] == "incomplete" and norm["read_subtotal"] == VECTOR
    assert report["exclusions"] == dict(
        final_norm_existing_read_bytes=VECTOR,
        first_call_score_weights=dict(
            triton_skips_score=True,
            native_source_loads_present=True,
            actual_native_read_bytes=None,
            v6_score_owners=[],
        ),
    )
    calls = report["calls"]
    assert len(calls) == 187
    # Derive the receiving call from each leaf's position in the graph.
    expected = [set() for _ in calls]
    for name, row in leaves.items():
        family = row["module"]
        if family == "final_attnres":
            idx = 186
        else:
            index = int(name.removeprefix(BASE).split(".")[1])
            idx = (
                2 * index
                + {
                    "pre_attention": 0,
                    "block_write": 0,
                    "pre_ffn": 1,
                    "attention_prefix": 1,
                    "residual": 2,
                }[family]
            )
        expected[idx].add(name)
    saved = []
    totals = {
        k: 0
        for k in (
            "block_read",
            "delta_read",
            "prefix_read",
            "block_write",
            "prefix_write",
            "output_write",
            "existing_weight_read_bytes",
        )
    }
    for step, call in enumerate(calls):
        i = step // 2
        module = (
            BASE + "final_attnres"
            if step == 186
            else layer(i) + ("pre_ffn" if step % 2 else "pre_attention")
        )
        assert call["step"] == step and call["module"] == module
        assert call["activation_owner"] == module + ".cast_back"
        members = expected[step]
        assert set(call["members"]) == members and len(call["members"]) == len(members)
        weights = {k for k in members if leaves[k]["read_status"] == "incomplete"}
        assert len(weights) == (1 if step == 0 else 2 if step == 186 else 3)
        assert sorted(weights) == sorted(call["weight_owners"])
        for k in members:
            row = leaves[k]
            assert row["write_status"] == "unknown"
            assert row["read_subtotal"] == (VECTOR if k in weights else None)
            if k not in weights:
                assert row["read_status"] == "unknown"
        assert call["existing_weight_read_bytes"] == len(weights) * VECTOR
        assert call["block_sources"] == saved
        assert call["block_read"] == len(saved) * VECTOR
        reset = step % 24 == 1
        delta = step != 0 and not reset
        update = source = None
        if delta:
            if step % 2:
                source = layer(i) + "attention.o_proj"
                update = layer(i) + "attention_prefix.add"
            else:
                source = layer(i - 1) + ("ffn.down_proj" if step == 2 else "ffn.merge")
                update = layer(i - 1) + "residual.add"
        assert call["delta_source"] == source and call["inplace_update"] == update
        assert call["reset_alias"] == (layer(i) + "attention_prefix.reset" if reset else None)
        backing = (
            BASE + "embedding.lookup"
            if step == 0
            else layer(12 * ((step - 1) // 24)) + "attention.o_proj"
        )
        assert call["prefix_backing"] == backing
        save = step % 24 == 0
        assert call["saved_block"] == (layer(i) + "block_write.copy" if save else None)
        assert call["prefix_read"] == call["output_write"] == VECTOR
        assert call["delta_read"] == call["prefix_write"] == VECTOR * delta
        assert call["block_write"] == VECTOR * save
        if save:
            saved.append(call["saved_block"])
        for k in totals:
            totals[k] += call[k]
    usage = report["usage"]
    assert usage["block_contents"] == [
        dict(slot=j, source=name, start=24 * j, end_exclusive=187) for j, name in enumerate(saved)
    ]
    assert usage["prefix_uses"] == [
        dict(source=BASE + "embedding.lookup", start=0, end_exclusive=1)
    ] + [
        dict(
            source=layer(j * 12) + "attention.o_proj",
            start=24 * j + 1,
            end_exclusive=min(187, 24 * j + 25),
        )
        for j in range(8)
    ]
    assert report["summary"] == dict(
        **totals,
        calls=187,
        members=5218,
        activation_read_bytes=16930816,
        activation_write_bytes=5347328,
        block_buffer_payload_bytes=114688,
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
    )
    assert totals["existing_weight_read_bytes"] == 7999488


def main():
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inventory", type=Path, required=True)
    args = parser.parse_args()
    baseline = (args.directory / "baseline.json").read_bytes()
    assert baseline == (args.directory / "repeat.json").read_bytes()
    reference = json.loads(baseline)
    for case in ("baseline", "first", "rate", "history"):
        report = json.loads((args.directory / f"{case}.json").read_bytes())
        inventory = json.loads((args.inventory / case / "inventory.json").read_bytes())
        verify(report, inventory)
        assert report == dict(reference, artifact_sha256=inventory["artifact_sha256"])
        print(case, "187 calls, 5218 unique leaves OK")


if __name__ == "__main__":
    main()
