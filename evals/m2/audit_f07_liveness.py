"""Cross-check F07-A against raw I04 files using per-step sets, without product imports."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

CASES = {
    "first": (0, 20, 1, 295488),
    "baseline": (4096, 20, 8, 1674432),
    "rate": (4096, 40, 8, 1674432),
    "history": (8192, 20, 16, 3250368),
}


def verify(path, directory, case):
    history, rate, splits, payload = CASES[case]
    report = json.loads((directory / "inventory.json").read_bytes())
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == report["artifact_sha256"]
    data = json.loads(path.read_bytes())
    scenario = data["scenario"]
    assert data["analysis"]["formula_version"] == "m2-resource-14-addressing-consumer"
    assert report["scope"] == "F07-A"
    assert report["history_tokens"] == scenario["history_tokens"] == history
    assert report["target_tokens_per_second"] == scenario["target_tokens_per_second"] == rate
    assert (
        report["profile_sha256"]
        == scenario["formats_and_conditions"]["runtime_profile_sha256"]["value"]
    )
    assert report["model_commit"] == "c7945ea0e737dcaddd22c68ddb7639b1407c081c"
    assert report["runtime_commit"] == "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
    assert report["sources"] == [
        json.loads(Path(__file__).with_name(name).read_bytes())
        for name in ("mla_sources.json", "mla_memory_sources.json")
    ]
    ir = data["ir"]
    ops = [n for n in ir["nodes"] if n["kind"] == "operator"]
    index = {n["id"]: i for i, n in enumerate(ops)}
    metrics = {(m["node_id"], m["name"]): m["metric"] for m in data["analysis"]["metrics"]}
    category = {s["id"]: s["category"] for s in ir["storages"]}
    assert "workspace" not in category.values()
    refs = Counter(t["storage_id"] for t in ir["tensors"])
    tensors = {t["producer"]: t for t in ir["tensors"] if t["producer"]}
    assert len(tensors) == len(ops) == 16195
    live = [set() for _ in ops]
    groups = defaultdict(Counter)
    aliases = Counter()
    pv = 0
    with (directory / "operators.csv").open(newline="", encoding="utf-8") as stream:
        rows = zip(ops, report["operators"], csv.DictReader(stream), strict=True)
        for i, (op, row, flat) in enumerate(rows):
            key = op["id"]
            tensor = tensors[key]
            sid = tensor["storage_id"]
            parts = key.split(".")
            module = parts[4]
            if module == "layer":
                layer = int(parts[5])
                module = parts[6]
                if module == "attention":
                    module = "MLA" if layer % 4 == 3 or layer == 92 else "KDA"
                elif module == "ffn":
                    module = "dense" if layer == 0 else "MoE"
            group = groups[module]
            group.update(["operators", op["support"]])
            users = tensor["consumers"]
            dtype = tensor["storage_dtype"]["value"]
            end = None
            if category[sid] == "activation":
                assert tensor["stored_shape"]["value"] is None
                group["activations"] += 1
                if dtype is None:
                    group["unknown_dtype"] += 1
                aliases[sid] += 1
                end = max((index[u] for u in users), default=len(ops) - 1) + 1
                for step in range(i, end):
                    live[step].add(sid)
            expected = dict(
                step=i,
                node_id=key,
                module=module,
                operator=op["operator"],
                support=op["support"],
                tensor_id=tensor["id"],
                storage_id=sid,
                category=category[sid],
                references=refs[sid],
                storage_dtype=dtype,
                consumers=len(users),
                end_exclusive=end,
            )
            for direction in ("read", "write"):
                metric = metrics[key, "logical_" + direction]
                assert metric["unit"] == "B"
                group[direction + "_" + metric["status"]] += 1
                for suffix, field in (
                    ("status", "status"),
                    ("bytes", "value"),
                    ("subtotal", "known_subtotal"),
                ):
                    expected[direction + "_" + suffix] = metric[field]
            assert row == expected, key
            assert flat == {k: "" if v is None else str(v) for k, v in expected.items()}, key
            if module == "MLA" and key.endswith(".attention.pv"):
                assert row["write_status"] == "known" and row["write_bytes"] == 98496
                pv += 1
    assert pv == 24
    counts = list(map(len, live))
    assert max(counts) == 18 and counts.index(18) == 14858
    assert len(aliases) == 15175 and aliases.total() == 15985
    assert report["summary"] == dict(
        operators=len(ops),
        activation_tensors=aliases.total(),
        activation_storages=len(aliases),
        alias_multiplicity=dict(Counter(map(str, aliases.values()))),
        workspace_records=0,
        logical_order=dict(first_step=counts.index(18), max_live_ids=max(counts), peak_bytes=None),
        modules=dict(groups),
        total_temporary_peak_bytes=None,
        total_activation_read_bytes=None,
        total_activation_write_bytes=None,
    )
    w = report["workspace_example"]
    assert w["selected"] is False and w["actual_workspace_reservation_bytes"] is None
    assert w["metadata_max_seq_len"] == history + 1 and w["minimum_sms"] == max(1, splits // 2)
    assert w["intervals"] == [["output", 0, 6], ["lse", 1, 6], ["logits", 2, 5]]
    assert w["three_buffers"] == dict(first_step=2, max_live_ids=3, peak_bytes=payload)
    assert w["zeros_payload_bytes"] == w["pv_write_already_counted_bytes"] == 98496
    logits = payload - 98496
    assert w["call"] == dict(
        head_groups=6,
        logits_B=logits,
        lse_write_B=192,
        manager_aligned_request_B=(logits + 255) // 256 * 256,
        mid_read_B=logits,
        mid_write_B=logits,
        nonempty_splits=splits,
        output_write_B=98304,
        split_width=(history + splits) // splits,
        splits=splits,
    )
    print(case, len(ops), ops[counts.index(18)]["id"], payload)


def main():
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    for case in CASES:
        verify(args.inputs / case / "kimi3_decode.json", args.directory / case, case)
    for name in ("inventory.json", "operators.csv"):
        baseline = (args.directory / "baseline" / name).read_bytes()
        assert baseline == (args.directory / "repeat" / name).read_bytes()
        if name.endswith(".csv"):
            assert baseline == (args.directory / "rate" / name).read_bytes()
    print("F07-A OK")


if __name__ == "__main__":
    main()
