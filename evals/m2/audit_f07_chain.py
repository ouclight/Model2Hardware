"""Replay the F07-G boundary schedule and independently check additions against v6."""

import argparse
import hashlib
import json
from pathlib import Path

import audit_f07_remaining as partition

P = "kimi3.decode.baseline.decode."
V = 14336


def replay(g, b):
    data = g["handoffs"]
    edges = data["edges"]
    assert data["blocks"] == ["blocks", 1, 374, 114688]
    assert [x["start"] for x in edges] == list(range(374))
    assert len({x["source"] for x in edges}) == 374
    expected = [set() for _ in range(375)]
    samples = {r["module"]: r for r in g["interior_samples"]}
    assert len(samples) == len(g["interior_samples"]) == 186
    prefix = P + "embedding.lookup"
    for j, call in enumerate(b["calls"]):
        incoming, outgoing = edges[2 * j : 2 * j + 2]
        t = 2 * j + 1
        layer = P + f"layer.{j // 2:03d}."
        previous = P + f"layer.{j // 2 - 1:03d}.ffn"
        if j % 2:
            src = layer + "attention.o_proj"
            if call["reset_alias"]:
                prefix = src
        elif j:
            src = previous + (".down_proj" if j == 2 else ".merge")
        else:
            src = prefix
        assert prefix == call["prefix_backing"]
        assert incoming["source"] == src and incoming["entry_reads"] == 1
        assert incoming["consumer"] == outgoing["source"] == call["activation_owner"]
        expected[t - 1].add(src)
        expected[t].update([src, prefix, call["activation_owner"]])
        expected[t + 1].add(call["activation_owner"])
        if j == 186:
            assert (
                outgoing["consumer"] == "runtime.hidden_selection" and outgoing["entry_reads"] == 1
            )
            continue
        expected[t + 1].add(prefix)
        module = layer + ("ffn" if j % 2 else "attention")
        assert outgoing["consumer"] == module
        sample = samples[module]
        assert sample["prefix"] == prefix
        group = (
            ("dense" if j == 1 else "MoE")
            if j % 2
            else ("MLA" if j // 2 in {*range(3, 92, 4), 92} else "KDA")
        )
        assert sample["group"] == group
        assert outgoing["entry_reads"] == {"dense": 1, "MoE": 3, "MLA": 2, "KDA": 1}[group]
    for step, live in enumerate(expected):
        actual = {x["source"] for x in edges if x["start"] <= step < x["end_exclusive"]}
        assert actual == live
    assert max(map(len, expected)) == 3
    assert data["boundary_peak"] == dict(max_live_ids=4, first_step=2, peak_bytes=157696)


def verify(g, reports, old):
    a, b, c, d, e, f = reports
    assert g["scope"] == "F07-G" and g["selected"] is False
    for field in ("artifact_sha256", "model_commit", "runtime_commit", "profile_sha256"):
        assert g[field] == a[field]
    assert len(g["sources"]) == 3
    for r in g["sources"]:
        path = Path("sources/runtimes/vllm") / a["runtime_commit"] / r["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
    replay(g, b)
    splits = {0: 1, 4096: 8, 8192: 16}[a["history_tokens"]]
    sizes = dict(dense=202752, KDA=246208, MoE=311296, MLA=233664 + 196992 * splits)
    for sample in g["interior_samples"]:
        assert sizes[sample["group"]] == sample["local_bytes"] == sample["co_live_bytes"] - 129024
    assert g["summary"] == dict(
        handoffs=374,
        unsupported=349,
        existing_v6_subtotals=old,
        largest_sample_bytes=max(sizes.values()) + 129024,
        complete_activation_bytes=None,
        temporary_peak_bytes=None,
        physical_traffic_bytes=None,
    )
    assert len(g["cases"]) == 2
    for case, temp in zip(g["cases"], [False, True], strict=True):
        assert case["selected"] is False and case["materialized_sigmoid"] is temp
        mapping = {P + "embedding.lookup": [0, V], "runtime.hidden_selection": [V, V]}
        for call in b["calls"]:
            delta = int(call["delta_source"] is not None)
            mapping[call["activation_owner"]] = [
                (1 + delta + len(call["block_sources"])) * V,
                (1 + delta + int(call["saved_block"] is not None)) * V,
            ]
        mapping.update({P + k: v for k, v in f["case"]["dense"].items()})
        for group, ops in [
            (c, c["cases"][0]["operations"]),
            (d, d["additional_per_layer"]),
            (e, e["cases"][2 + int(temp)]["operations"]),
        ]:
            for layer in group["layers"]:
                for op in ops:
                    owner = layer["module"] + "." + op["owner"]
                    assert owner not in mapping
                    mapping[owner] = [op["read_bytes"], op["write_bytes"]]
        rows = {r["node_id"]: r for r in a["operators"]}
        runtime = {layer["module"] + ".runtime.copy_to_core" for layer in d["layers"]}
        assert mapping.keys() - rows.keys() == runtime | {"runtime.hidden_selection"}
        for name in rows.keys() & mapping.keys():
            for amount, direction in zip(mapping[name], ("read", "write"), strict=True):
                if amount:
                    assert rows[name][direction + "_status"] in ("unknown", "incomplete")
        # Match each crossing vector to a producer and its first consuming event(s).
        for edge in g["handoffs"]["edges"]:
            assert mapping[edge["source"]][1] >= V
            target = edge["consumer"]
            if target.endswith(".attention"):
                inputs = ["q_a_proj", "g_proj"] if target + ".g_proj" in mapping else ["q_proj"]
            elif target.endswith(".ffn"):
                inputs = (
                    ["router.projection", "routed_down_proj", "shared.gate_proj"]
                    if target + ".merge" in mapping
                    else ["gate_proj"]
                )
            else:
                assert mapping[target][0] >= V
                continue
            assert len(inputs) == edge["entry_reads"]
            assert all(mapping[target + "." + name][0] == V for name in inputs)
        assert mapping == case["owners"]
        assert len(mapping) == 1947 + 24 * int(temp)
        for k, total in enumerate([75546816, 68431040]):
            direction = ("read", "write")[k]
            assert (
                case["additional_" + direction + "_bytes"]
                == sum(v[k] for v in mapping.values())
                == total + int(temp) * 589824
            )


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    target = root / "chain/verified"
    for scene, history in (("first", 0), ("baseline", 4096), ("rate", 4096), ("history", 8192)):
        reports = partition.load(root, scene)
        partition.verify(reports, history)
        raw = (args.inputs / scene / "kimi3_decode.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == reports[0]["artifact_sha256"]
        old = {
            r["name"][8:]: r["metric"]["known_subtotal"]
            for r in json.loads(raw)["analysis"]["metrics"]
            if r["node_id"] == P.removesuffix(".decode.") and r["name"].startswith("logical_")
        }
        assert set(old) == {"read", "write"}
        g = json.loads((target / (scene + ".json")).read_bytes())
        assert g["input_sha256"] == [
            hashlib.sha256(
                (json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
            ).hexdigest()
            for x in reports
        ]
        verify(g, reports, old)
        print(scene, "374 handoffs, 186 interior samples, 2 cases")
    assert (target / "baseline.json").read_bytes() == (target / "repeat.json").read_bytes()
    baseline, rate = [
        json.loads((target / (name + ".json")).read_bytes()) for name in ("baseline", "rate")
    ]
    for key in ("input_sha256", "artifact_sha256"):
        assert baseline.pop(key) != rate.pop(key)
    assert baseline == rate


if __name__ == "__main__":
    main()
