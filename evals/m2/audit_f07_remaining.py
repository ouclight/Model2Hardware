"""Independent F07-A through F partition and remaining-boundary reconciliation."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def load(root, scene):
    paths = [
        root / "inventory/verified" / scene / "inventory.json",
        *(
            root / base / f"{scene}.json"
            for base in (
                "attnres/final",
                "moe/final",
                "kda/final",
                "mla/verified",
                "remaining/verified",
            )
        ),
    ]
    return [json.loads(p.read_bytes()) for p in paths]


def verify(reports, history):
    a, b, c, d, e, f = reports
    for report, suffix in zip(reports, "ABCDEF", strict=True):
        assert report["scope"] == "F07-" + suffix
        for key in ("artifact_sha256", "model_commit", "runtime_commit", "profile_sha256"):
            assert report[key] == a[key]
    assert a["history_tokens"] == f["history_tokens"] == history
    rows = {r["node_id"]: r for r in a["operators"]}
    assert len(rows) == len(a["operators"]) == 16195
    calls = b["calls"]
    groups = [[n for call in calls for n in call["members"]]]
    for audit in (c, d, e):
        field = "members" if audit is c else "existing_read_write_subtotals"
        groups.append(
            [layer["module"] + "." + n for layer in audit["layers"] for n in layer[field]]
        )
    leaves = f["leaves"]
    prefix = "kimi3.decode.baseline.decode."
    groups.append([prefix + n for n in leaves])
    assert Counter(n for group in groups for n in group) == Counter(rows.keys())
    families = [
        {
            "pre_ffn",
            "pre_attention",
            "attention_prefix",
            "residual",
            "final_attnres",
            "block_write",
        },
        {"MoE"},
        {"KDA"},
        {"MLA"},
        {"dense", "metadata", "embedding", "output", "lm_head", "logits_processing", "sampling"},
    ]
    for group, expected in zip(groups, families, strict=True):
        assert {rows[n]["module"] for n in group} == expected
    assert len({r["path"] for r in f["sources"]}) == len(f["sources"]) == 11
    for source in f["sources"]:
        name = Path(source["path"])
        assert not name.is_absolute() and ".." not in name.parts
        raw = (Path("sources/runtimes/vllm") / a["runtime_commit"] / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == source["sha256"]
        assert source["lines"] and all(
            1 <= i <= j <= len(raw.splitlines()) for i, j in source["lines"]
        )
    assert [len(g) for g in groups] == [5218, 5428, 4416, 1104, 29]
    assert [sum(rows[n]["support"] == "unsupported" for n in g) for g in groups] == [
        0,
        276,
        0,
        72,
        1,
    ]
    for name, row in leaves.items():
        assert row == rows[prefix + name]
    assert calls[0]["prefix_backing"] == prefix + "embedding.lookup"
    assert calls[1]["activation_owner"] == prefix + "layer.000.pre_ffn.cast_back"
    assert calls[2]["delta_source"] == prefix + "layer.000.ffn.down_proj"
    assert calls[-1]["activation_owner"] == prefix + "final_attnres.cast_back"
    pages = (history + 5760) // 5760
    address = leaves["metadata.addressing"]
    assert address["support"] == "unsupported"
    assert (address["read_subtotal"], address["write_subtotal"]) == (96 + 4 * pages, 56 + 4 * pages)
    assert (
        leaves["lm_head.projection"]["storage_id"]
        == leaves["logits_processing.unexpanded"]["storage_id"]
    )
    case = f["case"]
    assert case["selected"] is False
    assert case["direct_embedding"] == {"input_ids.long": [4, 8], "embedding.lookup": [8, 14336]}
    assert case["dense_views"] == dict(gate=[0, 67584], up=[67584, 135168])
    assert case["dense"] == {
        "layer.000.ffn.gate_proj": [14336, 135168],
        "layer.000.ffn.situ.cast_back": [135168, 67584],
        "layer.000.ffn.down_proj": [67584, 14336],
    }
    assert case["dense_usage"]["peak_bytes"] == 202752
    assert case["output_usage"]["peak_bytes"] == 342016
    assert case["hidden_selection"] == {"hidden_states[logits_indices]": [14344, 14336]}
    assert case["combine_common"] == {"indices_and_lengths": [28, 8]}
    assert case["previous_token_if_generated"] == ([8, 4] if history else None)
    assert case["sampler_gathers"] == dict(positions=[16, 8], input_ids=[12, 4])
    assert case["gumbel_source_fields"] == dict(
        expanded_idx_mapping=8, temperature=4, seed=8, position=8
    )
    assert f["summary"] == dict(
        operators=29,
        unsupported=1,
        physical_traffic_bytes=None,
        temporary_peak_bytes=None,
        existing_read_subtotal_bytes=96
        + 4 * pages
        + 14336 * 3
        + 484442112 * 3
        + 2348824576
        + 328328,
        existing_write_subtotal_bytes=56 + 4 * pages + 14336 + 327680 + 1928,
        dense_additional_read_bytes=217088,
        dense_additional_write_bytes=217088,
    )


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    for scene, history in (("first", 0), ("baseline", 4096), ("rate", 4096), ("history", 8192)):
        verify(load(root, scene), history)
        print(scene, "16195 unique operators, 349 unsupported")
    target = root / "remaining/verified"
    raw = (target / "baseline.json").read_bytes()
    assert raw == (target / "repeat.json").read_bytes()
    base, rate = json.loads(raw), json.loads((target / "rate.json").read_bytes())
    assert base.pop("artifact_sha256") != rate.pop("artifact_sha256") and base == rate


if __name__ == "__main__":
    main()
