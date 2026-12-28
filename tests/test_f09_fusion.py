"""Independent schedule, ownership and rejection examples for F09-M."""

from collections import Counter

import pytest

from evals.m2.audit_f09_fusion import (
    ACCESS,
    PHASE,
    UNKNOWN,
    WEIGHT,
    check_leaf,
    check_situ,
    manifest,
)
from tests.test_f09_remaining import metric


def test_schedule():
    leaves, users, regions = manifest()
    attn = regions[:187]
    assert Counter(x["family"] for x in regions) == {
        "attnres": 187,
        "dense": 1,
        "shared": 92,
        "selected_experts": 92,
    }
    assert len(leaves) == 7438
    assert sum(c["blocks"] for c in attn) == 816
    assert sum(c["delta"] is not None for c in attn) == 178
    assert sum(x["weight_B"] for x in leaves.values()) == 558 * 14336
    assert sum(x["read_B"] for x in attn) == 16930816
    assert sum(x["write_B"] for x in attn) == 5347328
    assert sum(x["write_B"] for x in regions[187:]) == (33792 + 92 * (6144 + 16 * 3072)) * 2
    assert attn[0]["backing"] == PHASE + ".embedding.lookup.out"
    for j in range(8):
        step = 24 * j
        base = f"{PHASE}.layer.{12 * j:03d}."
        pre, ffn = attn[step : step + 2]
        assert pre["save_slot"] == pre["blocks"] == j
        assert ffn["reset"] and ffn["delta"] is None and ffn["blocks"] == j + 1
        assert ffn["backing"] == base + "attention.o_proj.out"
        assert ffn["write_B"] == 14336
        tid = base + "block_write.copy.out"
        assert users[tid] == {
            c["owner"].removesuffix("cast_back") + "sources" for c in attn[step + 1 :]
        }
    assert attn[-1]["delta"] == PHASE + ".layer.092.ffn.merge.out"
    assert attn[-1]["read_B"] == 143360 and attn[-1]["write_B"] == 28672
    assert leaves[PHASE + ".layer.092.residual.add"]["owner"] == attn[-1]["owner"]
    assert leaves[PHASE + ".layer.001.attention_prefix.add"]["operator"] == "add"


def traffic(n, ref):
    return dict(metric(n), formula_ref=ref)


@pytest.mark.parametrize("change", ["alias", "second_write", "stride", "consumer", "down_read"])
def test_merged_rows(change):
    b = "test."
    region = dict(family="selected_experts", output_B=98304)
    ts = {
        b + part + "_proj.out": dict(
            storage_dtype=dict(value="BF16"),
            stored_shape=dict(value=[16, 3072]),
            consumers=[b + "situ." + part + "_float"],
        )
        for part in ("gate", "up")
    }
    aliases = {b + "gate_up_proj.out.storage": set(ts)}
    metrics = {
        (b + "gate_proj", "logical_write"): metric(196608),
        (b + "up_proj", "logical_write"): metric(None),
        (b + "down_proj", "logical_read"): metric(98304),
    }
    check_situ(b, region, ts, aliases, metrics)
    if change == "alias":
        aliases[b + "gate_up_proj.out.storage"].add("extra")
    if change == "second_write":
        metrics[b + "up_proj", "logical_write"] = metric(98304)
    if change == "stride":
        ts[b + "gate_proj.out"]["stored_shape"]["value"] = [1, 49152]
    if change == "consumer":
        ts[b + "up_proj.out"]["consumers"].append("other")
    if change == "down_read":
        metrics[b + "down_proj", "logical_read"] = metric(196608)
    with pytest.raises(ValueError):
        check_situ(b, region, ts, aliases, metrics)


@pytest.mark.parametrize(
    "name,change",
    [
        ("sources", "extra_read"),
        ("sources", "lost_block"),
        ("mix", "external_user"),
        ("score_product", "weight"),
        ("softmax.divide", "materialize"),
        ("cast_back", "write"),
        ("output_norm.affine", "wrong_owner"),
        ("cast_back", "shape"),
    ],
)
def test_attn_boundary(name, change):
    leaves, users, regions = manifest()
    key = PHASE + ".layer.012.pre_attention." + name
    tid = key + ".out"
    spec = leaves[key]
    args = set(spec["args"])
    t = dict(
        id=tid,
        producer=key,
        shape=dict(value=list(spec["shape"])),
        consumers=list(users[tid]),
        storage_dtype=dict(value=None),
        stored_shape=dict(value=None),
    )
    out = name == "cast_back"
    read = 43008 if out else 14336 if name in ("score_product", "output_norm.affine") else None
    metrics = {
        (key, "logical_read"): traffic(read, ACCESS if out else WEIGHT if read else UNKNOWN),
        (key, "logical_write"): traffic(43008 if out else None, ACCESS if out else UNKNOWN),
    }

    def run():
        check_leaf(key, spec, t, users, args, spec["operator"], metrics, regions[24])

    run()
    if change == "extra_read":
        metrics[key, "logical_read"] = traffic(14336, ACCESS)
    if change == "lost_block":
        args.remove(PHASE + ".layer.000.block_write.copy.out")
    if change == "external_user":
        t["consumers"].append("other")
    if change == "weight":
        metrics[key, "logical_read"] = traffic(None, UNKNOWN)
    if change == "materialize":
        t["storage_dtype"]["value"] = "FP32"
    if change == "write":
        metrics[key, "logical_write"] = traffic(28672, ACCESS)
    if change == "wrong_owner":
        metrics[key, "logical_read"]["formula_ref"] = ACCESS
    if change == "shape":
        t["shape"]["value"][-1] = 3584
    with pytest.raises(ValueError):
        run()
