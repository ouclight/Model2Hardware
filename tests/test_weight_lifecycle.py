from types import SimpleNamespace as Obj

import pytest

from model2hardware.weight_lifecycle import aggregate, expert_parameter, ordinary_uses, parameter

ROOT = "test"
PHASE = "test.decode"
LAYER = PHASE + ".layer.000"
A = LAYER + ".a"
B = LAYER + ".b"
PARENTS = {ROOT: None, PHASE: ROOT, LAYER: PHASE, A: LAYER, B: LAYER}


def test_shared_capacity_and_distinct_reads():
    rows = [
        parameter("merged", "dense", 24, {A: 8, B: 16}),
        parameter("prior", "conv1d", 4, {B: 4}, 4, 4, [B]),
        parameter("unused", "no_consumer", 6, {}),
    ]
    t = aggregate(rows, PARENTS, ROOT)
    assert t[A]["base_bytes"] == 24
    assert t[B]["base_bytes"] == 28
    assert (
        t[ROOT]
        == t[PHASE]
        == t[LAYER]
        == dict(
            parameters=3,
            base_bytes=34,
            required_read_bytes=28,
            uncredited_capacity_bytes=30,
            uncredited_read_bytes=24,
        )
    )


@pytest.mark.parametrize("parents", [{A: A}, {A: ROOT}, {A: "bad"}])
def test_broken_path(parents):
    with pytest.raises(ValueError):
        aggregate([parameter("weight", "dense", 2, {A: 2})], PARENTS | parents, ROOT)


def test_duplicate_bank():
    row = parameter("weight", "dense", 2, {A: 2})
    with pytest.raises(ValueError):
        aggregate([row, row], PARENTS, ROOT)


@pytest.mark.parametrize("args", [(1, 1, [A]), (2, 1, [A]), (2, 2, [B]), (None, 2, [A])])
def test_reject_stale_credit(args):
    with pytest.raises(ValueError):
        parameter("prior", "conv1d", 2, {A: 2}, *args)


def test_fused_split():
    r = dict(
        family="mla_input",
        tensors=["a.weight", "b.weight"],
        row_offsets=[0, 2],
        shape=[5, 3],
        dtype="BF16",
        payload_bytes=30,
    )
    ts = {key + ".weight": Obj(consumers=[key]) for key in ("a", "b")}
    ops = dict(a="matmul", b="matmul")
    assert ordinary_uses(r, ts, ops) == dict(a=12, b=18)
    with pytest.raises(ValueError):
        ordinary_uses(r | dict(row_offsets=[0, 5]), ts, ops)
    with pytest.raises(ValueError):
        ordinary_uses(r, ts, ops | dict(a="copy"))


def test_embedding_and_head():
    r = dict(
        family="embedding",
        tensors=["embedding.weight"],
        shape=[163840, 7168],
        payload_bytes=2348810240,
    )
    assert ordinary_uses(
        r,
        {"embedding.weight": Obj(consumers=["embedding.lookup"])},
        {"embedding.lookup": "embedding_lookup"},
    ) == {"embedding.lookup": 14336}
    assert ordinary_uses(
        r | dict(family="lm_head", tensors=["projection.weight"]),
        {"projection.weight": Obj(consumers=["projection"])},
        {"projection": "matmul"},
    ) == {"projection": 2348810240}


@pytest.mark.parametrize(
    "bank,part,size,share",
    [
        ("w13", "weight", 9865003008, 88080384),
        ("w13", "weight_scale", 616562688, 5505024),
        ("w2", "weight", 4932501504, 88080384),
        ("w2", "weight_scale", 308281344, 5505024),
    ],
)
def test_selected_experts(bank, part, size, share):
    arg = dict(
        layer=1,
        parameter=bank + "_" + part,
        part=part,
        bank_bytes=size,
        selected_payload_bytes=size // 56,
    )
    r = expert_parameter(PHASE, arg)
    assert r["base_bytes"] == size
    assert r["read_by_owner"] == {
        PHASE + ".layer.001.ffn.selected_experts." + role + "_gather": share
        for role in (("gate", "up") if bank == "w13" else ("down",))
    }
    with pytest.raises(ValueError):
        expert_parameter(PHASE, arg | dict(selected_payload_bytes=size))


def test_repack_overlap_is_load_only():
    from model2hardware.expert_layout import marlin_layout
    from model2hardware.weight_lifecycle import repack_stages

    banks = [
        dict(layer=1, parameter=bank + "_" + row["part"], **row)
        for bank, n, k in [("w13", 6144, 3584), ("w2", 3584, 3072)]
        for row in marlin_layout(n, k, 896, 16)
    ]
    (stage,) = repack_stages(banks)
    assert stage["simultaneous_parameter_bytes"] == 31444697088
    assert stage["post_replace_base_bytes"] == 15722348544
    assert stage["additional_repack_copy_bytes_after_release"] == 0
    for bad in (banks[:-1], banks + banks[:1], [banks[0] | dict(load_shape=[1]), *banks[1:]]):
        with pytest.raises(ValueError):
            repack_stages(bad)
