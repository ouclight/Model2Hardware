"""F05-I04: inherited credit, mixed directions and per-expert shares."""

from dataclasses import replace
from types import SimpleNamespace as Obj

import pytest

from model2hardware.resource_analysis import Access, AccessPlan, access_metric, metric
from model2hardware.weight_reads import (
    WeightRead,
    add_expert_reads,
    check_coverage,
    register,
    resolve,
)


def amount(n=None):
    return metric(n, "B", "test", "fixture")


@pytest.mark.parametrize(
    "family,owner,size,activation",
    [
        ("kv_b_proj", "q_absorb", 12582912, 24576),
        ("kv_b_proj", "v_expand", 12582912, 98304),
        ("A_log", "a_exp", 384, 0),
        ("conv1d", "product", 589824, 0),
        ("correction_bias", "corrected", 3584, 0),
    ],
)
def test_prior_credit_retained(family, owner, size, activation):
    entry = WeightRead(family, "sid", size)
    old = amount(size + activation)
    assert resolve(owner, entry, old, amount(), None, True) is old
    with pytest.raises(ValueError):
        resolve(owner, entry, amount(size * 2 + activation), amount(), None, True)


def test_incomplete_gate_bias_stays_incomplete():
    old = amount()
    old.status = "incomplete"
    old.known_subtotal = 49152
    entry = WeightRead("dt_bias", "sid", 49152)
    assert resolve("gate_bias", entry, old, amount(), None, True) is old
    with pytest.raises(ValueError):
        resolve("gate_bias", entry, amount(49152), amount(), None, True)


@pytest.mark.parametrize(
    "family,size", [("embedding", 14336), ("shared", 6144 * 7168 * 2), ("attnres_score", 14336)]
)
def test_partial_read_never_changes_unknown_write(family, size):
    write = amount()
    entry = WeightRead(family, "sid", size)
    result = resolve("op", entry, amount(), write, None, False)
    assert result.status == "incomplete" and result.known_subtotal == size
    assert result.value is None and write == amount()
    for prior, w, regional in [
        (amount(1), write, False),
        (amount(), amount(0), False),
        (amount(), write, True),
    ]:
        with pytest.raises(ValueError):
            resolve("op", entry, prior, w, None, regional)


def test_gated_norm_region_only():
    entry = WeightRead("kda_norm", "sid", 256)
    assert resolve("affine", entry, amount(256), amount(0), None, True).value == 256
    for read, write, regional in [(512, 0, True), (256, None, True), (256, 0, False)]:
        with pytest.raises(ValueError):
            resolve("affine", entry, amount(read), amount(write), None, regional)


@pytest.mark.parametrize("head", [True, False])
def test_output_reads_and_stale_access(head):
    norm = "decode.output.final_norm."
    owner = "decode.lm_head.projection" if head else norm + "affine"
    entry = WeightRead("lm_head" if head else "norm", "sid", 2348810240 if head else 14336)
    reads = (
        (Access(norm + "affine.out", 14336), Access(owner + ".weight", None, "weight"))
        if head
        else (
            Access(norm + "weight", None, "weight"),
            Access(norm + "normalize.out", None, "internal"),
        )
    )
    plan = AccessPlan("test", "fixture", reads, ())
    old = access_metric(reads, plan)
    write = amount(327680 if head else 14336)
    result = resolve(owner, entry, old, write, plan, False)
    if head:
        assert result.status == "known" and result.value == 2348824576
    else:
        assert result.known_subtotal == 14336 and result.status == "incomplete"
    with pytest.raises(ValueError):
        resolve(owner, entry, old, write, replace(plan, reads=reads + reads), False)


def test_duplicate_owner_rejected():
    reads = {}
    register(reads, "op", WeightRead("shared", "sid", 8))
    with pytest.raises(ValueError):
        register(reads, "op", WeightRead("shared", "other", 8))


@pytest.fixture
def experts():
    stores = {}
    extras = {}
    for i in range(1, 93):
        root = f"decode.layer.{i:03d}.ffn.selected_experts."
        for role in ("gate", "up", "down"):
            cols = 3072 if role == "down" else 6144
            prefix = root + ("w2" if role == "down" else "w13") + "_weight"
            for suffix, width in ((".storage", 2), ("_scale.storage", 32)):
                stores[prefix + suffix] = Obj(
                    category="weight", capacity=amount(896 * 3584 * cols // width)
                )
            extras[root + role + "_gather"] = {prefix + "_scale.storage"}
    return stores, extras


def test_packed_plus_scale_for_sixteen_experts(experts):
    reads = {}
    add_expert_reads(reads, "decode", *experts)
    assert len(reads) == 276
    assert sum(r.total for r in reads.values()) == 25829572608
    for owner, r in reads.items():
        assert (r.payload, r.scale) == (88080384, 5505024)
        result = resolve(owner, r, amount(), amount(), None, False)
        assert result.known_subtotal == 93585408 and result.status == "incomplete"
        assert r.scale_storage in result.reason


@pytest.mark.parametrize("fault", ["scale", "owner", "ratio", "partition", "prior"])
def test_expert_fault(experts, fault):
    stores, extras = experts
    key = "decode.layer.092.ffn.selected_experts."
    scale = key + "w2_weight_scale.storage"
    reads = {}
    if fault == "scale":
        del stores[scale]
    elif fault == "owner":
        extras[key + "up_gather"] = {scale}
    elif fault == "ratio":
        stores[scale].capacity.value *= 2
    elif fault == "partition":
        stores[scale].capacity.value -= 1
    else:
        reads[key + "down_gather"] = WeightRead("expert", "other", 16, "scale", 1)
    with pytest.raises(ValueError):
        add_expert_reads(reads, "decode", stores, extras)


def test_storage_reconciliation(experts):
    stores, extras = experts
    reads = {}
    add_expert_reads(reads, "decode", stores, extras)
    for i in range(2344):
        key = f"dense{i}"
        reads[key] = WeightRead("conv1d" if i < 347 else "dense", key, 1024)
        stores[key] = Obj(category="weight", capacity=amount(1024))
    check_coverage(reads, stores)
    reads["dense0"] = replace(reads["dense0"], payload=2048)
    with pytest.raises(ValueError):
        check_coverage(reads, stores)
