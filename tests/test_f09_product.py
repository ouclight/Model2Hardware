"""F09 v9 only. Keep v8 incomplete storage and byte ownership separate from arithmetic."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest
from test_f08_mla_identity import sample

from model2hardware.address_counts import address_counts, resolve_addresses
from model2hardware.mla_identity import apply_mla_identities
from model2hardware.resource_rules import OperatorSpec
from model2hardware.runtime_profile import AddressProfile, load_runtime_baseline


def profile(mode):
    return load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_address_{mode}.json"))


def graph(history, mode):
    args = sample(history)
    phase, cache, _, nodes, tensors, specs, _ = args
    args[1] = replace(cache, profile=profile(mode))
    apply_mla_identities(*args)
    for key, node in nodes.items():
        node.id = key
    for root in cache.roots:
        key = root + ".cache_read"
        before = root + ".cache_append"
        specs[key] = OperatorSpec((before + ".out",), key + ".out")
        for src, users in [(before, [key]), (key, [root + ".qk", root + ".latent_values"])]:
            tensors[src + ".out"] = Obj(
                id=src + ".out",
                producer=src,
                consumers=users,
                shape=Obj(value=[1, history + 1, 576]),
                storage_dtype=Obj(value=None),
            )
    meta = phase + ".metadata."
    for k in ("length", "position", "addressing"):
        tensors[meta + k + ".out"] = Obj(shape=Obj(value=[1]))
    nodes[meta + "length"] = Obj(operator="add_scalar", support="represented")
    nodes[meta + "position"] = Obj(operator="identity", support="represented")
    specs[meta + "length"] = OperatorSpec(
        (meta + "history.out",), meta + "length.out", integer=True
    )
    specs[meta + "addressing"] = OperatorSpec(
        (meta + "position.out", meta + "length.out"), meta + "addressing.out"
    )
    return phase, args[1], nodes, tensors, specs


@pytest.mark.parametrize("mode", ["fused", "materialized"])
@pytest.mark.parametrize(
    ("history", "events"), [(0, 6), (4096, 24582), (5759, 34560), (5760, 34566), (8192, 49158)]
)
def test_v9_selected(mode, history, events):
    args = graph(history, mode)
    rows = resolve_addresses(*args)
    assert len(rows) == 25
    assert all(n.support == "represented" for n in args[2].values())
    for key, r in rows.items():
        assert r.macs == r.flops == 0
        assert r.special == (16 if key.endswith(".addressing") else events)
        assert args[2][key].unsupported_reason is None


@pytest.mark.parametrize(
    "fault", ["legacy", "length", "shape", "precision", "consumer", "coverage", "swapped"]
)
def test_fail_before_replacement(fault):
    phase, cache, nodes, tensors, specs = graph(4096, "fused")
    key = "layer23.cache_read.out"
    if fault == "legacy":
        cache = replace(cache, profile=sample(4096)[1].profile)
    elif fault == "length":
        nodes["phase.metadata.length"].operator = "identity"
    elif fault == "shape":
        tensors[key].shape.value[1] -= 1
    elif fault == "precision":
        tensors[key].storage_dtype.value = "FP8"
    elif fault == "consumer":
        tensors[key].consumers.pop()
    elif fault == "coverage":
        nodes["extra"] = Obj(id="extra", support="unsupported")
    else:
        owner = "phase.metadata.addressing"
        specs[owner] = replace(specs[owner], inputs=specs[owner].inputs[::-1])
    with pytest.raises(ValueError):
        resolve_addresses(phase, cache, nodes, tensors, specs)
    assert nodes["phase.metadata.addressing"].support == "unsupported"


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_invalid_history(bad):
    with pytest.raises(ValueError):
        address_counts(bad)


def test_profile_is_pinned():
    fused = profile("fused")
    assert isinstance(fused.activation, AddressProfile)
    with pytest.raises(ValueError):
        replace(fused, sha256=profile("materialized").sha256).validate()
    with pytest.raises(ValueError):
        replace(
            fused, settings=tuple(x for x in fused.settings if x[0] != "address_count_case")
        ).validate()
