"""Independent F06-A scope and boundary checks."""

from types import SimpleNamespace as Obj

import pytest

from model2hardware.cache_state import state_row, tail_cases
from model2hardware.hybrid_capacity import apply_hybrid_capacity
from model2hardware.runtime_profile import HYBRID_PROFILE, WEIGHTS_PROFILE, load_runtime_baseline


@pytest.mark.parametrize("tokens", [1, 15, 16, 17, 96, 128, 4097, 8193])
def test_tail_is_only_unused_rows_in_the_last_logical_page(tokens):
    cases = tail_cases(tokens)
    assert [c["tokens_per_page"] for c in cases] == [16, 32, 64, 96, 128]
    for case in cases:
        page = case["tokens_per_page"]
        assert case["selected"] is False
        assert case["pages_per_layer"] == 1 + (tokens - 1) // page
        assert case["tail_tokens_per_layer"] == (-tokens) % page
        assert case["mla_tail_bytes"] == ((-tokens) % page) * 27648
        assert case["mla_whole_pages_bytes"] == tokens * 27648 + case["mla_tail_bytes"]


@pytest.mark.parametrize("tokens", [0, -1, True, 1.5])
def test_empty_or_invalid_updated_cache(tokens):
    with pytest.raises(ValueError):
        tail_cases(tokens)


def state(name, prior, updated, physical, dtype, reader, amount, root="attention"):
    prefix = root + "." + name
    store = Obj(
        id=prefix + ".storage",
        category="persistent_state",
        capacity=Obj(status="incomplete", value=None, known_subtotal=amount),
    )
    before = Obj(
        id=prefix + ".before",
        role="state_input",
        producer=None,
        consumers=[root + "." + reader],
        storage_id=store.id,
        storage_dtype=Obj(value=dtype),
        shape=Obj(value=prior),
        stored_shape=Obj(value=physical or prior),
    )
    after = Obj(
        id=prefix + "_write.out",
        role="state_output",
        producer=prefix + "_write",
        consumers=[],
        storage_id=store.id,
        storage_dtype=Obj(value=dtype),
        shape=Obj(value=updated),
        stored_shape=Obj(value=physical or updated),
    )
    return store, [before, after]


@pytest.mark.parametrize(
    "name,logical,physical,dtype,reader,size",
    [
        ("conv_history", [1, 3, 96, 128, 3], [3, 36864], "BF16", "convolution.window", 221184),
        ("recurrent", [1, 96, 128, 128], [96, 128, 128], "FP32", "recurrence.state_float", 6291456),
    ],
)
def test_single_slot_despite_two_aliases(name, logical, physical, dtype, reader, size):
    store, refs = state(name, logical, logical, physical, dtype, reader, size)
    for history in (0, 4096):
        row = state_row(0, name, history, store, refs)
        assert row["active_bytes"] == size and row["allocated_bytes"] is None


@pytest.mark.parametrize("history", [0, 4096])
def test_mla_charges_updated_shape_only(history):
    store, refs = state(
        "latent_kv",
        [1, history, 576],
        [1, history + 1, 576],
        None,
        "BF16",
        "cache_append",
        (history + 1) * 1152,
    )
    assert state_row(3, "latent_kv", history, store, refs)["active_bytes"] == (history + 1) * 1152


@pytest.mark.parametrize(
    "fault",
    ["alias", "dtype", "shape", "physical", "writer", "reader", "pool", "subtotal", "third"],
)
def test_reject_inconsistent_mla(fault):
    store, refs = state("latent_kv", [1, 1, 576], [1, 2, 576], None, "BF16", "cache_append", 2304)
    before, after = refs
    if fault == "alias":
        after.storage_id = "another"
    elif fault == "dtype":
        before.storage_dtype.value = "FP32"
    elif fault == "shape":
        before.shape.value = [1, 2, 576]
    elif fault == "physical":
        after.stored_shape.value = [1, 16, 576]
    elif fault == "writer":
        after.producer = None
    elif fault == "reader":
        before.consumers = []
    elif fault == "pool":
        store.capacity.status = "known"
    elif fault == "subtotal":
        store.capacity.known_subtotal += 1152
    else:
        refs.append(before)
    with pytest.raises(ValueError, match="invalid active state"):
        state_row(3, "latent_kv", 1, store, refs)


def hybrid_inputs(history):
    phase = "request.decode"
    profile = load_runtime_baseline(HYBRID_PROFILE)
    ir = Obj(nodes=[Obj(id=phase, kind="phase", operator=None)], storages=[], tensors=[])
    config = {"full_attn_layers": [], "kda_layers": []}
    roots = []
    for i in range(93):
        root = f"{phase}.layer.{i:03d}.attention"
        if i % 4 == 3 or i == 92:
            config["full_attn_layers"].append(i + 1)
            roots.append(root)
            entries = [
                (
                    "latent_kv",
                    [1, history, 576],
                    [1, history + 1, 576],
                    None,
                    "BF16",
                    "cache_append",
                    (history + 1) * 1152,
                )
            ]
        else:
            config["kda_layers"].append(i + 1)
            conv = [1, 3, 96, 128, 3]
            recurrent = [1, 96, 128, 128]
            entries = [
                ("conv_history", conv, conv, [3, 36864], "BF16", "convolution.window", 221184),
                (
                    "recurrent",
                    recurrent,
                    recurrent,
                    recurrent[1:],
                    "FP32",
                    "recurrence.state_float",
                    6291456,
                ),
            ]
        for entry in entries:
            storage, refs = state(*entry, root=root)
            ir.storages.append(storage)
            ir.tensors.extend(refs)
            ir.nodes.append(Obj(kind="operator", id=refs[1].producer, operator="state_write"))
    base = Obj(phase=phase, profile=profile, config={"linear_attn_config": config})
    return ir, base, Obj(history=history, roots=tuple(roots), profile=profile), {}, {}


@pytest.mark.parametrize("history", [0, 4096, 5758, 5759, 5760, 5761, 8192, 11519, 11520])
def test_stage_only_hybrid_capacity(history):
    ir, base, cache, extras, notes = hybrid_inputs(history)
    pool = apply_hybrid_capacity(ir, base, cache, extras, notes)
    assert len(ir.tensors) == 324 and len(ir.storages) == 165
    additions = ir.storages[162:]
    assert extras == {base.phase: {s.id for s in additions}}
    assert set(notes) == extras[base.phase]
    assert all(s.capacity.status == "known" and s.category == "persistent_state" for s in additions)
    assert {s.id: s.capacity.value for s in additions} == {
        "request.decode.hybrid.kda_padding": 8478720,
        "request.decode.hybrid.unused_layers": 19906560,
        "request.decode.hybrid.mla_tail": (5759 - history % 5760) * 27648,
    }
    blocks = 4 + history // 5760
    assert (
        sum(s.capacity.value or s.capacity.known_subtotal or 0 for s in ir.storages)
        == blocks * 159252480
    )
    assert str((blocks + 1) * 159252480) in pool and "null" in pool
    with pytest.raises(ValueError):
        apply_hybrid_capacity(ir, base, cache, extras, notes)


@pytest.mark.parametrize(
    "fault",
    [
        "profile",
        "roots",
        "partition",
        "history",
        "duplicate",
        "alias",
        "missing_writer",
        "subtotal",
        "extra_owner",
        "state_owner",
        "note",
        "collision",
    ],
)
def test_invalid_hybrid_plan_rejected_before_charge(fault):
    ir, base, cache, extras, notes = hybrid_inputs(4096)
    sid = base.phase + ".hybrid.mla_tail"
    if fault == "profile":
        base.profile = cache.profile = load_runtime_baseline(WEIGHTS_PROFILE)
    elif fault == "roots":
        cache.roots = cache.roots[::-1]
    elif fault == "partition":
        base.config["linear_attn_config"]["kda_layers"].pop()
    elif fault == "history":
        cache.history += 1
    elif fault == "duplicate":
        ir.storages.append(ir.storages[0])
    elif fault == "alias":
        ir.tensors[-1].storage_id = ir.storages[0].id
    elif fault == "missing_writer":
        ir.nodes.pop()
    elif fault == "subtotal":
        ir.storages[0].capacity.known_subtotal += 1
    elif fault == "extra_owner":
        extras["other"] = {sid}
    elif fault == "state_owner":
        extras["other"] = {ir.storages[0].id}
    elif fault == "note":
        notes[sid] = "already registered"
    else:
        ir.storages.append(Obj(id=sid, category="activation"))
    before = list(ir.storages)
    with pytest.raises(ValueError):
        apply_hybrid_capacity(ir, base, cache, extras, notes)
    assert ir.storages == before and base.phase not in extras
