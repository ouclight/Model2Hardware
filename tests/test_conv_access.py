"""F02-B small independent boundary examples, isolated from real F01 inputs."""

from dataclasses import replace

import pytest
from test_access_regions import amount, totals
from test_checkpoint import PREFIX, install
from test_kimi3 import build
from test_kimi3 import tiny_sources as _tiny
from test_runtime_baseline import baseline_sources as _baseline
from test_runtime_integration import selected_build

from model2hardware import conv_proof, kimi3
from model2hardware.access_regions import compile_regions
from model2hardware.kda_access import kda_access_regions
from model2hardware.runtime_layout import plan_kimi3_runtime
from model2hardware.runtime_profile import CONV_PROFILE, load_runtime_baseline
from model2hardware.runtime_state import apply_kda_state_capacity
from model2hardware.snapshots import load_kimi3_sources

tiny_sources = _tiny
baseline_sources = _baseline


@pytest.fixture
def small(baseline_sources, monkeypatch):
    install(
        baseline_sources,
        monkeypatch,
        [(PREFIX + f"self_attn.{c}_conv1d.weight", [8, 1, 4], "F32", 128) for c in "qkv"],
    )
    # The tiny 12-layer fixture cannot prove the full K3 producer chain.
    monkeypatch.setattr(kimi3, "verify_case_sources", lambda *_: None)
    monkeypatch.setattr(conv_proof, "verify_producers", lambda *_: None)
    return baseline_sources


def test_small_product(small):
    old = selected_build(small)
    new = selected_build(small, path=CONV_PROFILE)
    assert old.analysis.formula_version == "m2-resource-2-kda-baseline"
    assert new.analysis.formula_version == "m2-resource-3-kda-conv"
    assert new.semantic_coverage == "not_verified" and not new.runtime_bindings
    before = {(r.node_id, r.name): r.metric for r in old.analysis.metrics}
    after = {(r.node_id, r.name): r.metric for r in new.analysis.metrics}
    root = new.scenario.id
    a = root + ".decode.layer.000.attention"
    c = a + ".convolution"
    for key, m in after.items():
        if key[1] not in ("logical_read", "logical_write"):
            assert (m.value, m.status, m.known_subtotal) == (
                before[key].value,
                before[key].status,
                before[key].known_subtotal,
            )
    assert before[c, "logical_read"].known_subtotal == 384
    assert after[c, "logical_read"].value == 580
    assert after[c, "logical_write"].value == 48
    assert after[a + ".conv_history_write", "logical_write"].value == 144
    # Eight further KDA layers have no convolution headers.
    for metric, delta in (("logical_read", 248), ("logical_write", 192)):
        assert after[root, metric].value is None
        assert amount(after[root, metric]) - amount(before[root, metric]) == 9 * delta
        assert after[c + ".input_cast", metric].value == 0
    assert after[a + ".recurrence.state_float", "logical_read"].value == 132
    assert before[a + ".recurrence.state_float", "logical_read"].value is None


@pytest.fixture
def paired(small):
    ir = build(small).ir
    source = load_kimi3_sources(small[0], small[1])
    files = source.snapshot.code_sources[0].files
    runtime = plan_kimi3_runtime(ir, source.text_config, {f.path: f.url for f in files})
    plans = runtime.access_plans
    apply_kda_state_capacity(
        ir, source.text_config, load_runtime_baseline(CONV_PROFILE), files, runtime.resident_extras
    )
    regions = kda_access_regions(
        ir, source.text_config, source.checkpoint, load_runtime_baseline(CONV_PROFILE), files
    )
    return ir, plans, regions, source


def test_known_and_missing_headers(paired):
    ir, plans, regions, _ = paired
    remaining, metrics = compile_regions(ir, plans, regions)
    assert len(plans) - len(remaining) == 27
    assert totals(metrics, regions[0]) == (580, 192)
    assert totals(metrics, regions[1]) == (128 + 52, 128)
    assert totals(metrics, regions[2]) == (196, 192)
    unknown = metrics[regions[2].root + ".product"][0]
    assert unknown.value is None and unknown.status == "incomplete"


def test_conflicts(paired):
    ir, plans, regions, _ = paired
    c, r, *rest = regions

    def reject(*changed):
        with pytest.raises(ValueError):
            compile_regions(ir, plans, changed)

    reject(r, *rest)
    reject(*regions, c)
    reject(replace(c, members=c.members[:-1]), r, *rest)
    reject(replace(c, replaced_plan_ids=(c.root + ".window",)), r, *rest)
    reject(replace(c, accesses=c.accesses[:-1]), r, *rest)
    for region in (c, r):
        for pos, access in enumerate(region.accesses):
            if access.buffer not in {"state_indices", "packed_qkv", "mixed_qkv"}:
                continue
            for changes in ({"element_bytes": 8}, {"start": access.start + 1}):
                items = list(region.accesses)
                items[pos] = replace(access, **changes)
                bad = replace(region, accesses=tuple(items))
                reject(bad if region == c else c, bad if region == r else r, *rest)
    q, k, *others = c.accesses
    reject(replace(c, accesses=(replace(q, start=8), replace(k, start=0), *others)), r, *rest)
    key = c.root + ".product"
    weight, window = plans[key].reads
    plans[key] = replace(plans[key], reads=(replace(weight, bytes=0), window))
    reject(*regions)


def test_graph_and_header_conflicts(paired):
    ir, plans, regions, source = paired
    c = regions[0].root
    tensors = {t.id: t for t in ir.tensors}
    for key, attr, value in (
        (c + ".q.out", "consumers", [regions[1].root + ".q_l2.cast", c + ".sum"]),
        (c + ".v.out", "storage_dtype", tensors[c + ".weight"].storage_dtype),
        (c + ".input_cast.out", "storage_dtype", tensors[c + ".weight"].storage_dtype),
        (c + ".qkv_stack.out", "consumers", [c + ".input_cast", regions[1].root + ".error"]),
        (regions[0].sibling + ".out", "storage_id", c + ".weight.storage"),
        (c + ".weight", "consumers", []),
    ):
        t = tensors[key]
        old = getattr(t, attr)
        setattr(t, attr, value)
        with pytest.raises(ValueError):
            compile_regions(ir, plans, regions)
        setattr(t, attr, old)
    name = PREFIX + "self_attn.q_conv1d.weight"
    source.checkpoint.entries[name] = replace(
        source.checkpoint.entries[name], name=name.replace("layers.0.", "layers.1.")
    )
    with pytest.raises(ValueError, match="weight binding"):
        kda_access_regions(
            ir,
            source.text_config,
            source.checkpoint,
            load_runtime_baseline(CONV_PROFILE),
            source.snapshot.code_sources[0].files,
        )
