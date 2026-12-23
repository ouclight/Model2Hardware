"""Output-chain examples and mutation checks for F04-C and F04-I04."""

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_kimi3 import tiny_sources as _tiny

from model2hardware.checkpoint import Checkpoint, WeightEntry
from model2hardware.contracts import WorkloadIR
from model2hardware.kimi3 import RUNTIME_MODEL, _Graph
from model2hardware.kimi3_ops import Ops, norm
from model2hardware.linear_path_sources import output_dependencies, output_sources
from model2hardware.output_access import apply_output
from model2hardware.output_semantics import check_output, combine_blocks, greedy, project
from model2hardware.resource_analysis import AccessPlan, access_metric
from model2hardware.runtime_profile import MLA_PROFILE, SEMANTICS_PROFILE, load_runtime_baseline
from model2hardware.snapshots import load_kimi3_sources

tiny_sources = _tiny


def test_projection():
    rows = [[1, 0], [0, 1], [1, -1]]
    assert project([0, 0], [3, 2], rows) == [0, 0, 0]
    assert project([3, -4], [2, 3], rows) == pytest.approx(
        [v / math.sqrt(12.50001) for v in (6, -12, 18)]
    )
    assert project([0.001], [1], [[1]]) == pytest.approx([1 / math.sqrt(11)])
    with pytest.raises(ValueError):
        project([1, 2], [1, 1], [[1]])


@pytest.mark.parametrize("ids", [(1, 3), (1023, 1024), (1024, 163839), (163839,), (0, 163839)])
@pytest.mark.parametrize("value", [1.0, math.inf])
def test_block_winners(ids, value):
    row = [-math.inf] * 163840
    for i in ids:
        row[i] = value
    assert greedy(row) == row.index(max(row)) == ids[0]


def test_special_values():
    assert greedy([-math.inf] * 163840) == 0
    assert greedy([-0.0, 0.0]) == 0
    assert greedy([1, math.nan]) is None
    assert combine_blocks([math.inf, math.nan, math.nan], [3, 1500, 2048]) == 1500
    # The first BF16 spacing above one is 2**-7. Both round to 1.
    row = [1.0, 1.0 + 2**-9]
    assert greedy(row) == 1
    assert greedy([round(v * 128) / 128 for v in row]) == 0
    with pytest.raises(ValueError):
        greedy([])


def test_output_receipts(tmp_path):
    assert len(output_sources()["files"]) == 20
    pin, license_file, standard = output_dependencies()["files"]
    commit = (Path("sources") / pin["path"]).read_text().strip()
    assert len(commit) == 40 and all(commit in r["path"] for r in (license_file, standard))
    bad = tmp_path / pin["path"]
    bad.parent.mkdir(parents=True)
    bad.write_text("bad")
    with pytest.raises(ValueError):
        output_dependencies(tmp_path)


@pytest.fixture
def output_graph(tiny_sources):
    root, manifest, _, case, _ = tiny_sources
    src = load_kimi3_sources(root, manifest)
    g = _Graph(src)
    g.node(case.id, None, "case", "scenario")
    phase = g.node(case.id + ".decode", case.id, "decode", "phase")
    attn = g.module(phase, "final_attnres", "final")
    x = g.op(attn, "cast_back", "cast", "cast", [], [1, 1, 7168])
    ops = Ops(g, g.module(phase, "output", "output"), RUNTIME_MODEL)
    y = norm(ops, "final_norm", x, 1e-5)
    head = g.module(phase, "lm_head", "head")
    raw = g.matmul(head, "projection", y, 7168, 163840)
    post = g.opaque(phase, "logits_processing", "post", [raw], [1, 1, 163840], "unknown")
    sample = g.module(phase, "sampling", "sample")
    token = g.op(sample, "argmax", "argmax", "argmax", [post], [1, 1], reduction_axes=(-1,))
    g.tensors[post].role = g.tensors[token].role = "output"
    ir = WorkloadIR(
        nodes=g.nodes,
        tensors=list(g.tensors.values()),
        storages=list(g.storages.values()),
        dependencies=[],
    )
    a = "language_model.model.norm.weight"
    b = "language_model.lm_head.weight"
    entries = {
        a: WeightEntry(a, (7168,), "BF16", 0, 14336, "fixture"),
        b: WeightEntry(b, (163840, 7168), "BF16", 0, 2348810240, "fixture"),
    }
    ck = Checkpoint(entries, {"fixture": src.snapshot.files[0]}, 2348824576)
    metrics = [
        SimpleNamespace(
            node_id=node, name=name, metric=SimpleNamespace(value=value, status="known")
        )
        for node, name, value in (
            (head + ".projection", "macs", 1174405120),
            (head + ".projection", "flops", 2348810240),
            (sample + ".argmax", "special_operations", 163839),
        )
    ]
    return g, ir, phase, ck, metrics


@pytest.mark.parametrize(
    "fault",
    [
        "header",
        "dtype",
        "shape",
        "operator",
        "support",
        "eps",
        "consumer",
        "input",
        "count",
        "missing",
    ],
)
def test_output_contract(output_graph, fault):
    g, ir, phase, ck, metrics = output_graph
    entries = ck.entries
    a, b = entries
    head = phase + ".lm_head"
    sample = phase + ".sampling"
    post = phase + ".logits_processing.unexpanded.out"
    raw = head + ".projection.out"
    token = sample + ".argmax.out"
    assert len(check_output(ir, phase, ck, metrics)) == 9
    nodes = {node.id: node for node in ir.nodes}
    if fault == "header":
        entries[b] = replace(entries[b], shape=(7168, 163840))
    elif fault == "dtype":
        entries[a] = replace(entries[a], dtype="F16")
    elif fault == "shape":
        g.tensors[post].shape.value = [1, 1, 163841]
    elif fault == "operator":
        nodes[sample + ".argmax"].operator = "reduce_max"
    elif fault == "support":
        nodes[post[:-4]].support = "represented"
    elif fault == "eps":
        nodes[phase + ".output.final_norm.epsilon"].label = "eps=1e-6"
    elif fault == "consumer":
        g.tensors[token].consumers.append(head + ".projection")
    elif fault == "input":
        g.tensors[raw].consumers.clear()
    elif fault == "count":
        metrics[1].metric.value //= 2
    else:
        metrics.pop()
    with pytest.raises(ValueError):
        check_output(ir, phase, ck, metrics)


def test_restore_only_pinned_dependencies(tmp_path, monkeypatch):
    receipt = output_dependencies()
    blobs = {row["url"]: Path("sources") / row["path"] for row in receipt["files"]}
    calls = []

    def local_fetch(url, timeout):
        calls.append(url)
        return blobs[url].open("rb")

    monkeypatch.setattr("model2hardware.linear_path_sources.urlopen", local_fetch)
    with pytest.raises(FileNotFoundError):
        output_dependencies(tmp_path)
    assert calls == []
    assert output_dependencies(tmp_path, fetch=True) == receipt
    assert calls == list(blobs)
    assert output_dependencies(tmp_path, fetch=True) == receipt
    pin = tmp_path / receipt["files"][0]["path"]
    pin.write_bytes(b"unexpected content")
    with pytest.raises(ValueError):
        output_dependencies(tmp_path, fetch=True)
    assert pin.read_bytes() == b"unexpected content"
    assert calls == list(blobs)


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "old",
        "head_dtype",
        "logit_scale",
        "final_logit_softcapping",
        "rms_norm_eps",
        "alias",
        "extra_norm",
        "duplicate_storage",
        "extra_storage",
        "parent",
        "weight_alias",
        "missing_header",
        "previous",
        "axis",
        "direction",
        "copy",
        "duplicate",
    ],
)
def test_output_access(output_graph, fault):
    g, ir, phase, ck, _ = output_graph
    profile = load_runtime_baseline(MLA_PROFILE if fault == "old" else SEMANTICS_PROFILE)
    config = dict(hidden_size=7168, vocab_size=163840, rms_norm_eps=1e-5)
    specs = g.operation_specs
    plans = {}
    head = phase + ".lm_head.projection"
    post = phase + ".logits_processing.unexpanded"
    norm = phase + ".output.final_norm."
    sample = phase + ".sampling.argmax"
    raw = g.tensors[head + ".out"]
    logits = g.tensors[post + ".out"]
    if fault == "alias":
        logits.storage_id = raw.storage_id
    elif fault == "duplicate_storage":
        ir.storages.append(ir.storages[-1])
    elif fault == "extra_storage":
        ir.storages.append(ir.storages[-1].model_copy(update={"id": post + ".copy"}))
    elif fault == "parent":
        next(n for n in ir.nodes if n.id == phase + ".sampling").parent_id = phase + ".output"
    elif fault == "weight_alias":
        g.tensors[head + ".weight"].storage_id = g.tensors[norm + "weight"].storage_id
    elif fault == "missing_header":
        ck.files.clear()
    elif fault == "extra_norm":
        ir.nodes.append(ir.nodes[-1].model_copy(update={"id": norm + "second"}))
    elif fault == "previous":
        plans[head] = AccessPlan("existing", "fixture", (), ())
    elif fault == "axis":
        specs[sample] = replace(specs[sample], reduction_axes=(0,))
    elif fault == "direction":
        specs[head] = replace(specs[head], contraction="abk,nk->abn")
    elif fault == "copy":
        raw.consumers.append("other")
    elif fault in ("head_dtype", "logit_scale", "final_logit_softcapping", "rms_norm_eps"):
        config[fault] = "FP32" if fault == "head_dtype" else 2.0
    if fault and fault != "duplicate":
        before = ir.model_dump()
        initial = plans.copy()
        with pytest.raises(ValueError):
            apply_output(ir, phase, config, ck, profile, specs, plans)
        assert plans == initial and before == ir.model_dump()
        return
    apply_output(ir, phase, config, ck, profile, specs, plans)
    if fault == "duplicate":
        with pytest.raises(ValueError):
            apply_output(ir, phase, config, ck, profile, specs, plans)
        return
    assert raw.storage_id == logits.storage_id
    assert raw.storage_dtype.value == logits.storage_dtype.value == "BF16"
    assert g.tensors[sample + ".out"].storage_dtype.value == "INT64"
    assert not any(s.id == post + ".out.storage" for s in ir.storages)
    expected = {
        norm + "square": (14336, 0),
        norm + "affine": (0, 14336),
        head: (14336, 327680),
        post: (0, 0),
        sample: (328328, 1928),
    }
    assert plans.keys() == expected.keys()
    for key, plan in plans.items():
        read = access_metric(plan.reads, plan)
        write = access_metric(plan.writes, plan)
        assert (
            read.value if key == post else read.known_subtotal,
            write.known_subtotal if key == norm + "square" else write.value,
        ) == expected[key]
        if key != post:
            assert read.value is None
