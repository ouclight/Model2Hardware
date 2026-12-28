"""D02 unit probes use minimal records. evals/m3/audit_lessons.py checks full Artifacts."""

import hashlib
from types import SimpleNamespace as Obj

import pytest

from model2hardware import learning
from model2hardware._learning_content import GLOSSARY, KIMI3, OPERATORS
from model2hardware.contracts import Artifact, KnownText, Scenario

ROOT = "example"
PHASE = ROOT + ".decode"
LAYER = PHASE + ".layer.001"
Q = LAYER + ".attention.q_proj"


def test_existing_fixture_does_not_acquire_model_claims(payload):
    result = learning.build_lessons(Artifact.model_validate(payload))
    assert result["status"] == "unavailable" and not result["steps"]
    assert "chapters" not in result


def test_terms_and_missing_slot():
    for template in [*KIMI3.values(), *OPERATORS.values()]:
        assert set(template.terms) <= GLOSSARY.keys()
    with pytest.raises(KeyError):
        OPERATORS["matmul"].render({"width": "1"})


@pytest.fixture
def example(payload, monkeypatch):
    # Deliberately register only this test scenario's empty condition set.
    monkeypatch.setitem(learning.CONDITIONS, "test", hashlib.sha256(b"{}").hexdigest())
    sc = Scenario.model_validate(payload["scenario"]).model_copy(
        update={
            "analysis_plan": "test",
            "formats_and_conditions": {},
            "output_boundary": "greedy_argmax",
            "id": ROOT,
            "history_tokens": 17,
            "target_tokens_per_second": 12.5,
        }
    )
    nodes = []

    def add(key, kind="module", op=None, indices=None):
        parent = PHASE if indices else key.rpartition(".")[0] or None
        nodes.append(
            Obj(
                id=key,
                label=key,
                parent_id=parent,
                kind=kind,
                operator=op,
                layer_indices=indices,
                support="represented",
                unsupported_reason=None,
            )
        )

    add(ROOT, "scenario")
    add(PHASE, "phase")
    for name in (
        "metadata",
        "embedding",
        "final_attnres",
        "output",
        "lm_head",
        "logits_processing",
        "sampling",
    ):
        add(PHASE + "." + name)
    for i in range(93):
        key = f"{PHASE}.layer.{i:03}"
        add(key, "layer_group", indices=[i])
        for part in (
            "pre_attention",
            "attention",
            "attention_prefix",
            "pre_ffn",
            "ffn",
            "residual",
        ):
            add(key + "." + part)
        if i in (0, 12, 24, 36, 48, 60, 72, 84):
            add(key + ".block_write")
        add(key + (".ffn.routed_down_proj" if i else ".ffn.gate_proj"), "operator", "matmul")
        mla = i in [*range(3, 92, 4), 92]
        add(key + (".attention.q_a_proj" if mla else ".attention.q_proj"), "operator", "matmul")
    add(LAYER + ".pre_attention.cast_back", "operator", "cast")
    for part in ("convolution", "recurrence", "recurrence.q_l2", "recurrence.k_l2", "output_norm"):
        add(LAYER + ".attention." + part)
    for name, op in {
        "convolution.qkv_stack": "stack",
        "conv_history_write": "state_write",
        "recurrent_write": "state_write",
        "recurrence.prediction": "state_matvec",
        "recurrence.error": "subtract",
        "recurrence.update": "add",
        "recurrence.readout": "state_matvec",
        **{n + "_proj": "matmul" for n in ("k", "v", "f_a", "f_b", "b", "g", "o")},
    }.items():
        add(LAYER + ".attention." + name, "operator", op)

    def tensor(key, shape, stored, producer, consumer):
        return Obj(
            id=key,
            storage_id=key + ".storage",
            shape=Obj(value=shape),
            stored_shape=Obj(value=stored),
            producer=producer,
            consumers=[consumer],
            storage_dtype=Obj(value="BF16"),
            role="weight" if producer is None else "intermediate",
        )

    before = LAYER + ".pre_attention.cast_back"
    tensors = [
        tensor(before + ".out", [1, 1, 7168], [1, 7168], before, Q),
        tensor(Q + ".weight", [7168, 12288], [12288, 7168], None, Q),
        tensor(
            Q + ".out", [1, 1, 12288], [1, 12288], Q, LAYER + ".attention.convolution.qkv_stack"
        ),
    ]
    metrics = [
        Obj(node_id=Q, name=n)
        for n in ("macs", "flops", "resident_capacity", "logical_read", "logical_write")
    ]
    return Obj(
        scenario=sc,
        ir=Obj(
            nodes=nodes,
            tensors=tensors,
            storages=[
                Obj(id=t.storage_id, category="weight" if t.role == "weight" else "activation")
                for t in tensors
            ],
        ),
        purpose="model_analysis",
        semantic_coverage="not_verified",
        snapshot=Obj(
            repository="moonshotai/Kimi-K3",
            commit=learning.MODEL,
            code_sources=[Obj(repository="vllm-project/vllm", commit=learning.RUNTIME)],
        ),
        analysis=Obj(
            formula_version="m2-resource-32-fusion", completeness="partial", metrics=metrics
        ),
    )


def test_live_values_and_layer_exceptions(example):
    index = learning.build_lessons(example)
    chapters = index["chapters"]
    assert index["route"][-1] == Q
    overview = chapters["decode"]["steps"][0]["text"]
    assert "17 个历史" in overview and "12.5 Token/s" in overview
    layers = chapters["layers"]["steps"]
    assert "Dense" in layers[0]["text"] and "MoE" in layers[1]["text"]
    assert all("MLA" in row["text"] for row in layers[-2:])
    assert sum(len(row["node_ids"]) == 4 for row in layers) == 8
    assert PHASE + ".layer.003.attention.q_proj" not in chapters
    assert chapters[Q]["status"] == "bound"
    assert chapters[Q]["steps"][0]["metric_names"] == [m.name for m in example.analysis.metrics]
    assert chapters[PHASE + ".layer.002.attention"]["status"] == "unavailable"


@pytest.mark.parametrize(
    "field", ["snapshot", "runtime", "plan", "formula", "conditions", "layer", "parent", "block"]
)
def test_no_cross_version_or_structural_reuse(example, field):
    nodes = {n.id: n for n in example.ir.nodes}
    if field == "snapshot":
        example.snapshot.commit = "a" * 40
    elif field == "runtime":
        example.snapshot.code_sources[0].commit = "b" * 40
    elif field == "plan":
        example.scenario.analysis_plan = "other"
    elif field == "formula":
        example.analysis.formula_version = "future"
    elif field == "conditions":
        example.scenario.formats_and_conditions["new"] = KnownText(value="changed", reason=None)
    elif field == "layer":
        nodes[LAYER].layer_indices = [2]
    elif field == "parent":
        nodes[Q].parent_id = PHASE
    elif field == "block":
        example.ir.nodes.remove(nodes[PHASE + ".layer.000.block_write"])
    assert learning.build_lessons(example)["status"] == "unavailable"


@pytest.mark.parametrize(
    "field", ["shape", "stored", "dtype", "consumer", "producer", "duplicate", "unsupported"]
)
def test_invalid_projection_is_local(example, field):
    x, w, y = example.ir.tensors
    if field == "shape":
        w.shape.value.reverse()
    elif field == "stored":
        w.stored_shape.value = None
    elif field == "dtype":
        y.storage_dtype.value = "FP32"
    elif field == "consumer":
        x.consumers.clear()
    elif field == "producer":
        y.producer = None
    elif field == "duplicate":
        example.analysis.metrics.append(example.analysis.metrics[0])
    elif field == "unsupported":
        node = next(n for n in example.ir.nodes if n.id.endswith(".001.pre_attention.cast_back"))
        node.support = "unsupported"
        node.unsupported_reason = "no evidence"
    chapters = learning.build_lessons(example)["chapters"]
    assert chapters[Q]["status"] == "unavailable" and not chapters[Q]["steps"]
    assert chapters[LAYER]["status"] == "bound"
    if field == "unsupported":
        assert "no evidence" in chapters[Q]["reason"]


def test_home_uses_only_bound_overview_and_real_node_labels(example):
    from model2hardware.report_bundle import learning_home

    home = learning_home(example)
    assert home["version"] == "kimi3-learn-1"
    assert [s["template"] for s in home["steps"]] == [
        "decode",
        "embedding",
        "layers",
        "final",
        "head",
        "greedy",
    ]
    assert "17 个历史" in home["steps"][0]["text"]
    assert home["steps"][2]["node_ids"][1] == LAYER
    assert home["labels"][LAYER] == "第 2 层 · " + LAYER
    assert len(home["steps"][2]["node_ids"]) == 93
    assert Q not in home["labels"]
    assert "chapters" not in home
    example.ir.nodes = [n for n in example.ir.nodes if n.id != PHASE + ".lm_head"]
    assert learning_home(example) is None


def test_guide_order_types_and_block_boundaries(example):
    from model2hardware.report_bundle import learning_home

    guide = learning_home(example)["layer_guide"]
    rows = guide["layers"]
    assert [r["id"] for r in rows] == [f"{PHASE}.layer.{i:03}" for i in range(93)]
    assert "".join(r["kind"] for r in rows) == "ABBC" + "BBBC" * 22 + "C"
    assert [i for i, r in enumerate(rows) if r["block"]] == list(range(0, 93, 12))
    types = guide["types"]
    assert set(types) == {"A", "B", "C"}
    assert types["A"]["attention"] == types["B"]["attention"] != types["C"]["attention"]
    assert types["A"]["ffn"] != types["B"]["ffn"] == types["C"]["ffn"]
    assert "16" in types["C"]["ffn"] and "压缩" in types["C"]["attention"]


def test_layer_guide_does_not_depend_on_display_labels(example):
    from model2hardware.report_bundle import learning_home

    expected = learning_home(example)["layer_guide"]
    for node in example.ir.nodes:
        node.label = "unknown"
    example.ir.nodes.reverse()
    assert learning_home(example)["layer_guide"] == expected


def test_unavailable_layer_preserves_decode_home(example):
    from model2hardware.report_bundle import learning_home

    example.ir.nodes = [n for n in example.ir.nodes if n.id != LAYER + ".residual"]
    home = learning_home(example)
    assert home["layer_guide"] is None
    assert home["steps"][2]["node_ids"][1] == LAYER


def test_projection_guide_references_verified_records_only(example):
    from model2hardware.report_bundle import learning_home

    home = learning_home(example)
    assert set(home["projections"]) == {Q}
    q = home["projections"][Q]
    assert q["number"] == 2 and q["layer"] == LAYER
    assert q["tensors"] == [t.id for t in example.ir.tensors]
    assert q["metrics"] == [m.name for m in example.analysis.metrics]
    assert not {"shape", "values", "stored_shape"} & q.keys()
    example.ir.tensors[1].stored_shape.value = None
    fallback = learning_home(example)
    assert fallback["projections"] == {}
    assert fallback["layer_guide"] == home["layer_guide"]


def test_module_guide_uses_selected_layer_only(example):
    from model2hardware.report_bundle import learning_home

    modules = learning_home(example)["modules"]
    assert len(modules) == 93
    assert "MoE" not in modules[PHASE + ".layer.000"]
    for number in (4, 92, 93):
        assert set(modules[f"{PHASE}.layer.{number - 1:03}"]) == {"AttnRes", "MLA", "MoE"}
    steps = modules[LAYER]["KDA"]
    assert len(steps) == 5
    assert steps[3]["node_ids"][-1] == LAYER + ".attention.recurrent_write"
    assert steps[4]["node_ids"][0] == LAYER + ".attention.recurrence.readout"
    assert all(node.startswith(LAYER + ".attention.") for s in steps for node in s["node_ids"])


@pytest.mark.parametrize("field", ["parent_id", "operator", "support"])
def test_invalid_module_anchor_disables_only_one_path(example, field):
    from model2hardware._module_lessons import MOE
    from model2hardware.report_bundle import learning_home

    for _, _, anchors in MOE:
        for suffix, op in anchors.items():
            key = LAYER + ".ffn." + suffix
            if any(n.id == key for n in example.ir.nodes):
                continue
            example.ir.nodes.append(
                Obj(
                    id=key,
                    label=key,
                    parent_id=key.rpartition(".")[0],
                    kind="operator",
                    operator=op,
                    support="represented",
                )
            )
    guide = learning_home(example)["modules"][LAYER]
    assert len(guide["MoE"]) == 4
    target = next(n for n in example.ir.nodes if n.id == LAYER + ".ffn.router.topk")
    setattr(target, field, "unsupported")
    updated = learning_home(example)["modules"][LAYER]
    assert updated["MoE"] == [] and updated["KDA"] == guide["KDA"]


def test_data_guide_binds_tensor_ids_without_copying_values(example):
    from model2hardware.report_bundle import learning_home

    data = learning_home(example)["data"]
    x, w, y = example.ir.tensors
    assert data["tags"] == {x.id: "feature", w.id: "weight", y.id: "work"}
    assert [key for _, key in data["layers"][LAYER]] == [x.id, w.id, y.id]
    assert not data["overview"]
    example.ir.storages[1].category = "workspace"
    invalid = learning_home(example)["data"]
    assert w.id not in invalid["tags"]
    assert [key for _, key in invalid["layers"][LAYER]] == [x.id, y.id]


@pytest.mark.parametrize(
    ("role", "suffix", "category", "op", "expected"),
    [
        ("intermediate", "w_uk.out", "weight", "weight_view", "view"),
        ("intermediate", "w_uk.out", "weight", "matmul", None),
        ("intermediate", "copy.out", "activation", "block_write", "block"),
        ("state_input", "latent_kv.before", "persistent_state", None, "kv"),
        ("state_output", "recurrent_write.out", "persistent_state", "state_write", "recurrent"),
        ("state_input", "conv_history.before", "persistent_state", None, "conv"),
        ("state_output", "unknown_write.out", "persistent_state", "state_write", None),
        ("intermediate", "topk.out", "activation", "topk_indices", "index"),
        ("intermediate", "topk.out", "activation", None, None),
        ("output", "argmax.out", "activation", "argmax", "output"),
    ],
)
def test_data_guide_separates_usage_and_storage(role, suffix, category, op, expected):
    from model2hardware._data_guide import _classify

    t = Obj(id=LAYER + ".attention." + suffix, role=role, producer=None if not op else "producer")
    assert _classify(t, category, op) == expected


def test_playback_keeps_only_operator_examples_in_bound_topics(example):
    from model2hardware.report_bundle import learning_home

    tracks = learning_home(example)["playback"]
    # This fixture has one complete KDA chapter but lacks layer exits.
    assert set(tracks) == {LAYER + ".KDA"}
    steps = tracks[LAYER + ".KDA"]
    assert len(steps) == 5
    assert steps[0]["node_ids"] == [LAYER + ".attention." + p + "_proj" for p in "qkv"]
    assert steps[1]["node_ids"] == [LAYER + ".attention.conv_history_write"]
    assert steps[3]["node_ids"][2] == LAYER + ".attention.recurrence.update"
    assert steps[4]["node_ids"][0] == LAYER + ".attention.recurrence.readout"
    example.ir.nodes = [n for n in example.ir.nodes if not n.id.endswith("recurrence.update")]
    assert learning_home(example)["playback"] == {}


def test_missing_guide_has_no_playback(example):
    from model2hardware.report_bundle import learning_home

    example.ir.nodes = [n for n in example.ir.nodes if n.id != LAYER + ".residual"]
    assert learning_home(example)["playback"] == {}
