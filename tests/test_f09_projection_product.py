"""F09-D profile, checkpoint, graph and unchanged charge invariants."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware.merge_storage import apply_merge_storage
from model2hardware.projection_storage import projection_evidence, verify_parameters
from model2hardware.runtime_profile import PROJECTION_SPEC, ProjectionProfile, load_runtime_baseline
from tests.test_f09_merge_product import sample


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_profile(mode, tmp_path):
    p = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_projection_{mode}.json"))
    assert isinstance(p.activation, ProjectionProfile)
    assert p.activation.plan.endswith(f"projection_{mode}_v11")
    e = projection_evidence(Path("sources"), p.activation)
    assert e.status == "conditional" and "TunableOp" in e.assumptions[-1]
    with pytest.raises((ValueError, OSError)):
        projection_evidence(tmp_path, p.activation)
    for key in (
        "projection_storage_case",
        "merge_storage_case",
        "mla_sigmoid_case",
        "activation_case",
    ):
        with pytest.raises(ValueError):
            replace(p, settings=tuple(row for row in p.settings if row[0] != key)).validate()
    with pytest.raises(ValueError):
        replace(p, sha256="1" * 64).validate()


@pytest.mark.parametrize("fault", ["scale", "packed", "bias", "width", "type", "ignore", "hook"])
def test_checkpoint(fault):
    q = dict(
        quant_method="compressed-tensors",
        format="mxfp4-pack-quantized",
        ignore=["re:.*shared_experts.down_proj"],
    )
    config = dict(
        quantization_config=q,
        hidden_size=7168,
        routed_expert_hidden_size=3584,
        num_shared_experts=2,
        moe_intermediate_size=3072,
        routed_scaling_factor=1,
    )
    entries = {}
    for i in range(1, 93):
        for branch, k in (("shared_experts.down_proj", 6144), ("routed_expert_up_proj", 3584)):
            prefix = f"language_model.model.layers.{i}.block_sparse_moe." + branch
            name = prefix + ".weight"
            entries[name] = Obj(
                name=name, shape=(7168, k), dtype="BF16", nbytes=2 * 7168 * k, header="file"
            )
    cp = Obj(files={"file"}, entries=entries)
    verify_parameters(config, cp)
    if fault == "width":
        entries[name].shape = (3584, 7168)
    elif fault == "type":
        entries[name].dtype = "FP16"
    elif fault == "ignore":
        q["ignore"] = []
    elif fault == "hook":
        q["format"] = "different"
    else:
        entries[prefix + (".bias" if fault == "bias" else ".weight_" + fault)] = Obj()
    with pytest.raises(ValueError):
        verify_parameters(config, cp)


def graph():
    args = sample()
    ir, analysis = args[:2]
    for i in range(1, 93):
        scope = f"phase.layer.{i:03d}.ffn."
        for branch, source, k in [
            ("routed_up_proj", "routed_norm.affine", 3584),
            ("shared.down_proj", "shared.situ.cast_back", 6144),
        ]:
            key = scope + branch
            src = scope + source
            ir.tensors.extend(
                [
                    Obj(
                        id=src + ".out",
                        producer=src,
                        shape=Obj(value=[1, 1, k]),
                        storage_id=src,
                        consumers=[key],
                    ),
                    Obj(
                        id=key + ".weight",
                        role="weight",
                        shape=Obj(value=[k, 7168]),
                        stored_shape=Obj(value=[7168, k]),
                        storage_dtype=Obj(value="BF16"),
                        storage_id=key,
                        consumers=[key],
                    ),
                ]
            )
            for field, unit, value in [
                ("macs", "MAC", k * 7168),
                ("flops", "FLOPs", k * 14336),
                ("resident_capacity", "B", k * 14336),
                ("logical_read", "B", k * 14338),
            ]:
                metric = Obj(unit=unit, status="known", value=value)
                if unit == "B":
                    metric = Obj(unit=unit, status="incomplete", known_subtotal=value)
                analysis.metrics.append(Obj(node_id=key, name=field, metric=metric))
    return args


def apply(args):
    apply_merge_storage(*args, projection=Obj(reference=PROJECTION_SPEC, status="conditional"))


def test_only_projection_outputs():
    args = graph()
    ir, analysis = args[:2]
    before = repr(analysis)
    apply(args)
    assert before == repr(analysis)
    targets = [t for t in ir.tensors if t.id.endswith("_proj.out")]
    assert len(targets) == 184
    for t in targets:
        assert t.storage_dtype.value == "BF16" and t.stored_shape.value == [1, 7168]
        assert (
            t.shape.value == [1, 1, 7168]
            and t.compute_dtype.value is t.accumulation_dtype.value is None
        )
        assert "FP32" in t.evidence[0].assumptions[0]
    caps = [s.capacity for s in ir.storages if s.capacity.formula_ref == "F-C-MOE-PROJ-1"]
    assert len(caps) == 184 and all(c.value == 14336 for c in caps)


@pytest.mark.parametrize(
    "fault", ["producer", "input", "weight", "shape", "charge", "mac", "alias", "consumer", "prior"]
)
def test_fail_without_partial_assignment(fault):
    args = graph()
    ir, analysis = args[:2]
    x, w = ir.tensors[-2:]
    target = next(t for t in ir.tensors if t.id.endswith("092.ffn.shared.down_proj.out"))
    if fault == "producer":
        x.producer = "other"
    elif fault == "input":
        x.shape.value[-1] = 3584
    elif fault == "weight":
        w.storage_dtype.value = "FP16"
    elif fault == "shape":
        w.stored_shape.value.reverse()
    elif fault == "charge":
        analysis.metrics[-1].metric.known_subtotal += 14336
    elif fault == "mac":
        analysis.metrics[-4].metric.value = 0
    elif fault == "alias":
        w.storage_id = target.storage_id
    elif fault == "consumer":
        target.consumers.append("extra")
    else:
        target.accumulation_dtype.value = "FP32"
    with pytest.raises(ValueError):
        apply(args)
    assert all(s.capacity.status == "unknown" for s in ir.storages)
