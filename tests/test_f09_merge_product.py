"""F09-C product gates and transactional merge storage on a minimal 92-layer graph."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware.merge_storage import apply_merge_storage, merge_evidence, verify_stages
from model2hardware.runtime_profile import MergeProfile, load_runtime_baseline
from tests.test_f09_merge import chain


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_merge_profile(mode):
    profile = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_merge_{mode}.json"))
    assert isinstance(profile.activation, MergeProfile)
    assert profile.activation.plan.endswith(f"merge_{mode}_v10")
    assert merge_evidence(Path("sources"), profile.activation).status == "conditional"
    for key in ("merge_storage_case", "address_count_case", "activation_case", "mla_sigmoid_case"):
        with pytest.raises(ValueError):
            replace(profile, settings=tuple(x for x in profile.settings if x[0] != key)).validate()
    with pytest.raises(ValueError):
        replace(profile, sha256="0" * 64).validate()


@pytest.mark.parametrize("index", range(13))
def test_stages(index):
    rows = chain()["stages"]
    verify_stages(rows)
    rows[index]["storage_dtype"] = None
    with pytest.raises(ValueError):
        verify_stages(rows)


def sample():
    nodes = []
    tensors = []
    stores = []
    metrics = []

    def charge(node, field, amount):
        metrics.append(
            Obj(
                node_id=node,
                name="logical_" + field,
                metric=Obj(
                    unit="B", status="incomplete" if amount else "unknown", known_subtotal=amount
                ),
            )
        )

    for i in range(1, 93):
        base = f"phase.layer.{i:03d}."
        merge = base + "ffn.merge"
        update = base + "residual.add"
        target = f"phase.layer.{i + 1:03d}.pre_attention" if i < 92 else "phase.final_attnres"
        nodes.append(Obj(id=update, operator="elementwise_add"))
        tensors.extend(
            [
                Obj(id=update + ".out", storage_id=update, consumers=[target + ".sources"]),
                Obj(
                    id=base
                    + "attention_prefix."
                    + ("reset.out" if i in (12, 24, 36, 48, 60, 72, 84) else "add.out"),
                    storage_id=base,
                    consumers=[update],
                ),
            ]
        )
        for src in (base + "ffn.shared.down_proj", base + "ffn.routed_up_proj", merge):
            nodes.append(Obj(id=src, operator="add" if src == merge else "matmul"))
            sid = src + ".out.storage"
            tensors.append(
                Obj(
                    id=src + ".out",
                    producer=src,
                    storage_id=sid,
                    consumers=[update if src == merge else merge],
                    role="intermediate",
                    shape=Obj(value=[1, 1, 7168]),
                    stored_shape=Obj(value=None),
                    storage_dtype=Obj(value=None),
                    compute_dtype=Obj(value=None),
                    accumulation_dtype=Obj(value=None),
                )
            )
            stores.append(Obj(id=sid, category="activation", capacity=Obj(status="unknown")))
            charge(src, "write", 14336)
        charge(merge, "read", 28672)
        charge(update, "read", None)
        charge(update, "write", None)
        charge(target + ".cast_back", "read", ((i + 12) // 12 + 2) * 14336)
        charge(
            target + ".cast_back", "write", 43008 if i in (11, 23, 35, 47, 59, 71, 83) else 28672
        )
    return (
        Obj(nodes=nodes, tensors=tensors, storages=stores),
        Obj(metrics=metrics),
        "phase",
        Obj(status="conditional", reference="docs/M2_F09_MERGE_REVIEW.md"),
    )


def test_only_sum_has_storage():
    args = sample()
    ir, analysis = args[:2]
    before = repr(analysis)
    apply_merge_storage(*args)
    assert before == repr(analysis)
    for store in ir.storages:
        if store.id.endswith(".merge.out.storage"):
            assert store.capacity.value == 14336
            assert store.capacity.evidence.status == "conditional"
        else:
            assert store.capacity.status == "unknown"
    for tensor in ir.tensors[4::5]:
        assert tensor.storage_dtype.value == "BF16" and tensor.stored_shape.value == [1, 7168]
        assert tensor.compute_dtype.value is tensor.accumulation_dtype.value is None
        assert tensor.shape.value == [1, 1, 7168]


@pytest.mark.parametrize(
    "fault", ["alias", "credit", "owner", "extra", "prefix", "shape", "prior", "dtype", "operation"]
)
def test_bad_final_layer_never_partially_applied(fault):
    args = sample()
    ir, analysis = args[:2]
    t = ir.tensors[-1]
    if fault == "alias":
        ir.tensors[0].storage_id = t.storage_id
    elif fault == "credit":
        analysis.metrics[-1].metric.known_subtotal += 14336
    elif fault == "owner":
        ir.tensors[-5].consumers = []
    elif fault == "prefix":
        ir.tensors[-4].id = "wrong.prefix"
    elif fault == "extra":
        t.consumers.append("extra")
    elif fault == "shape":
        t.shape.value = [1, 7168]
    elif fault == "prior":
        ir.storages[-1].capacity.status = "known"
    elif fault == "dtype":
        t.compute_dtype.value = "BF16"
    else:
        ir.nodes[-1].operator = "add_"
    with pytest.raises(ValueError):
        apply_merge_storage(*args)
    assert all(t.storage_dtype.value is None for t in ir.tensors[4::5])
