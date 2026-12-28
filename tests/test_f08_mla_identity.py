"""I03 checks with isolated, synthetic MLA layers and independently partitioned pages."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware.mla_cache import MLACachePlan
from model2hardware.mla_identity import apply_mla_identities
from model2hardware.resource_analysis import metric
from model2hardware.resource_rules import OperatorSpec
from model2hardware.runtime_profile import load_runtime_baseline


def sample(history):
    def credit(size):
        if not size:
            return metric(0, "B", "fixture", "none")
        return metric(None, "B", "fixture", "partial").model_copy(
            update={"known_subtotal": size, "status": "incomplete"}
        )

    roots = tuple(f"layer{i}" for i in range(24))
    profile = load_runtime_baseline(Path("evals/m2/kimi3_runtime_counts_fused.json"))
    plan = MLACachePlan(roots, history, profile)
    pages = 1 + history // 5760
    nodes = {}
    tensors = {}
    specs = {}
    regions = {}

    def boundary(key, name, r, w):
        nodes[key] = Obj(operator="unexpanded." + name, support="unsupported")
        regions[key] = (credit(r), credit(w))

    boundary("phase.metadata.addressing", "cache_addressing", 96 + 4 * pages, 56 + 4 * pages)
    for root in roots:
        boundary(root + ".cache_read", "cache_read", (history + 1) * 1152 + 4 * (1 + pages), 0)
        for name, source, user, shape in [
            ("query_format", "q_concat", "qk", [1, 1, 96, 576]),
            ("cache_format", "kv_concat", "cache_append", [1, 1, 576]),
        ]:
            key = root + "." + name
            boundary(key, name, 0, 0)
            src = root + "." + source
            specs[key] = OperatorSpec((src + ".out",), key + ".out")
            for producer, consumer in [(src, key), (key, root + "." + user)]:
                tid = producer + ".out"
                tensors[tid] = Obj(
                    id=tid,
                    producer=producer,
                    consumers=[consumer],
                    shape=Obj(value=shape),
                    storage_dtype=Obj(value=None),
                    compute_dtype=Obj(value=None),
                    storage_id=tid + ".storage",
                )
    return ["phase", plan, True, nodes, tensors, specs, regions]


@pytest.mark.parametrize("history", [0, 5758, 5759, 5760, 5761])
def test_single_charge(history):
    args = sample(history)
    nodes = args[3]
    apply_mla_identities(*args)
    assert sum(n.operator == "identity" for n in nodes.values()) == 48
    assert sum(n.support == "unsupported" for n in nodes.values()) == 25
    assert "额外访问" in nodes["layer0.cache_read"].unsupported_reason
    assert "不重复计入" in nodes["phase.metadata.addressing"].evidence[0].explanation


@pytest.mark.parametrize(
    "fault",
    [
        "fp8",
        "rotate",
        "v7",
        "alias",
        "dtype",
        "source",
        "user",
        "shape",
        "spec",
        "extra",
        "read",
        "write",
        "page",
    ],
)
def test_reject_conflict_before_edit(fault):
    args = sample(5760)
    _, plan, _, nodes, tensors, specs, regions = args
    key = "layer23.cache_format"
    t = tensors[key + ".out"]
    if fault == "fp8":
        settings = dict(plan.profile.settings)
        settings["cache_dtype"] = "fp8"
        args[1] = replace(plan, profile=replace(plan.profile, settings=tuple(settings.items())))
    elif fault == "rotate":
        args[2] = False
    elif fault == "v7":
        args[1] = replace(
            plan,
            profile=load_runtime_baseline(Path("evals/m2/kimi3_runtime_activation_fused.json")),
        )
    elif fault == "alias":
        t.storage_id = "other"
    elif fault == "dtype":
        t.compute_dtype.value = "FP32"
    elif fault == "source":
        tensors["layer23.kv_concat.out"].consumers.append("other")
    elif fault == "user":
        t.consumers = ["layer0.cache_append"]
    elif fault == "shape":
        t.shape.value = [576]
    elif fault == "spec":
        specs[key] = replace(specs[key], inputs=("layer0.kv_concat.out",))
    elif fault == "extra":
        nodes["other"] = Obj(support="unsupported")
    elif fault == "read":
        regions[key][0].value = 1152
    elif fault == "write":
        regions["phase.metadata.addressing"][1].known_subtotal = 60
    else:
        regions["layer23.cache_read"][0].known_subtotal -= 4
    with pytest.raises(ValueError):
        apply_mla_identities(*args)
    assert all(n.support == "unsupported" for n in nodes.values())
