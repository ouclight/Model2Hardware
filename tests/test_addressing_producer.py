"""F06-I03: single-row producers, strict ownership and incomplete metrics."""

from types import SimpleNamespace as Obj

import pytest

from model2hardware import addressing_producer as producer
from model2hardware.runtime_profile import HYBRID_PROFILE, WEIGHTS_PROFILE, load_runtime_baseline

PHASE = "test.decode"
MODULE = PHASE + ".metadata"
OWNER = MODULE + ".addressing"


def inputs(history):
    roots = [f"{PHASE}.layer.{i:03d}.attention" for i in range(93)]
    mla = tuple(root for i, root in enumerate(roots) if i % 4 == 3 or i == 92)
    cache = Obj(history=history, profile=load_runtime_baseline(HYBRID_PROFILE), roots=mla)
    consumers = [r + (".cache_append" if r in mla else ".convolution.window") for r in roots]
    nodes = {key: Obj(id=key) for key in consumers}
    nodes[OWNER] = Obj(
        id=OWNER,
        parent_id=MODULE,
        kind="operator",
        operator="unexpanded.cache_addressing",
        support="unsupported",
        unsupported_reason="before",
        label="before",
        evidence=[Obj(explanation="before")],
    )
    tensors = {}
    for name in ("position", "length", "addressing"):
        key = f"{MODULE}.{name}"
        tensors[key + ".out"] = Obj(
            id=key + ".out", producer=key, consumers=consumers if key == OWNER else [OWNER]
        )
    return cache, nodes, tensors, set()


@pytest.mark.parametrize(
    "history,read,write",
    [
        (0, 100, 60),
        (4096, 100, 60),
        (5758, 100, 60),
        (5759, 100, 60),
        (5760, 104, 64),
        (5761, 104, 64),
        (8192, 104, 64),
        (11519, 104, 64),
        (11520, 108, 68),
    ],
)
def test_production_only(history, read, write):
    args = inputs(history)
    result = producer.compile_producer(PHASE, *args)
    assert set(result) == {OWNER}
    node = args[1][OWNER]
    assert node.support == "unsupported" and node.unsupported_reason == producer.REASON
    assert node.evidence[0].explanation == producer.REASON
    for metric, size, fields in zip(result[OWNER], [read, write], [10, 4], strict=True):
        assert metric.unit == "B" and metric.status == "incomplete"
        assert metric.value is None and metric.known_subtotal == size
        assert metric.reason == producer.REASON and metric.formula_ref == producer.FORMULA
        assert metric.evidence.status == "conditional"
        assert len(metric.evidence.assumptions[2:]) == fields
    args[3].update(result)
    with pytest.raises(ValueError):
        producer.compile_producer(PHASE, *args)


@pytest.mark.parametrize(
    "fault",
    [
        "profile",
        "negative",
        "bool",
        "occupied",
        "represented",
        "operator",
        "parent",
        "missing",
        "output",
        "extra",
        "length",
        "position",
        "consumers",
        "duplicate",
        "roots",
    ],
)
def test_invalid_boundary(fault):
    cache, nodes, tensors, occupied = inputs(4096)
    node = nodes[OWNER]
    out = tensors[OWNER + ".out"]
    if fault == "profile":
        cache.profile = load_runtime_baseline(WEIGHTS_PROFILE)
    elif fault == "negative":
        cache.history = -1
    elif fault == "bool":
        cache.history = True
    elif fault == "occupied":
        occupied.add(OWNER)
    elif fault == "represented":
        node.support = "represented"
    elif fault == "operator":
        node.operator = "identity"
    elif fault == "parent":
        node.parent_id = PHASE
    elif fault == "missing":
        nodes.pop(OWNER)
    elif fault == "output":
        out.producer = None
    elif fault == "extra":
        tensors["extra"] = Obj(id="extra", producer=OWNER, consumers=[])
    elif fault == "length":
        tensors.pop(MODULE + ".length.out")
    elif fault == "position":
        tensors[MODULE + ".position.out"].producer = "other"
    elif fault == "consumers":
        nodes.pop(out.consumers[0])
    elif fault == "duplicate":
        out.consumers[-1] = out.consumers[0]
    else:
        cache.roots = cache.roots[:-1]
    with pytest.raises(ValueError):
        producer.compile_producer(PHASE, cache, nodes, tensors, occupied)
    assert node.label == "before"


@pytest.mark.parametrize("fault", ["duplicate", "missing", "size", "credited", "owner"])
def test_invalid_field_charge(monkeypatch, fault):
    rows = producer.producer_rows(OWNER, 4, 4)
    if fault == "duplicate":
        rows[0] = rows[1]
    elif fault == "missing":
        rows.pop()
    elif fault == "size":
        rows[0]["size_bytes"] += 4
    elif fault == "credited":
        rows[-1]["credited_bytes"] = 32
    else:
        rows[-1]["owner"] = "other"
    monkeypatch.setattr(producer, "producer_rows", lambda *_: rows)
    with pytest.raises(ValueError):
        producer.compile_producer(PHASE, *inputs(4096))
