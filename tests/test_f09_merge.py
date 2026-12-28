"""F09-C conditional merge, aliasing and ownership checks on small independent cases."""

from collections import Counter
from pathlib import Path

import pytest

from evals.m2.audit_f09_merge import PHASE, check_row, consumer, credits, proof, sources


def test_pinned_evidence():
    assert sources(Path("sources"))["torch"] == "2b3ec34829036a65cd9d1398ea72a0167dc37470"


@pytest.mark.parametrize(
    ("i", "read", "write"),
    [
        (1, 43008, 28672),
        (11, 43008, 43008),
        (12, 57344, 28672),
        (83, 129024, 43008),
        (92, 143360, 28672),
    ],
)
def test_owner_payload(i, read, write):
    assert credits(i) == (read, write)
    assert consumer(i).endswith("final_attnres" if i == 92 else f"layer.{i + 1:03d}.pre_attention")


def chain():
    return dict(
        layer_index=92,
        node_id=PHASE + ".layer.092.ffn",
        consumer=PHASE + ".final_attnres",
        conditional_argument_types_complete=True,
        conditional_delta_dtype="BF16",
        baseline_delta_dtype=None,
        selected=False,
        blockers=[],
        stages=[
            dict(stage=k, storage_dtype="BF16", compute_dtype=None, accumulation_dtype=None)
            for k in [
                "pre_ffn",
                "latent_down",
                "prepare",
                "expert_gemm1_destination",
                "situ_destination",
                "expert_gemm2_destination",
                "moe_sum",
                "finalize",
                "latent_norm",
                "latent_up",
                "shared",
                "shared_routed_merge",
                "attnres_delta",
            ]
        ],
    )


@pytest.mark.parametrize(
    "fault", ["shared", "latent_up", "prepare", "selected", "blocker", "consumer", "compute"]
)
def test_f01_rejects_missing_producer_or_wrong_case(fault):
    row = chain()
    proof(row, 92)
    if fault == "selected":
        row["selected"] = True
    elif fault == "blocker":
        row["blockers"] = ["autocast"]
    elif fault == "consumer":
        row["consumer"] = PHASE + ".layer.093.pre_attention"
    elif fault == "compute":
        row["stages"][-2]["compute_dtype"] = "BF16"
    else:
        next(s for s in row["stages"] if s["stage"] == fault)["storage_dtype"] = None
    with pytest.raises(ValueError):
        proof(row, 92)


@pytest.mark.parametrize(
    "fault",
    [
        "alias",
        "shape",
        "extra",
        "input",
        "last",
        "double",
        "missing",
        "dtype",
        "capacity",
        "resident",
        "residual",
    ],
)
def test_last_merge(fault):
    layer = PHASE + ".layer.092."
    merge = layer + "ffn.merge"
    update = layer + "residual.add"
    owner = PHASE + ".final_attnres.cast_back"
    a, b = [layer + "ffn." + k for k in ("routed_up_proj", "shared.down_proj")]
    nodes = {
        a: {"operator": "matmul"},
        b: {"operator": "matmul"},
        merge: {"operator": "add"},
        update: {"operator": "elementwise_add"},
    }
    inputs = {
        merge: {a + ".out", b + ".out"},
        update: {merge + ".out", "prefix"},
        PHASE + ".final_attnres.sources": {update + ".out"},
    }
    tensors = {}
    stores = {}
    metrics = {}
    aliases = Counter()
    for src in (a, b, merge):
        sid = src + ".out.storage"
        aliases[sid] = 1
        stores[sid] = dict(
            category="activation", capacity=dict(status="unknown", value=None, known_subtotal=None)
        )
        tensors[src + ".out"] = dict(
            id=src + ".out",
            storage_id=sid,
            role="intermediate",
            producer=src,
            consumers=[update if src == merge else merge],
            shape=dict(value=[1, 1, 7168]),
            **{
                k: dict(value=None)
                for k in ("storage_dtype", "stored_shape", "compute_dtype", "accumulation_dtype")
            },
        )
    for name, value in [("flops", 7168), ("macs", 0), ("resident_capacity", 0)]:
        metrics[merge, name] = dict(status="known", value=value)
    for node, direction, size in [
        (a, "write", 14336),
        (b, "write", 14336),
        (merge, "read", 28672),
        (merge, "write", 14336),
        (owner, "read", 143360),
        (owner, "write", 28672),
        (update, "read", None),
        (update, "write", None),
    ]:
        metrics[node, "logical_" + direction] = dict(
            status="unknown" if size is None else "incomplete",
            unit="B",
            value=None,
            known_subtotal=size,
        )
    args = 92, nodes, tensors, stores, inputs, aliases, metrics
    row = check_row(*args)
    assert row["conditional_stored_shape"] == [1, 7168]
    assert row["conditional_payload_B"] == 14336 and row["simultaneous_three_rows_B"] == 43008
    out = tensors[merge + ".out"]
    if fault == "alias":
        aliases[out["storage_id"]] += 1
    elif fault == "extra":
        out["consumers"].append("extra")
    elif fault == "shape":
        out["shape"]["value"] = [1, 7168]
    elif fault == "input":
        inputs[merge].remove(a + ".out")
    elif fault == "last":
        inputs[PHASE + ".final_attnres.sources"].clear()
    elif fault == "double":
        metrics[merge, "logical_write"]["known_subtotal"] *= 2
    elif fault == "missing":
        metrics[owner, "logical_read"]["known_subtotal"] -= 14336
    elif fault == "dtype":
        out["storage_dtype"]["value"] = "FP32"
    elif fault == "capacity":
        stores[out["storage_id"]]["category"] = "weight"
    elif fault == "resident":
        metrics[merge, "resident_capacity"]["value"] = 14336
    else:
        metrics[update, "logical_read"]["known_subtotal"] = 14336
    with pytest.raises(ValueError):
        check_row(*args)
