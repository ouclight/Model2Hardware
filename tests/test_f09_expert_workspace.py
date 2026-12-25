"""F09-G checks for interleaved expert rows, workspace lifetimes and IR ownership."""

import pytest

from evals.m2.audit_f09_expert_workspace import PHASE, check_layer, check_layout, plan, rows
from tests.test_f09_remaining import metric


def test_active_bytes_and_reuse():
    spans = rows()
    windows = plan()
    check_layout(windows, spans)
    assert len(spans) == 32
    for role in ("gate", "up"):
        assert (
            sum(s["local_end_B"] - s["local_start_B"] for s in spans if s["role"] == role) == 98304
        )
    assert spans[1]["local_start_B"] == 6144 and spans[2]["local_start_B"] == 12288
    gemm1, activation, gemm2 = windows
    assert gemm2["start_B"] == gemm1["start_B"] == 114688
    assert gemm1["end_B"] - gemm2["end_B"] == 81920
    assert activation["end_B"] <= gemm1["start_B"]
    assert gemm1["stop_operation"] == gemm2["start_operation"]


@pytest.mark.parametrize(
    "fault",
    [
        "early",
        "late",
        "copy",
        "offset",
        "padding",
        "bounds",
        "swap",
        "gap",
        "overlap",
        "flat",
        "missing",
    ],
)
def test_invalid_reuse(fault):
    windows, spans = plan(), rows()
    if fault == "early":
        windows[2]["start_operation"] = 1
    elif fault == "late":
        windows[0]["stop_operation"] = 3
    elif fault == "copy":
        windows.append(
            dict(
                view="copy",
                workspace="workspace13",
                start_operation=3,
                stop_operation=5,
                start_B=0,
                end_B=7168,
            )
        )
    elif fault == "offset":
        windows[1]["start_B"] = 256
    elif fault == "padding":
        spans[1]["manager_start_B"] += 256
    elif fault == "bounds":
        windows[2]["end_B"] = 311297
    elif fault == "swap":
        spans[31]["role"] = "gate"
    elif fault == "gap":
        spans[30]["local_end_B"] -= 2
    elif fault == "overlap":
        spans[30]["local_end_B"] += 2
    elif fault == "flat":
        spans[1]["local_start_B"] = 98304
    else:
        spans.pop()
    with pytest.raises(ValueError):
        check_layout(windows, spans)


BASE = PHASE + ".layer.092.ffn.selected_experts."


def fixture():
    ts, stores, aliases, inputs, metrics, nodes = {}, {}, {}, {}, {}, {}
    ids = PHASE + ".layer.092.ffn.router.topk"
    nodes[ids] = "topk_indices"
    ts[ids + ".out"] = dict(
        producer=ids, shape=dict(value=[1, 1, 16]), storage_dtype=dict(value="INT32")
    )
    ts[BASE + "weight_view.out"] = dict(storage_dtype=dict(value="FP32"))
    for role in ("gate", "up", "down"):
        down = role == "down"
        k, n = (3072, 3584) if down else (3584, 3072)
        key = BASE + role + "_proj"
        gather = BASE + role + "_gather"
        fmt = BASE + role + "_format"
        bank = BASE + role + "_bank"
        nodes[gather] = "gather_weights"
        nodes[fmt] = "mxfp4_group_decode"
        nodes[key] = "expert_batched_matmul"
        ts[bank] = dict(
            id=bank,
            storage_id=BASE + ("w2" if down else "w13") + "_weight.storage",
            shape=dict(value=[896, k, n]),
            consumers=[gather],
        )
        inputs[gather] = {ids + ".out", bank}
        ts[gather + ".out"] = dict(consumers=[fmt])
        ts[fmt + ".out"] = dict(shape=dict(value=[16, k, n]), consumers=[key])
        inputs[key] = {fmt + ".out", BASE + ("situ.cast_back.out" if down else "dispatch.out")}
        metrics[gather, "logical_read"] = metric(93585408)
        metrics[key, "macs"] = metric(176160768, True)
        ts[key + ".out"] = dict(
            producer=key,
            role="intermediate",
            shape=dict(value=[1, 1, 16, n]),
            consumers=[BASE + ("weighted" if down else "situ." + role + "_float")],
            accumulation_dtype=dict(value="FP32"),
            compute_dtype=dict(value="BF16"),
        )
    inputs[BASE + "weighted"] = {BASE + "weight_view.out", BASE + "down_proj.out"}
    for role, dims in [
        ("weighted", [16, 3584]),
        ("combine", [3584]),
        ("situ.cast_back", [16, 3072]),
    ]:
        ts[BASE + role + ".out"] = dict(producer=BASE + role, shape=dict(value=[1, 1, *dims]))
    ts[BASE + "weighted.out"]["consumers"] = [BASE + "combine"]
    for role, r, w in [
        ("gate_proj", 7168, 196608),
        ("up_proj", None, None),
        ("situ.cast_back", 196608, 98304),
        ("down_proj", 98304, 114688),
        ("weighted", None, None),
        ("combine", 114688, 7168),
    ]:
        tid = BASE + role + ".out"
        sid = tid + ".storage"
        ts[tid].update(
            id=tid, storage_id=sid, storage_dtype=dict(value=None), stored_shape=dict(value=None)
        )
        aliases[sid] = {tid}
        stores[sid] = dict(category="activation", capacity=dict(status="unknown"))
        metrics[BASE + role, "logical_read"] = metric(r)
        metrics[BASE + role, "logical_write"] = metric(w)
    return ts, stores, aliases, inputs, metrics, nodes


def test_candidate_views():
    gate, up, down = check_layer(92, *fixture())
    assert gate["candidate_storage"] == up["candidate_storage"] == BASE + "gate_up_proj.out.storage"
    assert gate["write_owner"] == up["write_owner"] == BASE + "gate_proj"
    assert gate["stride_B"] == up["stride_B"] == 12288
    assert (gate["offset_B"], up["offset_B"]) == (0, 6144)
    assert down["conditional_dtype"] is down["candidate_storage"] is None
    assert down["write_boundary"] == BASE + "weighted.out"


@pytest.mark.parametrize(
    "fault",
    [
        "double",
        "bank",
        "route",
        "charge",
        "dtype",
        "collision",
        "alias",
        "weighted",
        "consumer",
        "owner",
        "format",
    ],
)
def test_reject_invalid_binding(fault):
    args = fixture()
    ts, stores, aliases, inputs, metrics, nodes = args
    if fault == "double":
        metrics[BASE + "up_proj", "logical_write"] = metric(98304)
    elif fault == "bank":
        ts[BASE + "up_bank"]["storage_id"] = BASE + "w2_weight.storage"
    elif fault == "route":
        inputs[BASE + "up_gather"] = {BASE + "up_bank"}
    elif fault == "charge":
        metrics[BASE + "gate_gather", "logical_read"] = metric(93585407)
    elif fault == "dtype":
        ts[BASE + "down_proj.out"]["storage_dtype"]["value"] = "BF16"
    elif fault == "collision":
        stores[BASE + "gate_up_proj.out.storage"] = {}
    elif fault == "alias":
        aliases[BASE + "gate_proj.out.storage"].add("extra")
    elif fault == "weighted":
        inputs[BASE + "weighted"].remove(BASE + "weight_view.out")
    elif fault == "consumer":
        ts[BASE + "up_proj.out"]["consumers"] = [BASE + "situ.gate_float"]
    elif fault == "owner":
        metrics[BASE + "weighted", "logical_write"] = metric(114688)
    else:
        nodes[BASE + "gate_format"] = "unsupported"
    with pytest.raises(ValueError):
        check_layer(92, *args)
