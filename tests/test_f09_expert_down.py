"""F09-L: independent checks of route order, data dependencies and unique charges."""

from pathlib import Path

import pytest

from evals.m2.audit_f09_expert_down import (
    ACCESS,
    PHASE,
    RUNTIME_COMMIT,
    SOURCES,
    check_layer,
    source_sites,
    spans,
)
from tests.test_f09_remaining import metric

F = PHASE + ".layer.001.ffn."
B = F + "selected_experts."
D, W, C = (B + x for x in ("down_proj", "weighted", "combine"))
R = F + "router.runtime_routing.out"
V = B + "weight_view.out"
IDS = F + "router.topk.out"


def test_slot_order():
    table = spans()
    assert len(table) == 16
    for i, row in enumerate(table):
        assert row["slot"] == i and row["weight_offset_B"] == 4 * i
        for bound, j in (("start", i), ("end", i + 1)):
            offset = 2 * 3584 * j
            assert row[f"local_{bound}_B"] == offset
            assert row[f"manager_{bound}_B"] == offset + 16 * 3584 * 2


@pytest.mark.parametrize(
    "idx,site",
    [
        (0, "mul_topk_weights_in_gemm2=not hooked"),
        (1, "c_type_id = vllm::kBFloat16.id()"),
        (2, "Cdtype::float2num(topk_weight_tmp)"),
        (2, "C[true_idx] = *reinterpret_cast<int4*>(sh_red_half2)"),
        (2, "__hmul2(sh_red_half2[a], topk_weight_score)"),
        (3, "float x = 0.f"),
        (3, "moe_sum_vec_dynamic_kernel<scalar_t, int32_t, false>"),
    ],
)
def test_source_drift(idx, site):
    files = [(Path("sources/runtimes/vllm") / RUNTIME_COMMIT / k).read_text() for k in SOURCES]
    assert len(source_sites(*files)) == 4
    files[idx] = files[idx].replace(site, "changed")
    with pytest.raises(ValueError):
        source_sites(*files)


def make_graph():
    ts, stores, aliases, inputs, metrics, nodes = {}, {}, {}, {}, {}, {}
    for tid, dtype, shape in (
        (IDS, "INT32", [1, 1, 16]),
        (R, "FP32", [1, 1, 16]),
        (V, "FP32", [1, 1, 16, 1]),
    ):
        ts[tid] = dict(
            shape=dict(value=shape),
            storage_dtype=dict(value=dtype),
            storage_id=(IDS if tid == IDS else R) + ".storage",
        )
    ts[V]["consumers"] = [W]
    aliases[R + ".storage"] = {R, V}
    inputs[B + "weight_view"] = {R}
    nodes[B + "weight_view"] = "reshape"
    inputs[B + "down_gather"] = {B + "down_bank", IDS}
    situ, fmt = B + "situ.cast_back.out", B + "down_format.out"
    ts[situ] = dict(consumers=[D], shape=dict(value=[1, 1, 16, 3072]))
    ts[fmt] = dict(consumers=[D], shape=dict(value=[16, 3072, 3584]))
    count = 16 * 3584
    for key, op, args, users, macs, flops, r, w in [
        (
            D,
            "expert_batched_matmul",
            {situ, fmt},
            [W],
            count * 3072,
            count * 3072 * 2,
            16 * 3072 * 2,
            count * 2,
        ),
        (W, "multiply", {D + ".out", V}, [C], 0, count, None, None),
        (
            C,
            "reduce_sum",
            {W + ".out", IDS},
            [F + "routed_norm.normalize", F + "routed_norm.square"],
            0,
            15 * 3584,
            count * 2,
            3584 * 2,
        ),
    ]:
        nodes[key] = op
        inputs[key] = args
        tid = key + ".out"
        sid = tid + ".storage"
        aliases[sid] = {tid}
        stores[sid] = dict(category="activation", capacity=dict(status="unknown"))
        ts[tid] = dict(
            producer=key,
            consumers=users,
            storage_id=sid,
            shape=dict(value=[1, 1, 3584] if key == C else [1, 1, 16, 3584]),
            storage_dtype=dict(value=None),
            stored_shape=dict(value=None),
            compute_dtype=dict(value="BF16" if key == D else None),
            accumulation_dtype=dict(value="FP32" if key == D else None),
        )
        metrics[key, "macs"] = metric(macs, True)
        metrics[key, "flops"] = dict(metric(flops, True), unit="FLOPs")
        metrics[key, "logical_read"] = dict(metric(r), formula_ref=ACCESS)
        metrics[key, "logical_write"] = dict(metric(w), formula_ref=ACCESS)
    return ts, stores, aliases, inputs, metrics, nodes


@pytest.fixture
def graph():
    return make_graph()


def test_single_charge(graph):
    r = check_layer(1, *graph)
    assert r["down_storage_dtype"] is None and r["write_owner"] == D
    assert r["weighted_dtype"] == r["combine_dtype"] == "BF16"
    assert r["combine_accumulator"] == "FP32"
    assert r["weighted_payload_B"] == 16 * r["combine_payload_B"] == 114688


@pytest.mark.parametrize(
    "fault",
    ["charge", "alias", "route", "index", "cast", "owner", "sum", "operand", "buffer", "width"],
)
def test_reject_drift(graph, fault):
    ts, stores, aliases, inputs, metrics, nodes = graph
    if fault == "charge":
        metrics[W, "logical_write"] = metric(114688)
    if fault == "alias":
        aliases[W + ".out.storage"].add(D + ".out")
    if fault == "route":
        ts[V]["storage_dtype"]["value"] = "BF16"
    if fault == "index":
        inputs[C].remove(IDS)
    if fault == "cast":
        ts[D + ".out"]["storage_dtype"]["value"] = "BF16"
    if fault == "owner":
        metrics[D, "logical_write"]["formula_ref"] = "other"
    if fault == "sum":
        nodes[C] = "multiply"
    if fault == "operand":
        inputs[W].remove(V)
    if fault == "buffer":
        stores[D + ".out.storage"]["capacity"]["status"] = "known"
    if fault == "width":
        ts[W + ".out"]["shape"]["value"][-1] = 3072
    with pytest.raises(ValueError):
        check_layer(1, *graph)
