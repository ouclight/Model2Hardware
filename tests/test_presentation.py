from copy import deepcopy

import pytest

from model2hardware.contracts import Artifact
from model2hardware.presentation import (
    EDGE_LIMIT,
    PAGE_SIZE,
    EvidencePool,
    _layout,
    build_presentation,
)


def expand(value, evidence):
    if isinstance(value, dict):
        if set(value) == {"evidence_ref"}:
            return evidence[value["evidence_ref"]]
        return {key: expand(item, evidence) for key, item in value.items()}
    if isinstance(value, list):
        return [expand(item, evidence) for item in value]
    return value


def exact_numbers(value):
    if isinstance(value, dict):
        return {key: exact_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [exact_numbers(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return str(value)
    return value


def test_all_records_reversible_and_input_not_mutated(payload):
    artifact = Artifact.model_validate(payload)
    before = artifact.model_dump(mode="json")
    view = build_presentation(artifact)
    evidence = view.records["evidence"]
    assert len(view.records["node"]) == 5
    for node in artifact.ir.nodes:
        assert expand(view.records["node"][node.id]["node"], evidence) == exact_numbers(
            node.model_dump(mode="json")
        )
    for tensor in artifact.ir.tensors:
        assert expand(view.records["tensor"][tensor.id], evidence) == exact_numbers(
            tensor.model_dump(mode="json")
        )
    for storage in artifact.ir.storages:
        assert expand(view.records["storage"][storage.id]["storage"], evidence) == exact_numbers(
            storage.model_dump(mode="json")
        )
    assert view.index["summary"]["analysis"] is None
    assert view.records["binding"] == {}
    assert view.index["summary"]["semantic_coverage"] == "not_verified"
    assert view.index["summary"]["device_recommendation"]["status"] == "unavailable"
    assert build_presentation(artifact) == view
    assert artifact.model_dump(mode="json") == before


def test_evidence_full_content_deduplication(payload):
    pool = EvidencePool()
    evidence = payload["ir"]["nodes"][0]["evidence"][0]
    first = pool.encode(evidence)
    assert pool.encode(deepcopy(evidence)) == first
    changed = {**evidence, "assumptions": ["different assumption"]}
    assert pool.encode(changed) != first
    assert len(pool.records) == 2


@pytest.mark.parametrize("status", ["known", "unknown", "incomplete", "unsupported"])
def test_statuses_zero_subtotal_precision_and_large_integers(payload, status):
    metric = deepcopy(payload["ir"]["storages"][0]["capacity"])
    metric.update(
        value=0 if status == "known" else None,
        status=status,
        reason=None if status == "known" else "尚不支持",
        known_subtotal=0 if status == "incomplete" else None,
    )
    large = 2**53 + 1
    payload["ir"]["tensors"][0]["shape"]["value"] = [1, large]
    payload["ir"]["storages"][0]["capacity"]["value"] = large
    payload["analysis"] = {
        "formula_version": "synthetic-test",
        "completeness": "partial",
        "metrics": [
            {
                "node_id": "matmul",
                "name": "resident_capacity",
                "precision": {"value": precision, "reason": None},
                "metric": metric,
            }
            for precision in ("BF16", "FP32")
        ],
    }
    view = build_presentation(Artifact.model_validate(payload))
    assert view.records["tensor"]["x"]["shape"]["value"] == ["1", str(large)]
    assert view.records["storage"]["sx"]["storage"]["capacity"]["value"] == str(large)
    metrics = view.records["node"]["matmul"]["metrics"]
    assert len(metrics) == 2
    assert {item["precision"]["value"] for item in metrics} == {"BF16", "FP32"}
    assert metrics[0]["metric"]["status"] == status
    assert metrics[0]["metric"]["value"] == ("0" if status == "known" else None)
    assert metrics[0]["metric"]["known_subtotal"] == ("0" if status == "incomplete" else None)


def test_unsupported_orphan_storage_and_alias_retained(payload):
    payload["ir"]["nodes"][-1].update(support="unsupported", unsupported_reason="未支持")
    orphan = deepcopy(payload["ir"]["storages"][0])
    orphan["id"] = "orphan"
    payload["ir"]["storages"].append(orphan)
    payload["ir"]["tensors"][0]["role"] = "state_input"
    payload["ir"]["tensors"][-1].update(role="state_output", storage_id="sx")
    view = build_presentation(Artifact.model_validate(payload))
    assert view.records["storage"]["orphan"]["tensor_ids"] == []
    assert view.records["storage"]["sx"]["tensor_ids"] == ["x", "y"]
    assert view.index["summary"]["counts"]["unsupported_operators"] == "1"
    assert view.records["node"]["matmul"]["node"]["unsupported_reason"] == "未支持"
    assert not view.records["view"]["linear"]["projection_cycle"]


def test_cross_layer_fanout_control_and_boundary(payload):
    ir = payload["ir"]
    for index, key, parent in [
        (2, "layer1", "decode"),
        (3, "linear1", "layer1"),
        (4, "op1", "linear1"),
        (4, "op2", "linear1"),
    ]:
        node = deepcopy(ir["nodes"][index])
        node.update(id=key, parent_id=parent)
        if index == 2:
            node["layer_indices"] = [1]
        ir["nodes"].append(node)
    ir["tensors"][-1]["consumers"] = ["op1", "op2"]
    ir["dependencies"] = [{"before": "op1", "after": "op2", "reason": "顺序"}]
    view = build_presentation(Artifact.model_validate(payload))
    relations = list(view.records["relation"].values())
    assert {r["after"] for r in relations if r.get("tensor_id") == "y"} == {"op1", "op2"}
    assert any(r["kind"] == "control" and r["reason"] == "顺序" for r in relations)
    edges = view.records["view"]["decode"]["edges"]
    crossing = [e for e in edges if e["before"] == "layer0" and e["after"] == "layer1"]
    assert len(crossing) == 1 and len(crossing[0]["relation_ids"]) == 2
    assert any(e["before"] is None for e in view.records["view"]["linear1"]["edges"])


def test_projection_cycle_is_not_a_leaf_dag_error(payload):
    ir = payload["ir"]
    module = deepcopy(ir["nodes"][-2])
    module["id"] = "module2"
    ir["nodes"].append(module)
    op = deepcopy(ir["nodes"][4])
    op.update(id="op2", parent_id="module2")
    ir["nodes"].append(op)
    op3 = deepcopy(ir["nodes"][4])
    op3["id"] = "op3"
    ir["nodes"].append(op3)
    ir["dependencies"] = [
        {"before": "matmul", "after": "op2", "reason": "A1→B"},
        {"before": "op2", "after": "op3", "reason": "B→A2"},
    ]
    view = build_presentation(Artifact.model_validate(payload)).records["view"]["layer0"]
    assert view["projection_cycle"]
    assert {(e["before"], e["after"]) for e in view["edges"] if e["kind"] == "control"} == {
        ("linear", "module2"),
        ("module2", "linear"),
    }


def test_paging_and_drawing_limit_do_not_change_graph(payload):
    template = payload["ir"]["nodes"][-1]
    for i in range(220):
        payload["ir"]["nodes"].append({**template, "id": f"op-{i:03}"})
    artifact = Artifact.model_validate(payload)
    view = build_presentation(artifact).records["view"]["linear"]
    assert len(view["pages"]) == 2
    assert max(len(p["node_ids"]) for p in view["pages"]) == PAGE_SIZE
    assert sum(len(p["node_ids"]) for p in view["pages"]) == 221
    edges = [{"before": "a", "after": None} for _ in range(EDGE_LIMIT + 9)]
    layout = _layout(["a"], edges)
    assert len(layout["pages"][0]["edge_indices"]) == EDGE_LIMIT
    assert layout["pages"][0]["omitted_drawing_edges"] == 9
    assert len(edges) == EDGE_LIMIT + 9


def test_non_layer_module_stays_under_phase(payload):
    payload["ir"]["nodes"][-2]["parent_id"] = "decode"
    payload["ir"]["nodes"].pop(2)
    view = build_presentation(Artifact.model_validate(payload))
    assert view.index["nodes"]["decode"]["children"] == ["linear"]


def test_empty_unused_tensor_still_has_relation(payload):
    payload["ir"]["tensors"][0]["consumers"] = []
    view = build_presentation(Artifact.model_validate(payload))
    assert any(
        r == {"before": None, "after": None, "kind": "data", "tensor_id": "x"}
        for r in view.records["relation"].values()
    )


@pytest.mark.parametrize("status", ["conditional", "unresolved", "unsupported"])
def test_static_binding_conditions_and_multi_node_lookup(payload, status):
    binding = {
        "node_ids": ["linear", "matmul"],
        "framework": "vllm",
        "version": "0.34.0",
        "commit": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
        "status": status,
        "symbols": ["synthetic.static_symbol"],
        "primitives": ["synthetic.collective"],
        "conditions": {"backend": {"value": None, "reason": "测试中未知"}},
        "reason": "合成静态绑定，不是执行证据",
        "evidence": payload["scenario"]["evidence"],
    }
    payload["runtime_bindings"] = [binding]
    view = build_presentation(Artifact.model_validate(payload))
    for node_id in binding["node_ids"]:
        assert view.records["node"][node_id]["binding_ids"] == ["binding-00000000"]
    assert expand(view.records["binding"]["binding-00000000"], view.records["evidence"]) == binding


@pytest.mark.parametrize("value", [None, []])
def test_unknown_and_scalar_shape_are_not_conflated(payload, value):
    payload["ir"]["tensors"][0]["shape"] = {
        "value": value,
        "reason": "未知" if value is None else None,
    }
    view = build_presentation(Artifact.model_validate(payload))
    assert view.records["tensor"]["x"]["shape"] == payload["ir"]["tensors"][0]["shape"]


def test_layout_flows_vertically_by_dependency_rank():
    edges = [{"before": "a", "after": "b", "kind": "data", "relation_ids": []}]
    positions = _layout(["a", "b"], edges)["pages"][0]["positions"]
    assert positions["b"]["y"] > positions["a"]["y"]
    assert positions["a"]["x"] == positions["b"]["x"]


def test_wide_rank_wraps_instead_of_one_horizontal_line():
    children = [f"n{i}" for i in range(8)]
    positions = _layout(children, [])["pages"][0]["positions"]
    assert positions["n0"]["y"] == positions["n5"]["y"]
    assert positions["n6"]["y"] > positions["n0"]["y"]
