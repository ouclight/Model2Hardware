from copy import deepcopy

from model2hardware.contracts import Artifact
from model2hardware.presentation import build_presentation


def test_lightweight_search_indexes_are_complete_and_have_no_metrics(payload):
    orphan = deepcopy(payload["ir"]["storages"][0])
    orphan["id"] = "orphan"
    payload["ir"]["storages"].append(orphan)
    view = build_presentation(Artifact.model_validate(payload))
    for kind in ("node", "tensor", "storage"):
        assert set(view.records["search_" + kind]) == set(view.records[kind])
        assert all("metrics" not in row for row in view.records["search_" + kind].values())
    assert view.records["search_node"]["matmul"]["operator"] == "linalg.matmul"
    assert view.records["search_node"]["matmul"]["parent_id"] == "linear"
    assert view.records["search_tensor"]["x"]["owner_id"] == "matmul"
    assert view.records["search_storage"]["orphan"]["orphan"] is True
    assert view.records["search_storage"]["sx"]["orphan"] is False
    assert view.index["layers"] == [{"id": "layer0", "label": "合成层 0", "indices": ["0"]}]


def test_container_boundary_is_distinct_from_direct_io(payload):
    view = build_presentation(Artifact.model_validate(payload))
    node = view.records["node"]["linear"]
    assert node["input_tensor_ids"] == []
    assert node["output_tensor_ids"] == []
    assert node["boundary_input_tensor_ids"] == ["w", "x"]
    assert node["boundary_output_tensor_ids"] == ["y"]
    assert view.records["node"]["matmul"]["input_tensor_ids"] == ["w", "x"]
    assert view.records["node"]["matmul"]["boundary_input_tensor_ids"] == []


def test_internal_tensor_not_exposed_as_container_boundary(payload):
    payload["ir"]["nodes"].append({**payload["ir"]["nodes"][-1], "id": "other"})
    payload["ir"]["tensors"][-1]["consumers"] = ["other"]
    view = build_presentation(Artifact.model_validate(payload))
    assert "y" not in view.records["node"]["linear"]["boundary_output_tensor_ids"]
    assert "y" not in view.records["node"]["linear"]["boundary_input_tensor_ids"]
    assert view.records["node"]["other"]["input_tensor_ids"] == ["y"]


def test_descendant_bindings_deduplicate_without_changing_direct_ownership(payload):
    payload["ir"]["nodes"].append({**payload["ir"]["nodes"][-1], "id": "other"})
    payload["runtime_bindings"] = [
        {
            "node_ids": ["matmul", "other"],
            "framework": "vllm",
            "version": "0.34.0",
            "commit": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
            "status": "unresolved",
            "symbols": [],
            "primitives": [],
            "conditions": {"backend": {"value": None, "reason": "未确认"}},
            "reason": "合成静态对照，不是运行结果",
            "evidence": payload["ir"]["nodes"][0]["evidence"],
        }
    ]
    artifact = Artifact.model_validate(payload)
    view = build_presentation(artifact)
    assert view.records["node"]["linear"]["binding_ids"] == []
    assert view.records["node"]["linear"]["descendant_binding_ids"] == ["binding-00000000"]
    assert view.records["node"]["matmul"]["binding_ids"] == ["binding-00000000"]
    assert view.records["node"]["matmul"]["descendant_binding_ids"] == []
    assert view.records["binding"]["binding-00000000"]["conditions"]["backend"]["value"] is None


def test_search_keeps_scalar_unknown_shapes_and_unused_tensor(payload):
    payload["ir"]["tensors"][0]["shape"] = {"value": [], "reason": None}
    payload["ir"]["tensors"][1]["shape"] = {"value": None, "reason": "未知 shape"}
    payload["ir"]["tensors"][1]["consumers"] = []
    view = build_presentation(Artifact.model_validate(payload))
    assert view.records["search_tensor"]["w"]["owner_id"] is None
    assert view.records["tensor"]["x"]["shape"]["value"] == []
    assert view.records["tensor"]["w"]["shape"]["value"] is None
