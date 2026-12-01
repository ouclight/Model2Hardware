from copy import deepcopy

import pytest
from pydantic import ValidationError

from model2hardware.contracts import Artifact


def test_unknown_operator_retained(payload):
    node = payload["ir"]["nodes"][-1]
    node.update(operator="unresolved.operation", support="unsupported", unsupported_reason="待展开")
    artifact = Artifact.model_validate(payload)
    assert len(artifact.ir.nodes) == 5
    assert artifact.ir.nodes[-1].unsupported_reason == "待展开"
    node["unsupported_reason"] = None
    with pytest.raises(ValidationError):
        Artifact.model_validate(payload)


@pytest.mark.parametrize("collection", ["nodes", "tensors", "storages"])
def test_duplicate_ids(payload, collection):
    payload["ir"][collection].append(deepcopy(payload["ir"][collection][0]))
    with pytest.raises(ValidationError, match="duplicate"):
        Artifact.model_validate(payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("storage_id", "missing"),
        ("producer", "missing"),
        ("producer", "linear"),
        ("consumers", ["missing"]),
        ("consumers", ["linear"]),
        ("consumers", ["matmul", "matmul"]),
    ],
)
def test_bad_tensor_reference(payload, field, value):
    payload["ir"]["tensors"][0][field] = value
    with pytest.raises(ValidationError):
        Artifact.model_validate(payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("parent_id", "missing"),
        ("parent_id", "decode"),
        ("parent_id", None),
        ("operator", None),
        ("layer_indices", [0]),
    ],
)
def test_bad_hierarchy(payload, field, value):
    payload["ir"]["nodes"][-1][field] = value
    with pytest.raises(ValidationError):
        Artifact.model_validate(payload)


def test_hierarchy_cycle(payload):
    module = payload["ir"]["nodes"][-2]
    module["parent_id"] = "linear"
    with pytest.raises(ValidationError, match="cycle in hierarchy"):
        Artifact.model_validate(payload)


def test_data_and_control_dependencies_combined(payload):
    ir = payload["ir"]
    second = deepcopy(ir["nodes"][-1])
    second["id"] = "op2"
    ir["nodes"].append(second)
    ir["tensors"][-1]["consumers"] = ["op2"]
    Artifact.model_validate(payload)
    ir["dependencies"] = [{"before": "op2", "after": "matmul", "reason": "测试回边"}]
    with pytest.raises(ValidationError, match="cycle in operator"):
        Artifact.model_validate(payload)


def test_cross_layer_edges_survive_grouping(payload):
    ir = payload["ir"]
    for index, new_id, parent in [
        (2, "layer1", "decode"),
        (3, "module1", "layer1"),
        (4, "op1", "module1"),
    ]:
        node = deepcopy(ir["nodes"][index])
        node.update(id=new_id, parent_id=parent)
        if index == 2:
            node["layer_indices"] = [1]
        ir["nodes"].append(node)
    ir["tensors"][-1]["consumers"] = ["op1"]
    artifact = Artifact.model_validate(payload)
    assert artifact.ir.tensors[-1].consumers == ["op1"]
    ir["nodes"][-3]["layer_indices"] = [0]
    with pytest.raises(ValidationError, match="overlapping layer groups"):
        Artifact.model_validate(payload)


def test_state_input_output_can_alias_without_cycle(payload):
    ir = payload["ir"]
    ir["tensors"][0]["role"] = "state_input"
    ir["tensors"][-1].update(role="state_output", storage_id="sx")
    ir["storages"][0]["category"] = "persistent_state"
    artifact = Artifact.model_validate(payload)
    assert artifact.ir.tensors[0].storage_id == artifact.ir.tensors[-1].storage_id
    ir["tensors"][-1]["consumers"] = ["matmul"]
    with pytest.raises(ValidationError, match="cycle in operator"):
        Artifact.model_validate(payload)


def test_external_tensor_cannot_have_producer(payload):
    payload["ir"]["tensors"][0]["producer"] = "matmul"
    with pytest.raises(ValidationError, match="no producer"):
        Artifact.model_validate(payload)


def test_internal_tensor_needs_producer(payload):
    payload["ir"]["tensors"][-1]["producer"] = None
    with pytest.raises(ValidationError, match="require one"):
        Artifact.model_validate(payload)


def test_scenario_identity(payload):
    payload["scenario"]["id"] = "another"
    with pytest.raises(ValidationError, match="scenario id must match"):
        Artifact.model_validate(payload)


@pytest.mark.parametrize(
    "before,after", [("missing", "matmul"), ("linear", "matmul"), ("matmul", "matmul")]
)
def test_bad_explicit_dependencies(payload, before, after):
    payload["ir"]["dependencies"] = [{"before": before, "after": after, "reason": "无效测试边"}]
    with pytest.raises(ValidationError):
        Artifact.model_validate(payload)


def test_non_layer_module_allowed(payload):
    payload["ir"]["nodes"][-2]["parent_id"] = "decode"
    payload["ir"]["nodes"].pop(2)
    Artifact.model_validate(payload)


def test_storage_capacity_unit(payload):
    payload["ir"]["storages"][0]["capacity"]["unit"] = "FLOPs"
    with pytest.raises(ValidationError, match="capacity unit must be B"):
        Artifact.model_validate(payload)
