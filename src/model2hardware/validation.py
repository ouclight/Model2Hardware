"""Structural checks only: no shape inference or model coverage certification."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from model2hardware.contracts import WorkloadIR


def _unique(values: list[str], label: str) -> set[str]:
    result = set(values)
    if len(result) != len(values):
        raise ValueError(f"duplicate {label} id")
    return result


def _acyclic(ids: set[str], edges: set[tuple[str, str]], label: str) -> None:
    indegree = dict.fromkeys(ids, 0)
    successors: dict[str, set[str]] = {key: set() for key in ids}
    for before, after in edges:
        successors[before].add(after)
        indegree[after] += 1
    ready = deque(sorted(key for key, degree in indegree.items() if degree == 0))
    visited = 0
    while ready:
        node_id = ready.popleft()
        visited += 1
        for successor in sorted(successors[node_id]):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    if visited != len(ids):
        raise ValueError(f"cycle in {label}")


def validate_graph(ir: WorkloadIR) -> None:
    node_ids = _unique([node.id for node in ir.nodes], "node")
    _unique([tensor.id for tensor in ir.tensors], "tensor")
    storage_ids = _unique([storage.id for storage in ir.storages], "storage")
    nodes = {node.id: node for node in ir.nodes}
    roots = [node for node in ir.nodes if node.parent_id is None]
    if len(roots) != 1 or roots[0].kind != "scenario":
        raise ValueError("hierarchy requires exactly one scenario root")
    allowed_parents = {
        "phase": {"scenario"},
        "layer_group": {"phase"},
        "module": {"phase", "layer_group", "module"},
        "operator": {"module"},
    }
    hierarchy: set[tuple[str, str]] = set()
    for node in ir.nodes:
        if node.parent_id is None:
            continue
        if node.parent_id not in node_ids:
            raise ValueError("missing hierarchy parent")
        if nodes[node.parent_id].kind not in allowed_parents.get(node.kind, set()):
            raise ValueError("invalid hierarchy level")
        hierarchy.add((node.parent_id, node.id))
    _acyclic(node_ids, hierarchy, "hierarchy")
    if sum(node.kind == "phase" for node in ir.nodes) != 1:
        raise ValueError("draft Decode graph requires exactly one phase")
    layer_ids = [index for node in ir.nodes for index in node.layer_indices]
    if len(set(layer_ids)) != len(layer_ids):
        raise ValueError("overlapping layer groups")

    operators = {node.id for node in ir.nodes if node.kind == "operator"}
    if not operators:
        raise ValueError("graph must represent at least one logical operator")
    edges: set[tuple[str, str]] = set()
    for dependency in ir.dependencies:
        if dependency.before not in operators or dependency.after not in operators:
            raise ValueError("dependency endpoints must be existing logical operators")
        edge = (dependency.before, dependency.after)
        if edge in edges:
            raise ValueError("duplicate explicit dependency")
        edges.add(edge)
    for tensor in ir.tensors:
        if tensor.storage_id not in storage_ids:
            raise ValueError("tensor references missing storage")
        if tensor.producer is not None and tensor.producer not in operators:
            raise ValueError("tensor producer must be a logical operator")
        if any(consumer not in operators for consumer in tensor.consumers):
            raise ValueError("tensor consumer must be a logical operator")
        _unique(tensor.consumers, "consumer")
        external = tensor.role in {"input", "weight", "state_input"}
        if external != (tensor.producer is None):
            raise ValueError("input/weight/state_input have no producer; other roles require one")
        if tensor.producer is not None:
            edges.update((tensor.producer, consumer) for consumer in tensor.consumers)
    _acyclic(operators, edges, "operator data/control dependencies")
