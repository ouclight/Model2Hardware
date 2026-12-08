"""Experimental, lossless presentation records derived from a validated Artifact.

This is not a product schema or another resource calculator. Source numbers become
decimal strings before reaching JavaScript; coordinates and page sizes do not.
"""

import hashlib
import heapq
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from model2hardware.contracts import Artifact

VIEW_VERSION = "m3-view-2-experimental"
PAGE_SIZE = 200
EDGE_LIMIT = 600
type Record = dict[str, Any]


def compact_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


class EvidencePool:
    """Deduplicate by all evidence fields, not by a source URL alone."""

    def __init__(self) -> None:
        self.records: dict[str, Record] = {}

    def encode(self, value: Any) -> Any:
        if isinstance(value, dict):
            if set(value) == {"status", "reference", "explanation", "assumptions"}:
                key = "ev-" + hashlib.sha256(compact_json(value)).hexdigest()
                self.records[key] = value
                return {"evidence_ref": key}
            return {key: self.encode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.encode(item) for item in value]
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, float)):
            return json.dumps(value, allow_nan=False)
        return value


@dataclass
class Presentation:
    index: Record
    records: dict[str, dict[str, Record]]


def _layout(children: list[str], edges: list[Record]) -> Record:
    """Vertical topological layers; valid leaf DAGs may have cyclic projections."""
    adjacency: dict[str, set[str]] = {key: set() for key in children}
    indegree = dict.fromkeys(children, 0)
    rank = dict.fromkeys(children, 0)
    for edge in edges:
        before, after = edge["before"], edge["after"]
        if before in adjacency and after in adjacency and after not in adjacency[before]:
            adjacency[before].add(after)
            indegree[after] += 1
    queue = [key for key in children if indegree[key] == 0]
    heapq.heapify(queue)
    order: list[str] = []
    while queue:
        before = heapq.heappop(queue)
        order.append(before)
        for after in sorted(adjacency[before]):
            rank[after] = max(rank[after], rank[before] + 1)
            indegree[after] -= 1
            if indegree[after] == 0:
                heapq.heappush(queue, after)
    cyclic = len(order) != len(children)
    # Vertical layout: dependency ranks flow top-to-bottom. Within one rank, nodes
    # wrap into at most six columns so a wide fan-out stays readable.
    max_columns = 6
    pages: list[Record] = []
    for start in range(0, len(children), PAGE_SIZE):
        selected = (children if cyclic else order)[start : start + PAGE_SIZE]
        positions = {}
        if cyclic:
            for i, key in enumerate(selected):
                column, row = i % max_columns, i // max_columns
                positions[key] = {"x": 40 + 280 * column, "y": 70 + 120 * row}
        else:
            ranks = {value: i for i, value in enumerate(sorted({rank[key] for key in selected}))}
            by_rank: dict[int, list[str]] = defaultdict(list)
            for key in selected:
                by_rank[ranks[rank[key]]].append(key)
            row = 0
            for rank_index in sorted(by_rank):
                values = by_rank[rank_index]
                for offset in range(0, len(values), max_columns):
                    for column, key in enumerate(values[offset : offset + max_columns]):
                        positions[key] = {"x": 40 + 280 * column, "y": 70 + 120 * row}
                    row += 1
        visible = set(selected)
        relevant = [
            i
            for i, edge in enumerate(edges)
            if edge["before"] in visible or edge["after"] in visible
        ]
        pages.append(
            {
                "node_ids": selected,
                "positions": positions,
                "edge_indices": relevant[:EDGE_LIMIT],
                "omitted_drawing_edges": len(relevant[EDGE_LIMIT:]),
            }
        )
    return {"projection_cycle": cyclic, "pages": pages}


def build_presentation(artifact: Artifact) -> Presentation:
    """Keep all records, including unsupported operators and unreferenced storage."""
    pool = EvidencePool()
    records: dict[str, dict[str, Record]] = {
        kind: {}
        for kind in (
            "node",
            "tensor",
            "storage",
            "binding",
            "relation",
            "view",
            "search_node",
            "search_tensor",
            "search_storage",
        )
    }
    nodes = {node.id: node for node in artifact.ir.nodes}
    children: dict[str, list[str]] = {key: [] for key in nodes}
    ancestors: dict[str, dict[str, str]] = {}
    for key, node in nodes.items():
        if node.parent_id is not None:
            children[node.parent_id].append(key)
        current = node
        ancestors[key] = {}
        while current.parent_id is not None:
            ancestors[key][current.parent_id] = current.id
            current = nodes[current.parent_id]
    for values in children.values():
        values.sort()
    metrics: dict[str, list[Record]] = defaultdict(list)
    if artifact.analysis is not None:
        for metric in artifact.analysis.metrics:
            metrics[metric.node_id].append(pool.encode(metric.model_dump(mode="json")))
    bindings: dict[str, list[str]] = defaultdict(list)
    descendant_bindings: dict[str, set[str]] = defaultdict(set)
    for i, binding in enumerate(artifact.runtime_bindings):
        key = f"binding-{i:08d}"
        records["binding"][key] = pool.encode(binding.model_dump(mode="json"))
        for node_id in binding.node_ids:
            bindings[node_id].append(key)
            for parent_id in ancestors[node_id]:
                descendant_bindings[parent_id].add(key)
    inputs: dict[str, list[str]] = defaultdict(list)
    outputs: dict[str, list[str]] = defaultdict(list)
    storage_tensors: dict[str, list[str]] = defaultdict(list)
    for tensor in artifact.ir.tensors:
        records["tensor"][tensor.id] = pool.encode(tensor.model_dump(mode="json"))
        records["search_tensor"][tensor.id] = {
            "id": tensor.id,
            "owner_id": tensor.producer or next(iter(tensor.consumers), None),
            "role": tensor.role,
        }
        if tensor.storage_id is not None:
            storage_tensors[tensor.storage_id].append(tensor.id)
        if tensor.producer is not None:
            outputs[tensor.producer].append(tensor.id)
        for consumer in tensor.consumers:
            inputs[consumer].append(tensor.id)
    for storage in artifact.ir.storages:
        records["storage"][storage.id] = {
            "storage": pool.encode(storage.model_dump(mode="json")),
            "tensor_ids": sorted(storage_tensors[storage.id]),
        }
        records["search_storage"][storage.id] = {
            "id": storage.id,
            "category": storage.category,
            "orphan": not storage_tensors[storage.id],
        }
    for key, node in nodes.items():
        records["node"][key] = {
            "node": pool.encode(node.model_dump(mode="json")),
            "metrics": metrics[key],
            "input_tensor_ids": sorted(inputs[key]),
            "output_tensor_ids": sorted(outputs[key]),
            "binding_ids": bindings[key],
            "descendant_binding_ids": sorted(descendant_bindings[key]),
            "boundary_input_tensor_ids": [],
            "boundary_output_tensor_ids": [],
        }
        records["search_node"][key] = {
            "id": key,
            "label": node.label,
            "operator": node.operator,
            "kind": node.kind,
            "parent_id": node.parent_id,
            "support": node.support,
            "layer_indices": [str(i) for i in node.layer_indices],
        }

    def add_relation(before: str | None, after: str | None, **fields: Any) -> None:
        key = f"relation-{len(records['relation']):08d}"
        records["relation"][key] = {"before": before, "after": after, **fields}

    for tensor in sorted(artifact.ir.tensors, key=lambda item: item.id):
        for after in sorted(tensor.consumers):
            add_relation(tensor.producer, after, kind="data", tensor_id=tensor.id)
        if not tensor.consumers:
            # None -> None preserves a completely unused external tensor as a record.
            add_relation(tensor.producer, None, kind="data", tensor_id=tensor.id)
    for dependency in artifact.ir.dependencies:
        add_relation(dependency.before, dependency.after, kind="control", reason=dependency.reason)
    groups: dict[str, dict[tuple[str | None, str | None, str], list[str]]] = defaultdict(dict)
    for key, relation in records["relation"].items():
        before_ancestors = ancestors.get(relation["before"], {})
        after_ancestors = ancestors.get(relation["after"], {})
        for container in before_ancestors.keys() | after_ancestors.keys():
            source, target = before_ancestors.get(container), after_ancestors.get(container)
            if source != target:
                group = (source, target, relation["kind"])
                groups[container].setdefault(group, []).append(key)
    for container, values in children.items():
        if not values:
            continue
        edges: list[Record] = [
            {"before": before, "after": after, "kind": kind, "relation_ids": relation_ids}
            for (before, after, kind), relation_ids in sorted(
                groups[container].items(), key=lambda pair: tuple(item or "" for item in pair[0])
            )
        ]
        records["view"][container] = {"edges": edges, **_layout(values, edges)}
        for field, endpoint in (
            ("boundary_input_tensor_ids", "before"),
            ("boundary_output_tensor_ids", "after"),
        ):
            records["node"][container][field] = sorted(
                {
                    records["relation"][key]["tensor_id"]
                    for edge in edges
                    if edge["kind"] == "data" and edge[endpoint] is None
                    for key in edge["relation_ids"]
                }
            )
    summary = pool.encode(
        artifact.model_dump(mode="json", exclude={"ir", "analysis", "runtime_bindings"})
    )
    summary["analysis"] = (
        None
        if artifact.analysis is None
        else {
            "formula_version": artifact.analysis.formula_version,
            "completeness": artifact.analysis.completeness,
        }
    )
    summary["counts"] = {
        "nodes": str(len(nodes)),
        "tensors": str(len(artifact.ir.tensors)),
        "storages": str(len(artifact.ir.storages)),
        "metrics": str(sum(len(items) for items in metrics.values())),
        "unsupported_operators": str(
            sum(
                node.kind == "operator" and node.support == "unsupported" for node in nodes.values()
            )
        ),
    }
    records["evidence"] = pool.records
    index = {
        "view_version": VIEW_VERSION,
        "root_id": artifact.scenario.id,
        "summary": summary,
        "page_size": PAGE_SIZE,
        "edge_limit": EDGE_LIMIT,
        "layers": [
            {"id": key, "label": node.label, "indices": [str(i) for i in node.layer_indices]}
            for key, node in sorted(
                nodes.items(), key=lambda pair: (pair[1].layer_indices, pair[0])
            )
            if node.kind == "layer_group"
        ],
        "nodes": {
            key: {
                "label": node.label,
                "kind": node.kind,
                "parent_id": node.parent_id,
                "support": node.support,
                "children": children[key],
            }
            for key, node in nodes.items()
        },
    }
    return Presentation(index=index, records=records)
