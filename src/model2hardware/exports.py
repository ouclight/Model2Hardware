"""Deterministic tabular projection of the same Artifact used by JSON export."""

import csv
import io

from model2hardware.contracts import Artifact, NodeMetric


def nodes_csv(artifact: Artifact) -> str:
    output = io.StringIO(newline="")
    fields = [
        "scenario_id",
        "analysis_plan",
        "history_tokens",
        "target_tokens_per_second",
        "model_commit",
        "semantic_coverage",
        "analysis_completeness",
        "node_id",
        "parent_id",
        "kind",
        "label",
        "layer_indices",
        "support",
        "unsupported_reason",
        "node_source",
        "metric",
        "unit",
        "value",
        "status",
        "known_subtotal",
        "reason",
        "precision",
        "precision_reason",
        "formula",
        "metric_source",
    ]
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    indexed: dict[str, list[NodeMetric]] = {}
    if artifact.analysis is not None:
        for row in artifact.analysis.metrics:
            indexed.setdefault(row.node_id, []).append(row)
    for node in artifact.ir.nodes:
        base: dict[str, object] = {
            "scenario_id": artifact.scenario.id,
            "analysis_plan": artifact.scenario.analysis_plan,
            "history_tokens": artifact.scenario.history_tokens,
            "target_tokens_per_second": artifact.scenario.target_tokens_per_second,
            "model_commit": artifact.snapshot.commit if artifact.snapshot else "",
            "semantic_coverage": artifact.semantic_coverage,
            "analysis_completeness": artifact.analysis.completeness if artifact.analysis else "",
            "node_id": node.id,
            "parent_id": node.parent_id,
            "kind": node.kind,
            "label": node.label,
            "layer_indices": ";".join(str(index) for index in node.layer_indices),
            "support": node.support,
            "unsupported_reason": node.unsupported_reason,
            "node_source": ";".join(evidence.reference for evidence in node.evidence),
        }
        if node.id not in indexed:
            writer.writerow(base)
        for row in indexed.get(node.id, []):
            writer.writerow(
                {
                    **base,
                    "metric": row.name,
                    "unit": row.metric.unit,
                    "value": row.metric.value,
                    "status": row.metric.status,
                    "known_subtotal": row.metric.known_subtotal,
                    "reason": row.metric.reason,
                    "precision": row.precision.value,
                    "precision_reason": row.precision.reason,
                    "formula": row.metric.formula_ref,
                    "metric_source": row.metric.evidence.reference,
                }
            )
    return output.getvalue()
