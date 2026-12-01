"""Accepted M1 development baseline; pre-release schema, not a stable product API."""

from datetime import datetime
from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

Text = Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:/-]+$")]
Sha1 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Natural = Annotated[int, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Nonnegative = Annotated[int | float, Field(ge=0, allow_inf_nan=False)]
Unit = Literal["MAC", "FLOPs", "B", "s", "FLOP/s", "B/s", "count"]
DRAFT_VERSION = "0.1.0-draft.1"


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Evidence(Contract):
    status: Literal["fact", "conditional", "heuristic", "unknown"]
    reference: Text
    explanation: Text
    assumptions: list[Text]


class KnownText(Contract):
    value: Text | None
    reason: Text | None

    @model_validator(mode="after")
    def check_unknown(self) -> Self:
        if (self.value is None) != (self.reason is not None):
            raise ValueError("unknown needs a reason; known must not have an unknown reason")
        return self


class Shape(Contract):
    value: list[Natural] | None
    reason: Text | None

    @model_validator(mode="after")
    def check_unknown(self) -> Self:
        if (self.value is None) != (self.reason is not None):
            raise ValueError("unknown shape needs a reason; known shape must not have one")
        return self


class Metric(Contract):
    value: Nonnegative | None
    unit: Unit
    status: Literal["known", "unknown", "unsupported", "incomplete"]
    reason: Text | None
    known_subtotal: Nonnegative | None
    formula_ref: Text | None
    evidence: Evidence

    @model_validator(mode="after")
    def check_status(self) -> Self:
        if self.status == "known":
            if self.value is None or self.reason is not None or self.formula_ref is None:
                raise ValueError("known metric needs value/formula and no unknown reason")
            if self.evidence.status == "unknown":
                raise ValueError("known metric cannot use unknown evidence")
        elif self.value is not None or self.reason is None:
            raise ValueError("unknown/unsupported/incomplete metric needs null value and reason")
        if self.known_subtotal is not None and self.status != "incomplete":
            raise ValueError("known_subtotal is only valid for incomplete metrics")
        if self.unit in {"MAC", "FLOPs", "B", "count"} and any(
            value is not None and not isinstance(value, int)
            for value in (self.value, self.known_subtotal)
        ):
            raise ValueError("counts and bytes require integer values")
        return self


class SourceFile(Contract):
    path: Text
    url: Annotated[str, StringConstraints(pattern=r"^https://\S+$")]
    sha256: Sha256
    size_bytes: Natural
    collected_at: Text

    @field_validator("path")
    @classmethod
    def relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or "\\" in value or value == ".":
            raise ValueError("source path must be a relative POSIX file path without traversal")
        return value

    @field_validator("collected_at")
    @classmethod
    def timezone_required(cls, value: str) -> str:
        try:
            timestamp = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError("collected_at must be an ISO 8601 timestamp") from None
        if timestamp.utcoffset() is None:
            raise ValueError("collected_at must include a timezone")
        return value


class SourceSnapshot(Contract):
    provider: Text
    repository: Text
    requested_revision: Text
    commit: Sha1
    files: Annotated[list[SourceFile], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_paths(self) -> Self:
        if len({item.path for item in self.files}) != len(self.files):
            raise ValueError("duplicate source file path")
        return self


class ModelSnapshot(SourceSnapshot):
    code_sources: list[SourceSnapshot]


class Scenario(Contract):
    id: Identifier
    phase: Literal["decode"]
    batch_size: PositiveInt
    history_tokens: Natural
    current_tokens: PositiveInt
    max_sequence_tokens: PositiveInt
    target_tokens_per_second: Positive
    token_rate_scope: Literal["single_request_all_generated_tokens"]
    output_boundary: Literal["logits", "greedy_argmax"]
    analysis_plan: Text
    formats_and_conditions: dict[Text, KnownText]
    evidence: Annotated[list[Evidence], Field(min_length=1)]

    @model_validator(mode="after")
    def supported_boundary(self) -> Self:
        if self.batch_size != 1 or self.current_tokens != 1:
            raise ValueError("draft supports only batch_size=1 and current_tokens=1")
        if self.history_tokens + self.current_tokens > self.max_sequence_tokens:
            raise ValueError("history_tokens + current_tokens exceeds max_sequence_tokens")
        return self


class GraphNode(Contract):
    id: Identifier
    label: Text
    kind: Literal["scenario", "phase", "layer_group", "module", "operator"]
    parent_id: Identifier | None
    layer_indices: list[Natural]
    operator: Text | None
    support: Literal["represented", "unsupported"]
    unsupported_reason: Text | None
    evidence: Annotated[list[Evidence], Field(min_length=1)]

    @model_validator(mode="after")
    def check_node(self) -> Self:
        if (self.kind == "operator") != (self.operator is not None):
            raise ValueError("only operator nodes must name a logical operator")
        if (self.support == "unsupported") != (self.unsupported_reason is not None):
            raise ValueError("unsupported nodes need an explicit reason")
        if self.kind == "layer_group" and not self.layer_indices:
            raise ValueError("layer groups must list actual zero-based layer indices")
        if self.kind != "layer_group" and self.layer_indices:
            raise ValueError("layer indices belong to layer groups")
        if len(set(self.layer_indices)) != len(self.layer_indices):
            raise ValueError("duplicate layer index in group")
        return self


class Storage(Contract):
    id: Identifier
    category: Literal["weight", "persistent_state", "activation", "workspace", "input_output"]
    capacity: Metric

    @model_validator(mode="after")
    def bytes_only(self) -> Self:
        if self.capacity.unit != "B":
            raise ValueError("storage capacity unit must be B")
        return self


class Tensor(Contract):
    id: Identifier
    shape: Shape
    stored_shape: Shape
    storage_dtype: KnownText
    compute_dtype: KnownText
    accumulation_dtype: KnownText
    storage_id: Identifier
    role: Literal["input", "weight", "intermediate", "output", "state_input", "state_output"]
    producer: Identifier | None
    consumers: list[Identifier]
    evidence: Annotated[list[Evidence], Field(min_length=1)]


class Dependency(Contract):
    before: Identifier
    after: Identifier
    reason: Text


class WorkloadIR(Contract):
    nodes: Annotated[list[GraphNode], Field(min_length=1)]
    tensors: list[Tensor]
    storages: list[Storage]
    dependencies: list[Dependency]

    @model_validator(mode="after")
    def graph_structure(self) -> Self:
        from model2hardware.validation import validate_graph

        validate_graph(self)
        return self


class NodeMetric(Contract):
    node_id: Identifier
    name: Literal[
        "macs",
        "flops",
        "resident_capacity",
        "logical_read",
        "logical_write",
        "stage_average_compute",
        "stage_average_bandwidth",
        "local_compute",
        "local_bandwidth",
        "allocated_budget",
        "special_operations",
    ]
    precision: KnownText
    metric: Metric

    @model_validator(mode="after")
    def metric_unit(self) -> Self:
        expected = {
            "macs": "MAC",
            "flops": "FLOPs",
            "resident_capacity": "B",
            "logical_read": "B",
            "logical_write": "B",
            "stage_average_compute": "FLOP/s",
            "stage_average_bandwidth": "B/s",
            "local_compute": "FLOP/s",
            "local_bandwidth": "B/s",
            "allocated_budget": "s",
            "special_operations": "count",
        }
        if self.metric.unit != expected[self.name]:
            raise ValueError("metric name and unit disagree")
        return self


class AnalysisResult(Contract):
    formula_version: Text
    completeness: Literal["partial", "complete_for_reported_metrics"]
    metrics: list[NodeMetric]

    @model_validator(mode="after")
    def declared_completeness(self) -> Self:
        if self.completeness == "complete_for_reported_metrics" and (
            not self.metrics or any(row.metric.status != "known" for row in self.metrics)
        ):
            raise ValueError("complete results require nonempty known metrics")
        keys = [(row.node_id, row.name, row.precision.value) for row in self.metrics]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate node/metric/precision entry")
        return self


class RuntimeBinding(Contract):
    node_ids: Annotated[list[Identifier], Field(min_length=1)]
    framework: Literal["vllm"]
    version: Literal["0.34.0"]
    commit: Literal["62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"]
    status: Literal["conditional", "unresolved", "unsupported"]
    symbols: list[Text]
    primitives: list[Text]
    conditions: dict[Text, KnownText]
    reason: Text
    evidence: Annotated[list[Evidence], Field(min_length=1)]

    @model_validator(mode="after")
    def static_conditions(self) -> Self:
        if len(set(self.node_ids)) != len(self.node_ids):
            raise ValueError("duplicate node in runtime binding")
        if self.status == "conditional" and not self.symbols:
            raise ValueError("conditional runtime binding requires a source symbol")
        return self


class DeviceRecord(Contract):
    """Extension container only; required per-category parameters are not frozen."""

    id: Identifier
    category: Literal["compute", "memory", "interconnect"]
    model: Text
    version: Text
    source: SourceFile
    effective_at: Text
    parameters: dict[Text, Metric]

    @field_validator("effective_at")
    @classmethod
    def effective_timestamp(cls, value: str) -> str:
        try:
            timestamp = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError("effective_at must be an ISO 8601 timestamp") from None
        if timestamp.utcoffset() is None:
            raise ValueError("effective_at must include a timezone")
        return value


class DeviceCatalog(Contract):
    version: Text
    records: Annotated[list[DeviceRecord], Field(max_length=0)]


class RecommendationResult(Contract):
    status: Literal["unavailable"]
    catalog_version: Text
    reason: Text


class Artifact(Contract):
    schema_version: Literal["0.1.0-draft.1"]
    contract_status: Literal["draft"]
    purpose: Literal["synthetic_contract_test", "model_analysis"]
    semantic_coverage: Literal["not_verified"]
    snapshot: ModelSnapshot | None
    scenario: Scenario
    ir: WorkloadIR
    analysis: AnalysisResult | None
    runtime_bindings: list[RuntimeBinding]
    device_recommendation: RecommendationResult

    @model_validator(mode="after")
    def artifact_references(self) -> Self:
        if (self.purpose == "model_analysis") != (self.snapshot is not None):
            raise ValueError("model artifacts require a snapshot; synthetic artifacts forbid it")
        nodes = {node.id: node for node in self.ir.nodes}
        root = next(node for node in self.ir.nodes if node.kind == "scenario")
        if root.id != self.scenario.id:
            raise ValueError("scenario id must match the hierarchy root")
        for binding in self.runtime_bindings:
            if any(node_id not in nodes for node_id in binding.node_ids):
                raise ValueError("runtime binding references a missing node")
        if self.analysis is not None:
            if any(row.node_id not in nodes for row in self.analysis.metrics):
                raise ValueError("analysis references a missing node")
            if self.analysis.completeness == "complete_for_reported_metrics" and any(
                node.support == "unsupported" for node in self.ir.nodes
            ):
                raise ValueError("unsupported nodes prevent complete analysis")
        return self
