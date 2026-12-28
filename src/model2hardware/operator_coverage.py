"""F08-A. Audit pinned Decode artifacts without modifying their resource plans."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.contracts import Artifact, Metric, Tensor
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

Row = dict[str, Any]
FIELDS = (
    "macs",
    "flops",
    "special_operations",
    "resident_capacity",
    "logical_read",
    "logical_write",
)
DTYPES = ("storage_dtype", "compute_dtype", "accumulation_dtype")
VERSION = "m2-resource-17-activation-attention"
# I04 bytes only. These hashes do not imply human acceptance of every scenario.
REFERENCES = {
    "c89d5c38d7c80d8f235db960eb8d4c57bd8b720dc6b54baed32655b5e32d3770": ("fused", 0, 20),
    "756e4a4cb4aa54c6c04bf2e0d0cce49ff23a251e044205ae1f4456ca8e8033ca": ("fused", 4096, 20),
    "79049ec6030cb85dfb464e83fd8b9feb90c74d4b205412ab286dd20955ff3ad3": ("fused", 4096, 40),
    "c2e7121a9d801487b0025ebc1eee1d7e342cd4c488016a9faee5c68d30f8e299": ("fused", 8192, 20),
    "1ce25fcc0ff9da170b3ebc47fed34da68b42c898f018447bd8992ebdd46523bd": ("materialized", 0, 20),
    "89441cd33202630058fabebb61f0099f2bf6c4511096d94d77b291d6c37ad9cd": ("materialized", 4096, 20),
    "05448303a559597eda3957906d20a02eb772a2516c742b274138d13b4b80ed67": ("materialized", 4096, 40),
    "0522715201743009fe9e75f83f4ae5c2ca13b629fabc352f3dcd3a660945f75d": ("materialized", 8192, 20),
}

# Only register explicit numerical assertions, not a suite inferred from its filename.
COUNT_TESTS = {
    "F-C-CONTRACT-1": "contraction_matches_independent_multiply_accumulate_loop",
    "F-C-REDUCE-1": "reduction_counts_independently_enumerated",
    "F-C-SPECIAL-1": "situ_special_functions_not_folded_into_flops",
    "F-C-COMPARE-1": "rmsnorm_and_softmax_independent_scalar_counts",
    "F-C-ELEMENT-1": "rmsnorm_and_softmax_independent_scalar_counts",
    "F-C-INTEGER-1": "integer_metadata_greedy_and_topk_are_not_floating_arithmetic",
}
GENERATED = "generated_mla_and_expert_counts_use_correct_axes"
TEST_PREFIX = "tests/test_resource_analysis.py::test_"


def evidence(node: str, rule: str) -> tuple[str, str]:
    """Index existing test exemplars; never assert all members of a family passed."""
    if node.endswith((".metadata.addressing", ".router.topk")):
        return "unknown_guard", TEST_PREFIX + COUNT_TESTS["F-C-INTEGER-1"]
    if node.endswith((".metadata.length", ".sampling.argmax")):
        return "fixture_assertion", TEST_PREFIX + COUNT_TESTS["F-C-INTEGER-1"]
    if ".layer.003.attention." in node and node.endswith((".q_absorb", ".qk", ".pv", ".v_expand")):
        return "fixture_assertion", TEST_PREFIX + GENERATED
    if ".layer.000.attention.recurrence." in node and node.endswith(
        (".prediction", ".readout", ".outer")
    ):
        return "fixture_assertion", TEST_PREFIX + GENERATED
    if ".layer.001.ffn.selected_experts." in node and node.endswith(
        (".gate_proj", ".up_proj", ".down_proj")
    ):
        return "fixture_assertion", TEST_PREFIX + GENERATED
    if rule in COUNT_TESTS:
        return "rule_example", TEST_PREFIX + COUNT_TESTS[rule]
    return "unmapped", ""


def status(metrics: dict[str, Metric], name: str) -> str:
    if name == "special_operations" and name not in metrics:
        return "not_emitted"
    return metrics[name].status


def arithmetic(metrics: dict[str, Metric]) -> str:
    macs, flops = metrics["macs"], metrics["flops"]
    if not macs.formula_ref or macs.formula_ref != flops.formula_ref:
        raise ValueError("inconsistent arithmetic rule")
    rule = macs.formula_ref.rsplit("/", 1)[-1]
    if rule not in {*COUNT_TESTS, "F-C-UNKNOWN", "F-C-MOVE-1"}:
        raise ValueError("unregistered count rule")
    if rule == "F-C-CONTRACT-1" and (macs.value is None or flops.value != 2 * macs.value):
        raise ValueError("invalid contraction count")
    return rule


def group_counts(rows: list[Row]) -> list[Row]:
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for row in rows:
        groups[row["operator"], row["rule"], row["support"]].append(row)
    result: list[Row] = []
    for (op, rule, support), members in sorted(groups.items()):
        item: Row = dict(
            operator=op,
            rule=rule,
            support=support,
            occurrences=len(members),
            example_id=members[0]["node_id"],
            unsupported_reasons=sorted(
                {r["unsupported_reason"] for r in members if r["unsupported_reason"]}
            ),
            formulas=sorted({r["formula"] for r in members}),
        )
        for key in (*FIELDS, *DTYPES, "test_scope"):
            item[key] = dict(Counter(r["status"][key] for r in members))
        item["tests"] = sorted({r["test"] for r in members if r["test"]})
        result.append(item)
    return result


def inventory(data: Artifact) -> Row:
    if data.analysis is None:
        raise ValueError("analysis missing")
    operators = {n.id: n for n in data.ir.nodes if n.kind == "operator"}
    incoming: dict[str, list[str]] = defaultdict(list)
    outputs: dict[str, Tensor] = {}
    tensors = {}
    for t in data.ir.tensors:
        if t.producer:
            if t.producer in outputs:
                raise ValueError("duplicate operator output")
            outputs[t.producer] = t
        for c in t.consumers:
            if c in operators:
                incoming[c].append(t.id)
        tensors[t.id] = t.model_dump(exclude={"consumers", "evidence"})
    if len(operators) != 16195 or outputs.keys() != operators.keys():
        raise ValueError("operator coverage mismatch")
    metrics: dict[str, dict[str, Metric]] = defaultdict(dict)
    for row in data.analysis.metrics:
        if row.node_id in operators:
            values = metrics[row.node_id]
            if row.name in values:
                raise ValueError("duplicate operator metric")
            values[row.name] = row.metric
    counts = Counter(n.operator for n in operators.values())
    records: list[Row] = []
    for key, n in operators.items():
        values = metrics[key]
        if set(values) | {"special_operations"} != set(FIELDS):
            raise ValueError("unexpected leaf metric set")
        rule = arithmetic(values)
        scope, test = evidence(key, rule)
        out = outputs[key]
        states = {f: status(values, f) for f in FIELDS}
        for field in DTYPES:
            states[field] = "unknown" if getattr(out, field).value is None else "specified"
        gaps = [k for k, v in states.items() if v in ("unknown", "incomplete", "unsupported")]
        if n.support == "unsupported":
            gaps.insert(0, "unsupported")
        if scope != "fixture_assertion":
            gaps.append("count_fixture_not_mapped")
        states["test_scope"] = scope
        records.append(
            dict(
                node_id=key,
                parent_id=n.parent_id,
                operator=n.operator,
                occurrences=counts[n.operator],
                support=n.support,
                unsupported_reason=n.unsupported_reason,
                inputs=incoming[key],
                output=out.id,
                rule=rule,
                formula=values["macs"].evidence.explanation,
                sources=[e.reference for e in n.evidence],
                label=n.label,
                test=test,
                status=states,
                gaps=gaps,
                metrics={
                    name: dict(
                        value=m.value,
                        known_subtotal=m.known_subtotal,
                        unit=m.unit,
                        formula_ref=m.formula_ref,
                        reference=m.evidence.reference,
                        reason=m.reason,
                    )
                    for name, m in values.items()
                },
            )
        )
    groups = group_counts(records)
    summary = dict(
        operators=len(records),
        operator_types=len(counts),
        groups=len(groups),
        support=dict(Counter(r["support"] for r in records)),
        unsupported_by_type=dict(
            Counter(r["operator"] for r in records if r["support"] == "unsupported")
        ),
        fields={k: dict(Counter(r["status"][k] for r in records)) for k in records[0]["status"]},
        tensors=len(tensors),
        tensor_fields={
            k: dict(
                Counter(
                    "specified" if t[k]["value"] is not None else "unknown"
                    for t in tensors.values()
                )
            )
            for k in ("shape", "stored_shape", *DTYPES)
        },
        formulas=dict(Counter(r["rule"] for r in records)),
        special_unknown_by_type=dict(
            Counter(
                r["operator"] for r in records if r["status"]["special_operations"] == "unknown"
            )
        ),
        represented_with_unknown_access=sum(
            r["support"] == "represented"
            and "unknown" in (r["status"]["logical_read"], r["status"]["logical_write"])
            for r in records
        ),
        contraction_outputs={
            k: dict(Counter(r["status"][k] for r in records if r["rule"] == "F-C-CONTRACT-1"))
            for k in DTYPES
        },
    )
    return dict(summary=summary, operators=records, groups=groups, tensors=tensors)


def load_reference(path: Path) -> tuple[Artifact, Row]:
    with path.open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) > MAX_INPUT_BYTES or digest not in REFERENCES:
        raise ValueError("expected pinned F07-I04 v7 artifact")
    mode, history, rate = REFERENCES[digest]
    data = Artifact.model_validate_json(raw)
    s = data.scenario
    if (
        data.snapshot is None
        or data.snapshot.commit != MODEL_COMMIT
        or RUNTIME_COMMIT not in {c.commit for c in data.snapshot.code_sources}
        or data.analysis is None
        or data.analysis.formula_version != VERSION
        or (s.history_tokens, s.target_tokens_per_second) != (history, rate)
        or s.analysis_plan != f"kimi3.decode.vllm_0_34_0.latent_mla.activation_{mode}_v7"
    ):
        raise ValueError("reference identity mismatch")
    return data, dict(
        artifact_sha256=digest,
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        mode=mode,
        history=history,
        rate=rate,
        formula_version=VERSION,
        completeness=data.analysis.completeness,
        semantic_coverage=data.semantic_coverage,
    )


def audit(path: Path) -> Row:
    data, identity = load_reference(path)
    return dict(scope="F08-A", **identity, **inventory(data))
