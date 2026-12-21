import csv
import io
import json
from pathlib import Path

import pytest

from model2hardware.f01_analysis import PREMISES, evidence, lowering_case, producer_row
from scripts.audit_kimi3_f01 import audit_csv


def inputs():
    prefix = "language_model.model.layers.1.block_sparse_moe.routed_expert_"
    mlp = {
        "layer_index": 1,
        "kind": "MoE",
        "node_id": "layer.001.ffn",
        "input_dtype_under_conditions": "BF16",
        "shared_output_dtype": "BF16",
        "consumer": {"node_id": "layer.002.pre_attention", "unresolved_dtype_arguments": ["delta"]},
    }
    expert = {
        "layer_index": 1,
        "node_id": mlp["node_id"],
        "latent_projection_loading": [
            {"runtime_prefix": prefix + n + "_proj", "parameter_dtype_under_conditions": "BF16"}
            for n in ("down", "up")
        ],
        "latent_norm_checkpoint": {
            "name": prefix + "norm.weight",
            "dtype": "BF16",
            "source": "header",
        },
    }
    return mlp, expert, dict.fromkeys(PREMISES, True)


@pytest.mark.parametrize("condition", PREMISES)
@pytest.mark.parametrize("value", [False, None])
def test_premises_fail_closed(condition, value):
    m, e, p = inputs()
    p[condition] = value
    row = producer_row(m, e, p)
    assert row["conditional_delta_dtype"] is None
    assert not row["conditional_argument_types_complete"]
    assert row["blockers"] == [condition]


def test_missing_producer_facts():
    for key in ("input_dtype_under_conditions", "shared_output_dtype"):
        m, e, p = inputs()
        m[key] = None
        assert producer_row(m, e, p)["conditional_delta_dtype"] is None
    m, e, p = inputs()
    e["latent_projection_loading"][0]["parameter_dtype_under_conditions"] = None
    assert producer_row(m, e, p)["conditional_delta_dtype"] is None
    m, e, p = inputs()
    e["latent_norm_checkpoint"]["source"] = None
    assert producer_row(m, e, p)["conditional_delta_dtype"] is None


def test_mismatched_binding():
    m, e, p = inputs()
    e["latent_projection_loading"].reverse()
    with pytest.raises(ValueError):
        producer_row(m, e, p)
    m, e, p = inputs()
    e["node_id"] = "other"
    with pytest.raises(ValueError):
        producer_row(m, e, p)


def test_storage_distinct_from_math_and_selection():
    m, e, p = inputs()
    row = producer_row(m, e, p)
    assert not row["selected"] and row["baseline_delta_dtype"] is None
    assert row["conditional_argument_types_complete"]
    assert len(row["stages"]) == 13
    for s in row["stages"]:
        assert s["storage_dtype"] == "BF16"
        assert s["compute_dtype"] is None
        assert s["accumulation_dtype"] == ("F32" if s["stage"] == "moe_sum" else None)
    m["consumer"]["unresolved_dtype_arguments"].append("prefix")
    assert not producer_row(m, e, p)["conditional_argument_types_complete"]
    d = {"layers": [row], "summary": {"case": True}}
    records = list(csv.DictReader(io.StringIO(audit_csv(d))))
    assert {
        **json.loads(records[0]["details_json"]),
        "layers": [json.loads(records[1]["details_json"])],
    } == d


@pytest.mark.parametrize("state", ["prior_fusion", "matched", "unmatched"])
@pytest.mark.parametrize("oink", [True, False])
def test_compilation_boundary(state, oink):
    row = lowering_case(state, oink=oink)
    assert row["compiled_execution_dtype"] is None
    assert (row["replacement_provider"] == "native") == (state == "matched" and not oink)


def test_source_checks(tmp_path):
    assert evidence(Path("sources"))["lowering"]["lines"][0] == [32, 67]
    with pytest.raises((ValueError, FileNotFoundError)):
        evidence(tmp_path)
