import csv
import io
import json

import pytest

from model2hardware.routing_analysis import audit_routing, bind_config
from scripts.audit_kimi3_routing import audit_csv


@pytest.fixture(scope="module")
def report():
    return audit_routing()


def test_fixed_configuration(report):
    binding = report["binding"]
    assert binding["layer_indices"] == list(range(1, 93))
    p = binding["parameters"]
    assert (p["num_experts"], p["num_experts_per_token"]) == (896, 16)
    assert (p["num_expert_group"], p["topk_group"]) == (1, 1)
    assert p["moe_router_activation_func"] == "sigmoid"
    assert p["hidden_act"] == "situ"
    assert binding["has_hash_routing"] is False
    assert binding["gate_output_dtype"] == "F32"
    assert binding["factory_router_logits_dtype_argument"] is None


def test_no_false_backend_closure(report):
    assert all(c["admissible"] is None for c in report["candidate_cases"])
    assert all(c["admissible"] is False for c in report["batch_invariant_cases"])
    assert all(not c["selected"] for c in report["candidate_cases"])
    assert report["binding"]["require_decomposed_backend"] is None
    assert report["routing_dispatch"]["router_class"] is None
    assert report["default_moe_output_dtype"] is None


def test_repeated_and_csv(report):
    assert report == audit_routing()
    rows = csv.DictReader(io.StringIO(audit_csv(report)))
    assert {r["field"]: json.loads(r["value_json"]) for r in rows} == report


@pytest.mark.parametrize(
    "field,value",
    [("moe_layer_freq", 0), ("num_hidden_layers", True), ("first_k_dense_replace", -1)],
)
def test_invalid_layer_rules(report, field, value):
    config = {
        **report["binding"]["parameters"],
        "num_hidden_layers": 93,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        field: value,
    }
    with pytest.raises(ValueError):
        bind_config(config)


def test_missing_config_is_not_defaulted():
    with pytest.raises(ValueError, match="explicit"):
        bind_config({})
