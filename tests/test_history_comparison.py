"""D09 checks use no saved reports or external sources."""

import hashlib
import json

import pytest

from evals.m3 import export_history as history
from model2hardware.contracts import Artifact
from model2hardware.report_bundle import _build_bundle


def test_only_history_varies(monkeypatch, tmp_path):
    def point(path, digest, length, mode):
        return (
            {"target_tokens_per_second": 20},
            "snapshot",
            "formula",
            "partial",
            "not_verified",
        ), {}

    def changed(path, digest, length, mode):
        common, item = point(path, digest, length, mode)
        common[0]["target_tokens_per_second"] = 40 if length == 8192 else 20
        return common, item

    monkeypatch.setattr(history, "read_point", changed)
    with pytest.raises(ValueError, match="only history_tokens"):
        history.collect(tmp_path, "fused")


@pytest.mark.parametrize("bad", ["digest", "mode", "length", "speed"])
def test_unverified_history_rejected(tmp_path, bad):
    raw = json.dumps(
        {
            "scenario": {
                "history_tokens": 4096,
                "target_tokens_per_second": 40 if bad == "speed" else 20,
                "analysis_plan": "kimi3.decode.vllm_0_34_0.latent_mla.fusion_fused_v20",
            }
        }
    ).encode()
    p = tmp_path / "test.json"
    p.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        history.read_point(
            p,
            "0" * 64 if bad == "digest" else digest,
            0 if bad == "length" else 4096,
            "materialized" if bad == "mode" else "fused",
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "unknown"),
        ("unit", "FLOPs"),
        ("value", 0),
        ("reason", None),
        ("known_subtotal", None),
        ("known_subtotal", -1),
    ],
)
def test_incomplete_is_not_total(field, value):
    metric = dict(
        status="incomplete",
        unit="B",
        value=None,
        reason="partial",
        known_subtotal=0,
        formula_ref="formula",
    )
    assert history.extract(metric, "B", "incomplete") == metric
    metric[field] = value
    with pytest.raises(ValueError):
        history.extract(metric, "B", "incomplete")


def test_baseline_guard(payload):
    with pytest.raises(ValueError, match="canonical baseline"):
        _build_bundle(Artifact.model_validate(payload), input_sha256="0" * 64, comparison={})
