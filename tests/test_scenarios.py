import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from model2hardware import scenarios
from model2hardware.cli import main
from model2hardware.contracts import Scenario


@pytest.fixture
def public_source(tmp_path, monkeypatch):
    # Isolated synthetic config/hash; never registered as an official model receipt.
    content = b'{"text_config": {"max_position_embeddings": 8192}}'
    config_path = tmp_path / scenarios.CONFIG_RELATIVE_PATH
    config_path.parent.mkdir(parents=True)
    config_path.write_bytes(content)
    monkeypatch.setattr(scenarios, "CONFIG_SHA256", hashlib.sha256(content).hexdigest())
    return tmp_path


def test_accepted_choices_and_source_limit(public_source):
    scenario = scenarios.make_kimi3_decode_scenario(
        sources_root=public_source, target_tokens_per_second=20.0
    )
    assert scenario.analysis_plan == "kimi3.decode.vllm_0_34_0.latent_mla"
    assert scenario.output_boundary == "greedy_argmax"
    assert scenario.batch_size == scenario.current_tokens == 1
    assert scenario.history_tokens == 4096
    assert scenario.max_sequence_tokens == 8192  # Read source, not a hard-coded model limit.
    assert scenario.target_tokens_per_second == 20.0
    assert scenario.formats_and_conditions["mla_cache_representation"].value == "latent_kv"
    for name in ("mla_cache_dtype", "kda_state_dtype", "compute_dtype", "accumulation_dtype"):
        assert scenario.formats_and_conditions[name].value is None
        assert scenario.formats_and_conditions[name].reason
    assert Scenario.model_validate_json(scenario.model_dump_json()) == scenario


@pytest.mark.parametrize("rate", [0.0, -1.0, float("nan"), float("inf"), True, "10"])
def test_no_invalid_or_implicit_rate(public_source, rate):
    with pytest.raises(ValidationError):
        scenarios.make_kimi3_decode_scenario(
            sources_root=public_source, target_tokens_per_second=rate
        )


@pytest.mark.parametrize("history", [0, 8191])
def test_legal_history_boundaries(public_source, history):
    scenario = scenarios.make_kimi3_decode_scenario(
        sources_root=public_source, target_tokens_per_second=10.0, history_tokens=history
    )
    assert scenario.history_tokens == history


@pytest.mark.parametrize("history", [-1, 8192, True])
def test_invalid_history(public_source, history):
    with pytest.raises(ValidationError):
        scenarios.make_kimi3_decode_scenario(
            sources_root=public_source, target_tokens_per_second=10.0, history_tokens=history
        )


def test_source_hash_mismatch_is_not_silently_accepted(public_source):
    (public_source / scenarios.CONFIG_RELATIVE_PATH).write_bytes(b"{}")
    with pytest.raises(ValueError, match="snapshot hash"):
        scenarios.make_kimi3_decode_scenario(
            sources_root=public_source, target_tokens_per_second=10.0
        )


def test_missing_source_does_not_use_fallback(tmp_path):
    with pytest.raises(FileNotFoundError):
        scenarios.make_kimi3_decode_scenario(sources_root=tmp_path, target_tokens_per_second=10.0)


def test_pinned_hash_matches_tracked_m0_receipt():
    receipt = Path(__file__).parents[1] / "evals/m0/baselines/kimi3-c7945ea0/manifest.json"
    files = json.loads(receipt.read_text(encoding="utf-8"))["files"]
    records = [item for item in files if item["url"] == scenarios.CONFIG_URL]
    assert len(records) == 1
    assert records[0]["sha256"] == scenarios.CONFIG_SHA256


def test_cli_requires_rate(capsys):
    with pytest.raises(SystemExit) as error:
        main(["scenario"])
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().err)["error"] == "invalid_arguments"


def test_cli_emits_scenario_only_and_is_deterministic(public_source, tmp_path, capsys):
    output = tmp_path / "scenario.json"
    args = [
        "scenario",
        "--sources-root",
        str(public_source),
        "--target-tokens-per-second",
        "20",
        "--output",
        str(output),
    ]
    assert main(args) == 0
    first = output.read_bytes()
    assert main(args) == 0
    assert output.read_bytes() == first
    scenario = Scenario.model_validate_json(first)
    assert scenario.output_boundary == "greedy_argmax"
    assert "ir" not in json.loads(first) and "analysis" not in json.loads(first)
    assert not capsys.readouterr().err
