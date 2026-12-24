import pytest

from model2hardware.remaining_activation import plan


@pytest.mark.parametrize("bad", [-1, True, 0.5, None])
def test_invalid_history(bad):
    with pytest.raises(ValueError, match="invalid history"):
        plan(bad)


def test_dense_single_packed_owner():
    case = plan(4096)
    assert case["selected"] is False
    assert case["dense_views"] == {"gate": [0, 67584], "up": [67584, 135168]}
    assert list(case["dense"].values()) == [[14336, 135168], [135168, 67584], [67584, 14336]]
    assert case["dense_usage"]["peak_bytes"] == 202752


def test_output_alias_and_gathers():
    case = plan(8192)
    assert case["output_usage"]["peak_bytes"] == 342016
    assert case["hidden_selection"] == {"hidden_states[logits_indices]": [14344, 14336]}
    assert case["sampler_gathers"] == {"positions": [16, 8], "input_ids": [12, 4]}
    assert sum(case["gumbel_source_fields"].values()) == 28


def test_first_has_no_assumed_previous_token():
    assert plan(0)["previous_token_if_generated"] is None
    assert plan(1)["previous_token_if_generated"] == [8, 4]
    assert plan(0)["combine_common"] == {"indices_and_lengths": [28, 8]}
    assert plan(0)["direct_embedding"] == {"input_ids.long": [4, 8], "embedding.lookup": [8, 14336]}
