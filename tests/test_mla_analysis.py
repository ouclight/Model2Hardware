"""F03-A independent small geometry, gate and workspace cases."""

import pytest

from model2hardware.linear_path_sources import mla_sources
from model2hardware.mla_analysis import payloads, selector_case, triton_scratch


def test_mla_payloads_shared_kv_and_asymmetric_views():
    assert payloads(2, 4, 8, 2, 3, 5) == {
        "cache_before_B": 40,
        "cache_insert_B": 20,
        "cache_active_after_B": 60,
        "packed_query_B": 80,
        "uk_operand_B": 192,
        "uv_operand_B": 320,
        "q_absorb_MAC": 96,
        "v_expand_MAC": 160,
        "qk_MAC": 120,
        "pv_MAC": 96,
    }
    assert payloads(0, 96, 512, 64, 128, 128)["cache_active_after_B"] == 1152


@pytest.mark.parametrize(
    "block,fi,triton",
    [
        (None, True, True),
        (8, False, False),
        (16, False, True),
        (32, True, True),
        (48, False, True),
        (64, True, True),
        (96, True, True),
    ],
)
def test_framework_block_gate_does_not_choose_backend(block, fi, triton):
    case = selector_case(96, block)
    assert case["flashinfer_block_gate"] is fi
    assert case["triton_block_gate"] is triton
    assert case["flashinfer_requested_backend_if_called"] == ("cute-dsl" if fi else None)
    assert case["selected_backend"] is case["kernel_page_tokens"] is None


@pytest.mark.parametrize(
    "heads,fits",
    [(8, True), (24, False), (32, True), (48, True), (64, True), (96, False), (128, True)],
)
def test_flashinfer_tile(heads, fits):
    assert selector_case(heads, None)["flashinfer_trtllm_head_tile_fits"] is fits


def test_scratch_floor_power_and_sm_cap():
    assert triton_scratch(4097, 8, 96, 512) == {"splits": 8, "logits_B": 1575936}
    assert triton_scratch(1536, 8, 2, 4) == {"splits": 4, "logits_B": 160}
    assert triton_scratch(4097, 3, 2, 4) == {"splits": 6, "logits_B": 240}
    assert triton_scratch(1, 8, 2, 4)["splits"] == 1


@pytest.mark.parametrize("bad", [False, -1, 0, 1.5])
def test_invalid_geometry(bad):
    with pytest.raises(ValueError):
        payloads(1, bad, 2, 3, 4, 5)
    with pytest.raises(ValueError):
        selector_case(96, bad)
    with pytest.raises(ValueError):
        triton_scratch(1, bad, 2, 4)


def test_fixed_mla_sources():
    receipt = mla_sources()
    assert len(receipt["files"]) == 7
    assert receipt["purpose"] == "f03_mla_sources"
