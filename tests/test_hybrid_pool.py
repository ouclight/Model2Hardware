"""Independent checks of the fixed conditional F06-B branch."""

from pathlib import Path

import pytest

from model2hardware.hybrid_pool import groups, manager_geometry, plan
from model2hardware.linear_path_sources import hybrid_pool_sources

MLA = [*range(3, 92, 4), 92]
KDA = [i for i in range(93) if i not in MLA]


def test_fixed_sources():
    receipt = hybrid_pool_sources(Path("sources"))
    assert len(receipt["files"]) == 21
    assert receipt["purpose"] == "f06_hybrid_pool_sources"


@pytest.mark.parametrize("alignment", [1, 16])
def test_minimum_aligned_attention_page(alignment):
    for initial in range(16, 129, 16):
        tokens, state = manager_geometry(initial, alignment)
        assert state == 6512640
        assert tokens == 5760
        assert (tokens - 128) * 1152 < state <= tokens * 1152
        assert tokens * 1152 - state == 122880


@pytest.mark.parametrize(
    "initial,alignment", [(0, 1), (17, 1), (144, 1), (16, True), (16, 8), (16.0, 16)]
)
def test_reject_outside_conditions(initial, alignment):
    with pytest.raises(ValueError):
        manager_geometry(initial, alignment)


def test_round_robin_not_contiguous_or_one_block_per_layer():
    rows = groups(KDA, MLA)
    assert [ids for kind, ids in rows if kind == "KDA"] == [list(range(i, 92, 4)) for i in range(3)]
    assert rows[-1] == ("MLA", MLA)


@pytest.mark.parametrize("wrong", [KDA[:-1], KDA[::-1], KDA[:-1] + [92], KDA[:-1] + [KDA[-2]]])
def test_partition_rejected(wrong):
    with pytest.raises(ValueError):
        groups(wrong, MLA)


@pytest.mark.parametrize(
    "tokens,blocks", [(1, 4), (4097, 4), (5760, 4), (5761, 5), (8193, 5), (11520, 5), (11521, 6)]
)
def test_request_pool_reconciliation(tokens, blocks):
    case = plan(tokens, KDA, MLA)
    assert case["selected"] is False
    assert case["block_bytes"] == 159252480
    assert case["request_blocks"] == blocks
    assert case["request_block_bytes"] == blocks * 159252480
    assert case["null_block_id"] == 0 and case["null_block_bytes"] == 159252480
    assert case["request_and_null_bytes"] == (blocks + 1) * 159252480
    assert case["active_bytes"] == 449372160 + tokens * 27648
    assert case["kda_padding_bytes"] == 8478720
    assert case["unused_layer_bytes"] == 19906560
    assert case["mla_tail_bytes"] == (-tokens) % 5760 * 27648
    for field in (
        "pool_blocks",
        "pool_budget_bytes",
        "allocated_pool_bytes",
        "free_blocks",
        "kernel_block_tokens",
        "deployment_max_tokens",
    ):
        assert case[field] is None


@pytest.mark.parametrize("tokens", [0, True, 1.5])
def test_invalid_length(tokens):
    with pytest.raises(ValueError):
        plan(tokens, KDA, MLA)
