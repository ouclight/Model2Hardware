"""Independent examples for F07-E MLA projections, gate and split attention."""

import pytest

from model2hardware.mla_activation import audit, evidence, merged_usage, plan, scratch


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("temporary", [False, True])
def test_unique_boundary_owners(split, temporary):
    case = plan(split, temporary)
    assert case["selected"] is False
    assert case["read_per_layer"] == 95232 + 14336 * split + 24576 * temporary
    assert case["write_per_layer"] == 108672 + 24576 * temporary
    owners = [op["owner"] for op in case["operations"]]
    assert len(set(owners)) == len(owners) == 6 + split + temporary
    assert ("g_proj" in owners) == split
    assert ("output_sigmoid" in owners) == temporary
    assert not set(owners) & {"q_absorb", "q_concat", "v_expand", "pv", "kv_concat", "cache_append"}
    views = case["projection_views"]
    assert views["kv_shared"] == ["qkv", 4096, 128]
    assert views["g_proj"] == (["gate", 0, 24576] if split else ["qkv", 4224, 24576])
    buffers = {}
    for sid, start, length in views.values():
        assert start == buffers.get(sid, 0)
        buffers[sid] = start + length
    assert sum(buffers.values()) == 28800


@pytest.mark.parametrize("a,b", [(0, True), (False, 1), (True, None), ("false", False)])
def test_unknown_projection_or_lowering(a, b):
    with pytest.raises(ValueError):
        plan(a, b)


@pytest.mark.parametrize("n,k", [(1, 1), (4097, 8), (8193, 16)])
def test_scratch_accounting(n, k):
    case = scratch(n)
    for materialized in (False, True):
        usage = merged_usage(case, materialized)
        assert usage["first_payload_peak_step"] == 7
        assert usage["local"]["peak_bytes"] == 262464 + 196992 * k
        assert usage["local"]["first_step"] == 5
        assert any(name == "sigmoid" for name, *_ in usage["intervals"]) == materialized
    assert case["mid_read_bytes"] == case["mid_write_bytes"] == 196992 * k
    assert case["three_buffer_payload_bytes"] == 98496 + 196992 * k
    assert case["initialization_traffic_bytes"] is case["actual_reservation_bytes"] is None
    assert case["request_aligned_bytes"] == (197120 if k == 1 else k * 196992)
    assert case["selected"] is False


def test_pinned_norm_and_call_sites():
    from pathlib import Path

    proofs = {p["path"]: p["sha256"] for p in evidence(Path("sources"))}
    assert len(proofs) == 8
    assert proofs["vllm/models/common/ops/fused_qk_rmsnorm.py"] == (
        "7506eec7bd133d93774ff3d8e49d106ffebf99d6e83fb113302f43874fe94e8c"
    )


def test_reject_unreviewed_export(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="F06-I04"):
        audit(path)
