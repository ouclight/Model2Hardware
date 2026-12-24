"""F07-C independent checks for buffer reuse and finalize conditions."""

import pytest

from model2hardware.moe_activation import access_plan, audit, flow, workspace


@pytest.mark.parametrize(
    "m,t,n,k", [(1, 16, 3072, 3584), (2, 3, 4, 10), (1, 1, 10, 4), (3, 2, 4, 4)]
)
def test_workspace_reuses_views(m, t, n, k):
    result = workspace(m, t, n, k)
    assert result["workspace2_bytes"] == max(4 * m * t * n, 2 * m * t * k)
    assert result["workspace13_bytes"] == max(2 * m * t * n, 2 * m * t * k)
    assert result["separate_output_bytes"] == 2 * m * k
    assert result["temporary_peak_bytes"] is result["actual_reservation_bytes"] is None


@pytest.mark.parametrize(
    "args", [(0, 1, 1, 1), (1, True, 2, 3), (1, 2, 0, 4), (1, 2, 3, -1), (1, 1, 1, 1.0)]
)
def test_invalid_dimensions(args):
    with pytest.raises(ValueError):
        workspace(*args)


def test_alias_changes_only_finalize_copy():
    direct = access_plan(True)
    copied = access_plan(False)
    assert copied.pop(6) == dict(
        owner="selected_experts.combine",
        operation="finalize_copy",
        read_bytes=7168,
        write_bytes=7168,
    )
    assert direct == copied
    assert len({r["owner"] for r in direct}) == 12
    assert sum(r["read_bytes"] for r in direct) == 539648
    assert sum(r["write_bytes"] for r in direct) == 514560
    assert direct[-1]["read_bytes"] == 2 * direct[-1]["write_bytes"] == 28672
    assert workspace(1, 16, 3072, 3584)["simultaneous_payload_bytes"] == 311296


@pytest.mark.parametrize("alias", [None, 0, 1, "False"])
def test_unknown_alias_not_interpreted_as_copy(alias):
    with pytest.raises(ValueError):
        access_plan(alias)


def test_invalid_reference(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"{}")
    with pytest.raises(ValueError, match="F06-I04"):
        audit(bad)


@pytest.mark.parametrize("alias", [True, False])
def test_buffer_use_and_copy(alias):
    trace = flow(alias)
    uses = trace["workspace_uses"]
    assert len(uses) == (3 if alias else 4)
    occupied = set()
    for _, sid, begin, end in uses:
        for step in range(begin, end):
            assert (sid, step) not in occupied
            occupied.add((sid, step))
    assert trace["merge_live_payload_bytes"] == 43008
    assert trace["operations"][-1]["inputs"] == ["projected", "shared_output"]
    assert trace["operations"][5]["output"] == ("reduced" if alias else "staged")
