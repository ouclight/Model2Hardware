"""Independent boundaries for F03-B, with no external installation."""

import pytest

from model2hardware.linear_path_sources import mla_memory_sources
from model2hardware.mla_memory import page_case, triton_case, verify_flashinfer


def test_memory_receipt():
    files = mla_memory_sources()["files"]
    assert len(files) == 7
    assert sum(f["path"].endswith(".cu") for f in files) == 1


def test_bad_wheel_rejected_before_zip(tmp_path):
    wheel = tmp_path / "bad.whl"
    wheel.write_bytes(b"not a distribution")
    with pytest.raises(ValueError, match="wheel size"):
        verify_flashinfer(wheel)


@pytest.mark.parametrize("tokens,count,tail", [(1, 1, 15), (16, 1, 0), (17, 2, 15), (31, 2, 1)])
def test_page_boundary(tokens, count, tail):
    p = page_case(tokens, 16, 10, 96)
    assert p["pages_per_layer"] == count
    assert p["unused_tail_B"] == tail * 10
    assert p["last_token_page_index"] * 16 + p["last_token_offset"] == tokens - 1
    assert count * p["page_payload_B"] - p["unused_tail_B"] == tokens * 10


@pytest.mark.parametrize(
    "page,framework,cute",
    [(16, False, True), (32, True, True), (64, True, True), (96, True, False), (128, True, True)],
)
def test_distinct_page_gates(page, framework, cute):
    p = page_case(4097, page, 1152, 96)
    assert p["triton_block_gate"]
    assert p["flashinfer_block_gate"] is framework
    assert p["cute_monolithic_head_page_gate"] is cute
    assert not page_case(1, page, 2, 129)["cute_monolithic_head_page_gate"]


def test_masked_splits_and_alignment():
    # 8 slots, 9 visible tokens partitioned into 2+2+2+2+1.
    r = triton_case(9, 4096, 4, 3, 2)
    assert r["split_width"] == 2
    assert r["nonempty_splits"] == 5
    assert r["mid_write_B"] == r["mid_read_B"] == 180
    assert r["logits_B"] == 288
    assert r["manager_aligned_request_B"] == 512


def test_capped_splits_and_real_geometry():
    r = triton_case(4097, 4097, 3, 96, 512)
    assert r["splits"] == r["head_groups"] == 6
    assert r["logits_B"] == 6 * 196992
    assert r["output_write_B"] == 98304
    assert r["lse_write_B"] == 192
    assert triton_case(4097, 4097, 4, 96, 512)["mid_read_B"] == 1575936


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_reject_bad_geometry(bad):
    with pytest.raises(ValueError):
        page_case(1, bad, 2, 96)
    with pytest.raises(ValueError):
        triton_case(bad, 10, 4, 96, 512)
    with pytest.raises(ValueError):
        triton_case(11, 10, 4, 96, 512)


def test_memory_report_scopes(monkeypatch):
    from model2hardware import mla_memory
    from model2hardware.mla_analysis import payloads

    # Isolate the accounting layer from the large v2 fixture and external archive.
    monkeypatch.setattr(mla_memory, "verify_flashinfer", lambda path: {})
    monkeypatch.setattr(mla_memory, "mla_memory_sources", lambda root: {})
    base = {
        "summary": {"history": 0, "cache_read_B": None, "selected_backend": None},
        "selector": {"num_heads": 96},
        "layers": [payloads(0, 96, 512, 64, 128, 128) for _ in range(2)],
        "assumptions": [],
    }
    monkeypatch.setattr(mla_memory, "audit_mla", lambda artifact, root: base)
    report = mla_memory.audit_memory(None, None)
    row = report["layers"][0]
    assert row["concat_read_including_slot_B"] == 111752
    assert row["concat_write_including_insert_B"] == 111744
    assert row["triton_query_read_B"] == 110592
    assert report["summary"]["triton_unique_cache_read_B"] == 2304
    assert report["summary"]["triton_grouped_cache_load_B"] == 13824
    assert report["summary"]["cache_read_B"] is report["summary"]["selected_backend"] is None
    assert not report["flashinfer"]["selected"] and not report["triton"]["selected"]
    assert report["triton"]["manager_reservation_B"] is None
    assert report["triton"]["uncapped_case"]["logits_B"] == 196992
    assert report["summary"]["cold_shared_kv_b_payload_B"] == 2 * 24576 * 512 * 2
    views = report["cold_kv_b_views"]
    for name, coords, expected in [
        ("uk_t", (7, 6, 3), (7 * 256 + 6) * 512 + 3),
        ("uv", (7, 3, 6), (7 * 256 + 128 + 6) * 512 + 3),
    ]:
        view = views[name]
        assert (
            view["offset"] + sum(x * y for x, y in zip(view["stride"], coords, strict=True))
            == expected
        )
