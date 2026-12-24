"""Conditional F07-D KDA access and allocation examples."""

import pytest

from model2hardware.kda_activation import additions, audit, split_layout, usage


def test_merged_row_byte_offsets():
    row = split_layout(96, 128)
    assert row["row_bytes"] == 98752
    assert row["padding_bytes"] == 0
    assert [v["offset_bytes"] for v in row["slices"].values()] == [
        0,
        24576,
        49152,
        73728,
        98304,
        98560,
    ]
    assert sum(v["size_bytes"] for v in row["slices"].values()) == row["row_bytes"]


@pytest.mark.parametrize("heads,width", [(1, 1), (2, 7), (3, 8), (96, 128)])
def test_projection_partition(heads, width):
    row = split_layout(heads, width)
    cursor = 0
    for name in ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj"):
        part = row["slices"][name]
        assert part["offset_bytes"] == cursor
        cursor += part["size_bytes"]
    assert cursor == 2 * (4 * heads * width + heads + width)
    assert 0 <= row["padding_bytes"] < 32
    assert row["row_bytes"] == cursor + row["padding_bytes"]
    assert row["row_bytes"] % 32 == 0


@pytest.mark.parametrize("args", [(True, 1), (2, False), (0, 1), (2, -1), (1.0, 2)])
def test_invalid_layout(args):
    with pytest.raises(ValueError):
        split_layout(*args)


def test_single_real_copy_and_no_duplicate_credits():
    plan = additions()
    by_op = {r["operation"]: r for r in plan}
    assert len(by_op) == len(plan) == 7
    copy = by_op["copy_to_core"]
    assert copy["owner"] == "runtime.copy_to_core"
    assert by_op["recurrent_tmp"]["owner"] == "recurrence.cast_back"
    assert copy["read_bytes"] == copy["write_bytes"] == 24576
    assert by_op["recurrent_tmp"]["write_bytes"] == 24576
    assert sum(r["read_bytes"] for r in plan) == 88512
    assert sum(r["write_bytes"] for r in plan) == 186816
    assert not any(r["owner"].startswith(("output_", "convolution.")) for r in plan)


def test_core_and_recurrent_result_are_distinct():
    report = usage()
    active = [
        {name: size for name, start, end, size in report["intervals"] if start <= step < end}
        for step in range(len(report["steps"]))
    ]
    assert max(sum(a.values()) for a in active) == report["local"]["peak_bytes"] == 246208
    assert set(active[4]) == {"merged", "raw_gate", "conv_out", "recurrent_tmp", "core"}
    assert active[5]["core"] == active[5]["recurrent_tmp"] == 24576
    assert set(active[6]) == {"merged", "core", "rstd"}
    assert set(active[7]) == {"core", "projected"}


def test_invalid_artifact(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="F06-I04"):
        audit(path)
