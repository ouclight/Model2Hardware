"""F07-A small examples independent of product aggregation."""

import itertools

import pytest

from model2hardware.activation_liveness import audit, peak, workspace_example


def test_nested_repeated_and_adjacent_aliases():
    intervals = [("a", 0, 5), ("a", 1, 3), ("a", 5, 6), ("b", 2, 4), ("b", 5, 6), ("c", 6, 7)]
    # Highest byte count is at step 6, distinct from the first maximum ID count.
    assert peak(intervals, {"a": 4, "b": 8, "c": 20}) == dict(
        max_live_ids=2, first_step=2, peak_bytes=20
    )
    assert peak(intervals, {"a": 4, "b": None, "c": 20})["peak_bytes"] is None


def test_enumerated_against_live_sets():
    ranges = list(itertools.combinations(range(5), 2))
    for one, two, three in itertools.product(ranges, repeat=3):
        windows = [("x", *one), ("x", *two), ("y", *three)]
        sizes = {"x": 3, "y": 7}
        sets = [{sid for sid, start, end in windows if start <= i < end} for i in range(5)]
        counts = list(map(len, sets))
        assert peak(windows[::-1], sizes) == dict(
            max_live_ids=max(counts),
            first_step=counts.index(max(counts)),
            peak_bytes=max(sum(sizes[k] for k in live) for live in sets),
        )


@pytest.mark.parametrize(
    "ranges,sizes",
    [
        ([], {}),
        ([("a", 0, 1)], {}),
        ([("a", 0, 1)], {"a": 1, "b": 0}),
        ([("a", False, 1)], {"a": 1}),
        ([("a", 1, 1)], {"a": 1}),
        ([("a", -1, 2)], {"a": 0}),
        ([("a", 0, 1)], {"a": -1}),
        ([("a", 0, 1)], {"a": True}),
        ([("", 0, 1)], {"": 1}),
    ],
)
def test_invalid_lifetimes(ranges, sizes):
    with pytest.raises(ValueError):
        peak(ranges, sizes)


@pytest.mark.parametrize(
    "tokens,splits", [(1, 1), (1023, 1), (1024, 2), (1536, 4), (4097, 8), (8193, 16)]
)
def test_workspace_is_one_call(tokens, splits):
    example = workspace_example(tokens)
    assert example["selected"] is False and example["actual_workspace_reservation_bytes"] is None
    assert example["call"]["logits_B"] == splits * 196992
    assert example["three_buffers"]["peak_bytes"] == splits * 196992 + 98496
    assert example["pv_write_already_counted_bytes"] == example["zeros_payload_bytes"] == 98496
    assert example["minimum_sms"] == max(1, splits // 2)


@pytest.mark.parametrize("tokens", [True, 0, -1, 1.5])
def test_invalid_length(tokens):
    with pytest.raises(ValueError):
        workspace_example(tokens)


def test_unverified_artifact_rejected_before_parsing(tmp_path):
    path = tmp_path / "untrusted.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="F06-I04"):
        audit(path)
