"""Independent one-row boundary examples, including the first and last calls."""

import pytest

from model2hardware.attnres_access import audit, boundary
from model2hardware.attnres_analysis import call_schedule


@pytest.mark.parametrize(
    "blocks,delta,save,reads,writes",
    [
        (0, False, True, 1, 2),
        (1, False, False, 2, 1),
        (1, True, False, 3, 2),
        (1, True, True, 3, 3),
        (8, True, False, 10, 2),
    ],
)
def test_one_row(blocks, delta, save, reads, writes):
    row = boundary(blocks, delta, save)
    assert sum(v for k, v in row.items() if k.endswith("_read")) == reads * 14336
    assert sum(v for k, v in row.items() if k.endswith("_write")) == writes * 14336
    assert row["delta_read"] == row["prefix_write"] == 14336 * delta
    assert row["block_write"] == 14336 * save


@pytest.mark.parametrize(
    "args",
    [
        (-1, False, False),
        (9, True, False),
        (8, True, True),
        (True, True, False),
        (2, 1, False),
        (2, True, 0),
    ],
)
def test_bad_flags_or_overflow(args):
    with pytest.raises(ValueError):
        boundary(*args)


def test_cross_layer_stream():
    calls = call_schedule(93, 12)
    blocks = []
    reads = writes = 0
    for i, c in enumerate(calls):
        assert c["num_blocks"] == len(blocks)
        save = i in range(0, 186, 24)
        assert c["block_write_idx"] == (len(blocks) if save else -1)
        delta = i != 0 and i not in range(1, 186, 24)
        assert (c["delta_from"] is not None) == delta
        access = boundary(len(blocks), delta, save)
        reads += access["prefix_read"] + access["delta_read"] + access["block_read"]
        writes += access["output_write"] + access["prefix_write"] + access["block_write"]
        if save:
            blocks.append(i)
    assert calls[-1]["delta_from"] == "layer.092.mlp"
    assert (reads, writes) == (16930816, 5347328)


def test_reject_unverified_reference(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="F06-I04"):
        audit(path)


def test_saved_contents_outlive_prefix():
    from model2hardware.attnres_access import windows

    usage = windows(
        [
            dict(prefix_backing="embed", saved_block="b0"),
            dict(prefix_backing="attn", saved_block=None),
            dict(prefix_backing="attn", saved_block="b1"),
            dict(prefix_backing="next", saved_block=None),
        ]
    )
    assert [(r["start"], r["end_exclusive"]) for r in usage["prefix_uses"]] == [
        (0, 1),
        (1, 3),
        (3, 4),
    ]
    assert [(r["slot"], r["start"], r["end_exclusive"]) for r in usage["block_contents"]] == [
        (0, 0, 4),
        (1, 2, 4),
    ]
