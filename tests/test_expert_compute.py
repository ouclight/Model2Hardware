"""Independent small scalar references for the pinned MXFP4 specialization."""

import json
import math
import struct
from pathlib import Path

import pytest

from model2hardware.expert_compute import audit, counts
from model2hardware.linear_path_sources import EXPERT_COMPUTE, expert_compute_sources


def bf16(bits):
    return struct.unpack(">f", struct.pack(">I", bits << 16))[0]


def test_e2m1_bit_placement_and_rebias():
    for code in range(16):
        bits = ((code & 8) << 12) | ((code & 7) << 6)
        expected = (0, 0.5, 1, 1.5, 2, 3, 4, 6)[code % 8]
        value = bf16(bits) * 2**126
        assert abs(value) == expected
        assert math.copysign(1, value) == (-1 if code >= 8 else 1)


def test_scale_shift_limits():
    for code in range(1, 255):
        assert bf16(code << 7) == 2.0 ** (code - 127)
    assert bf16(0) == 0 != 2.0**-127
    assert not math.isfinite(bf16(255 << 7))


def test_group_cost():
    assert counts(3, 64, 2) == dict(
        packed_bytes=192,
        scale_bytes=12,
        credited_macs=384,
        credited_flops=768,
        conditional_rebias_multiplies=384,
        conditional_scale_multiplies=384,
    )


@pytest.mark.parametrize("shape", [(0, 32, 1), (1, 31, 1), (1, 0, 1), (2, 64, -1)])
def test_reject_partial_groups(shape):
    with pytest.raises(ValueError, match="MXFP4"):
        counts(*shape)


def test_reject_other_plan_before_source_access(tmp_path):
    p = tmp_path / "input.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="pinned"):
        audit(p, tmp_path)


def test_receipt():
    receipt = json.loads(Path("evals/m2/expert_compute_sources.json").read_bytes())
    assert [r["path"] for r in receipt["files"]] == ["LICENSE", *EXPERT_COMPUTE]
    assert len(set(EXPERT_COMPUTE)) == 8
    if (Path("sources/runtimes/vllm") / receipt["commit"] / "CMakeLists.txt").exists():
        assert expert_compute_sources() == receipt
