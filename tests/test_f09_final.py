"""Check final evidence joins and guard against silently closing partial analysis."""

from pathlib import Path

import pytest

from evals.m2.audit_f09_final import OPEN, check_matrix, compare_study, digest


def matrix():
    rows = []
    pins = {}
    records = {}
    for mode in ("fused", "materialized"):
        for i in range(8):
            key = f"{mode}-{i}"
            pins[key] = str(i) + mode
            row = dict(mode=mode, sha256=pins[key], metric_rows=98422 if i else 98398)
            rows.append(dict(row, scene=str(i)))
            records[key] = dict(
                row, name=str(i), unknown=[254, 1324, 1462], unsupported=0, nodes=18392
            )
    return (
        dict(
            completeness="partial",
            semantic_coverage="not_verified",
            scenarios=rows,
            **dict.fromkeys(OPEN),
        ),
        pins,
        records,
    )


@pytest.mark.parametrize("field", [*OPEN, "completeness", "semantic_coverage"])
def test_reject_promoted_scope(field):
    data, pins, records = matrix()
    check_matrix(data, pins, records)
    data[field] = 0
    with pytest.raises(ValueError, match="scope"):
        check_matrix(data, pins, records)


@pytest.mark.parametrize(
    "field", ["sha256", "unsupported", "metric_rows", "mode", "name", "unknown", "nodes"]
)
def test_reject_receipt_drift(field):
    data, pins, records = matrix()
    records["materialized-1"][field] = None
    with pytest.raises(ValueError, match="materialized-1"):
        check_matrix(data, pins, records)


def test_reject_duplicate():
    data, pins, records = matrix()
    data["scenarios"][0] = data["scenarios"][1]
    with pytest.raises(ValueError, match="scenarios"):
        check_matrix(data, pins, records)


def test_study_artifacts(tmp_path: Path):
    fresh, prior = tmp_path / "fresh", tmp_path / "prior"
    for path in (fresh, prior):
        path.mkdir()
        (path / "summary.json").write_text("{}")
    h = digest(fresh / "summary.json")
    assert compare_study(fresh, prior, h) == {"summary.json": h}
    with pytest.raises(ValueError):
        compare_study(fresh, prior, "")
    (fresh / "summary.json").write_text("[]")
    with pytest.raises(ValueError):
        compare_study(fresh, prior, h)
    (fresh / "summary.json").unlink()
    with pytest.raises(ValueError):
        compare_study(fresh, prior, h)
