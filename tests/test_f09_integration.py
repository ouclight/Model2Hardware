"""Small independent residency and implicit owner checks."""

import pytest

from evals.m2.audit_f09_integration import amount, implicit_owners, propagate


def test_shared_expert_storage_once():
    tree = {"root": None, "gate": "root", "up": "root", "down": "root"}
    used = propagate(tree, {"packed": {"gate", "up"}, "scale": {"gate", "up"}, "w2": {"down"}})
    assert used["gate"] == used["up"] == {"packed", "scale"}
    assert used["root"] == {"packed", "scale", "w2"}


@pytest.mark.parametrize("owners", [{"x": {"unknown"}}, {"x": set()}, {"x": {"loop"}}])
def test_no_silent_orphans(owners):
    with pytest.raises(ValueError):
        propagate({"root": None, "loop": "loop"}, owners)


def test_scale_ownership():
    assert implicit_owners("e.w13_weight_scale.storage", "phase") == {
        "e.gate_gather",
        "e.up_gather",
    }
    assert implicit_owners("e.w2_weight_scale.storage", "phase") == {"e.down_gather"}
    with pytest.raises(ValueError):
        implicit_owners("e.other_weight_scale.storage", "phase")


@pytest.mark.parametrize("bad", [None, False, -1, 0.5])
def test_incomplete_is_not_zero(bad):
    with pytest.raises(ValueError):
        amount(dict(status="incomplete", unit="B", known_subtotal=bad))
