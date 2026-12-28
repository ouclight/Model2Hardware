"""D10 must reject mismatched or incomplete acceptance receipts."""

import pytest

from evals.m3.accept_d10 import check_browser


@pytest.mark.parametrize(
    "field,value",
    [
        ("browser", "firefox"),
        ("html_sha256", "earlier"),
        ("status", "failed"),
        ("console_errors", ["exception"]),
        ("external_requests", ["unexpected"]),
    ],
)
def test_d10_smoke_identity_and_offline(field, value):
    row = {
        "browser": "chromium",
        "html_sha256": "candidate",
        "status": "functional_checks_passed",
        "console_errors": [],
        "external_requests": [],
    }
    check_browser(row, "chromium", "candidate", "smoke")
    row[field] = value
    with pytest.raises(ValueError):
        check_browser(row, "chromium", "candidate", "smoke")


@pytest.mark.parametrize(
    "suite,fields",
    [
        ("layers", {"status": "passed", "layers": 92}),
        ("nodes", {"layers": list(range(69))}),
        ("modules", {"topics": [None] * 93, "visited": []}),
        ("data", {"categories": ["repeated"] * 12}),
        ("playback", {"visited": []}),
        ("history", {"checked": 62}),
    ],
)
def test_d10_rejects_short_runs(suite, fields):
    row = {"browser": "firefox", "html_sha256": "candidate", "errors": [], **fields}
    with pytest.raises(ValueError):
        check_browser(row, "firefox", "candidate", suite)
