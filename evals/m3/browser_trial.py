"""Synthetic form checks only. No participant responses or scores are retained."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def audit():
    with sync_playwright() as pw:
        for engine in ("chromium", "firefox"):
            browser = getattr(pw, engine).launch()
            page = browser.new_page(offline=True, viewport={"width": 375, "height": 812})
            errors = []
            page.on("pageerror", lambda e, errors=errors: errors.append(str(e)))
            page.on(
                "request",
                lambda r, errors=errors: errors.append(r.url)
                if not r.url.startswith(("file:", "blob:"))
                else None,
            )
            page.goto(Path("docs/review/M3D10_TRIAL.html").resolve().as_uri())
            assert page.is_disabled("#save") and page.locator("details[open]").count() == 0
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.check("#done")
            for i in range(10):
                assert page.is_disabled("#save")
                page.check(f'input[name=q{i}][value="{int(i < 7)}"]')
            assert "未达到建议线" in page.inner_text("#total")
            page.check('input[name=q7][value="1"]')
            assert page.inner_text("#total").endswith("10　达到建议线")
            page.uncheck("#done")
            assert page.is_disabled("#save")
            page.check("#done")
            page.fill("#notes", "synthetic")
            with page.expect_download() as event:
                page.click("#save")
            payload = json.loads(event.value.path().read_bytes())
            assert payload["score"] == 8 and payload["notes"] == "synthetic"
            assert len(payload["results"]) == 10 and payload["complete"]
            assert payload["report_sha256"] == page.inner_text("#hash")
            assert not errors, errors
            browser.close()
            print(engine, "synthetic controls passed")


if __name__ == "__main__":
    audit()
