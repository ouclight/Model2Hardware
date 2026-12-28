"""Offline D09 checks for the two Kimi 3 v20 baseline reports."""

import hashlib
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def audit(report: Path, engine: str, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    errors = []
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        page = browser.new_page(offline=True, viewport={"width": 1440, "height": 900})
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on(
            "request", lambda r: errors.append(r.url) if not r.url.startswith("file:") else None
        )
        page.goto(report.resolve().as_uri(), timeout=120000)
        page.wait_for_selector("#learn-layers", timeout=60000)
        raw = (report.parent.parent / f"history-{report.parent.name}.json").read_bytes()
        data = json.loads(raw)
        page.click("#learn-history")
        dialog = page.locator("#history-view")
        dialog.wait_for()
        assert page.locator("#hc-chart tbody tr").count() == 3
        assert page.input_value("#hc-select") == "4096"
        rows = page.locator("#hc-chart tbody tr")
        checks = 0
        for metric in ("flops", "state", "logical_read", "logical_write"):
            page.click(f'[data-metric="{metric}"]')
            assert page.get_attribute(f'[data-metric="{metric}"]', "aria-pressed") == "true"
            assert ("总量未知" in page.inner_text("#hc-limit")) == (metric != "flops")
            assert rows.count() == 3
            page.screenshot(path=out / f"{metric}.png")
            page.check("#hc-all")
            assert rows.count() == 7
            for i, point in enumerate(data["points"]):
                section = ["conv", "recurrent", "kv"] if metric == "state" else ["KDA", "MLA"]
                original = [
                    point["state"][k] if metric == "state" else point[k][metric] for k in section
                ]
                values = [
                    m["value"] if metric == "flops" else m["known_subtotal"] for m in original
                ]
                assert rows.nth(i).locator("th").inner_text() == str(point["history"])
                assert rows.nth(i).locator("td span").all_inner_texts() == [
                    f"{v:,}" for v in values
                ]
                page.select_option("#hc-select", value=str(point["history"]))
                evidence = page.inner_text("#hc-evidence")
                assert point["sha256"] in evidence and data["formula"] in evidence
                for m in original:
                    assert m["status"] in evidence
                    assert m["formula_ref"] in evidence
                    if m["reason"]:
                        assert m["reason"] in evidence
                    checks += 1
            assert page.locator("#hc-chart .hc-bar div").evaluate_all(
                "bars=>bars.every(b=>b.style.width.endsWith('%'))"
            )
            page.select_option("#hc-select", value="5760")
            if metric == "logical_read":
                page.screenshot(path=out / "boundary.png")
            page.uncheck("#hc-all")
            assert page.input_value("#hc-select") == "4096"
            page.locator("#hc-details summary").click()
        with page.expect_download() as download:
            page.click("#hc-save")
        assert download.value.path().read_bytes() == raw
        page.set_viewport_size({"width": 375, "height": 812})
        page.click('[data-metric="state"]')
        assert dialog.evaluate("d=>d.scrollWidth<=d.clientWidth")
        page.screenshot(path=out / "phone.png")
        page.keyboard.press("Escape")
        assert not dialog.is_visible()
        assert "4096" in page.inner_text("#learn-context")
        browser.close()
    assert not errors, errors
    result = {
        "browser": engine,
        "html_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "comparison_sha256": hashlib.sha256(raw).hexdigest(),
        "checked": checks,
        "errors": errors,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
