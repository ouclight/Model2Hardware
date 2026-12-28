"""D03 functional checks for v20 file reports. Screenshots require human review."""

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
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.on(
            "request", lambda r: errors.append(r.url) if not r.url.startswith("file:") else None
        )
        page.goto(report.resolve().as_uri(), timeout=120000)
        page.wait_for_selector("#learn", timeout=60000)
        assert page.locator("#workspace").is_hidden()
        assert "4096" in page.inner_text("#learn-context")
        assert "20.0" in page.inner_text("#learn-context")
        assert "not_verified" in page.inner_text("#report-status")
        assert page.locator(".step").count() == 5
        page.screenshot(path=str(out / "home.png"), full_page=True)
        for i, count in enumerate([1, 93, 2, 2, 1]):
            assert page.locator(".step").nth(i).get_attribute("aria-pressed") == "true"
            assert page.locator("#learn-target option").count() == count
            page.locator("#learn-next").press("Enter")
        assert page.locator("#learn-prev").is_disabled()
        page.click("#learn-next")
        page.click("#learn-prev")
        assert page.locator("#learn-prev").is_disabled()
        phase = "kimi3.decode.baseline.decode"

        def switch(learn):
            page.click("#mode-learn" if learn else "#mode-engineer")
            page.wait_for_selector("#learn" if learn else "#workspace")

        def jump(key):
            page.select_option("#learn-target", value=key)
            page.click("#learn-jump")
            page.wait_for_function(
                """id => {
                  const detail = document.getElementById('detail-content');
                  const selected = document.querySelector('#graph g.selected');
                  return document.getElementById('scope').textContent.endsWith(' · ' +
                    id.slice(0,id.lastIndexOf('.layer.') >= 0 ?
                      id.lastIndexOf('.layer.') : id.lastIndexOf('.'))) &&
                    selected?.dataset.nodeId === id && detail.dataset.recordId === id &&
                    detail.getAttribute('aria-busy') === 'false';
                }""",
                arg=key,
            )
            assert page.locator("#graph g.selected").get_attribute("data-node-id") == key

        for i, suffix in [
            (0, "embedding"),
            (2, "output"),
            (3, "lm_head"),
            (4, "sampling"),
            (1, "layer.092"),
        ]:
            page.locator(".step").nth(i).click()
            jump(phase + "." + suffix)
            switch(True)
            assert page.input_value("#learn-target") == phase + "." + suffix
        switch(False)
        page.click("#zoom-in")
        page.locator("#canvas").evaluate("c=>c.scrollTop=800")

        def state():
            return page.evaluate("""() => ['zoom-label','scope','detail-title'].map(
                id => document.getElementById(id).textContent).concat(
                document.getElementById('canvas').scrollTop)""")

        saved = state()
        assert saved[-1] > 0
        switch(True)
        page.locator(".step").nth(3).click()
        switch(False)
        assert state() == saved
        page.select_option("#layer-jump", value=phase + ".layer.024")
        page.wait_for_function(
            "() => document.getElementById('scope').textContent.endsWith('.024')"
        )
        switch(True)
        assert page.input_value("#learn-target") == phase + ".layer.024"
        page.set_viewport_size({"width": 375, "height": 812})
        page.locator("#learn-explain summary").first.click()
        assert "Token" in page.inner_text("#learn-terms")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(out / "phone.png"), full_page=True)
        jump(phase + ".layer.024")
        page.click("#close-details")
        page.wait_for_selector("#detail-panel", state="hidden")
        switch(True)
        assert not errors, errors
        result = {
            "browser": engine,
            "version": browser.version,
            "status": "passed",
            "html_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
            "visual_acceptance": "requires_human_review",
        }
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        browser.close()


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
