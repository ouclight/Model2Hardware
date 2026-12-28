"""Offline D05 checks for the two Kimi 3 v20 baseline reports."""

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
        page.click("#learn-layers")
        page.wait_for_selector("#guide")
        layers = page.evaluate("""() => {
          const s = document.getElementById("guide-select"), result = [];
          for (let i = 0; i < s.options.length; i++) {
            s.selectedIndex = i;
            s.dispatchEvent(new Event("change"));
            if (!document.getElementById("guide-q").hidden) result.push(i+1);
          }
          return result;
        }""")
        assert layers == [n for n in range(1, 93) if n % 4], layers
        dialog = page.locator("#q-lesson")
        content = page.locator("#q-content")
        tabs = page.locator("#q-menu button")
        for number in (1, 91, 2):
            page.select_option("#guide-select", index=number - 1)
            key = page.input_value("#guide-select") + ".attention.q_proj"
            page.click("#guide-q")
            dialog.wait_for()
            assert f"第 {number} 层" in page.inner_text("#q-title")
            assert key in page.inner_text("#q-source")
            if number != 2:
                page.click("#q-close")
        assert page.inner_text("#q-x") == "[1, 1, 7168]"
        assert page.inner_text("#q-weight") == "[7168, 12288]"
        assert page.inner_text("#q-out") == "[1, 1, 12288]"
        content.locator("summary").click()
        assert "2 × 4 + 3 × 5 = 23" in content.inner_text()
        tabs.nth(1).click()
        for expected in ("88080384 MAC", "176160768 FLOP"):
            assert expected in content.inner_text(), content.inner_text()
        page.screenshot(path=out / "math.png")
        tabs.nth(2).click()
        assert content.locator(".q-row").count() == 3
        assert "[12288, 7168]" in content.inner_text() and "BF16" in content.inner_text()
        page.screenshot(path=out / "formats.png")
        content.locator("summary").first.click()
        assert "计算 未知" in content.inner_text(), content.inner_text()
        tabs.nth(3).click()
        assert content.inner_text().count("总量未知") == 3
        for subtotal in (707854336, 176175104, 98752):
            assert f"已知小计 {subtotal} B" in content.inner_text(), content.inner_text()
        page.screenshot(path=out / "memory.png")
        page.click("#q-engineer")
        page.wait_for_function(
            """id=>document.querySelector('#graph g.selected')?.dataset.nodeId===id
          && document.getElementById('detail-content').dataset.recordId===id""",
            arg=key,
        )
        page.wait_for_selector("#node-q")
        assert "7168" in page.inner_text(".op-note")
        page.click("#node-q")
        dialog.wait_for()
        assert not page.is_visible("#q-engineer")
        page.keyboard.press("Escape")
        assert page.is_visible("#node-q") and not dialog.is_visible()
        page.click("#mode-learn")
        page.set_viewport_size({"width": 375, "height": 812})
        page.click("#guide-q")
        dialog.wait_for()
        for i in range(4):
            tabs.nth(i).click()
            assert dialog.evaluate("d => d.scrollWidth <= d.clientWidth")
            if i == 1:
                page.screenshot(path=out / "phone.png")
        page.click("#q-close")
        browser.close()
    assert not errors, errors
    result = {
        "browser": engine,
        "html_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "layers": layers,
        "selected": key,
        "errors": errors,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
