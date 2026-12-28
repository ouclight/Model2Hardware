"""Offline D06 checks for the two Kimi 3 v20 baseline reports."""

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
        groups = page.evaluate("""() => {
          const menu = document.getElementById("guide-select");
          return Array.from(menu.options, (_,i) => {
            menu.selectedIndex=i; menu.dispatchEvent(new Event("change"));
            return Array.from(document.querySelectorAll("#guide-topics button"),b=>b.dataset.topic);
          });
        }""")
        assert len(groups) == 93
        for n, group in enumerate(groups, 1):
            attention = "MLA" if n % 4 == 0 or n == 93 else "KDA"
            assert set(group) == {"AttnRes", attention} | ({"MoE"} if n > 1 else set()), (n, group)
        dialog = page.locator("#module-lesson")
        links = page.locator("#module-anchors button")
        steps = page.locator("#module-list button")
        visited = []
        for number, name, step, suffix in [
            (1, "AttnRes", 0, "pre_attention.prefix_only"),
            (13, "AttnRes", 1, "attention_prefix.reset"),
            (2, "AttnRes", 1, "attention_prefix.add"),
            (2, "KDA", 3, "attention.recurrence.update"),
            (4, "MLA", 2, "attention.cache_read"),
            (93, "MoE", 1, "ffn.router.gather"),
        ]:
            page.select_option("#guide-select", index=number - 1)
            layer = page.input_value("#guide-select")
            page.click(f'[data-topic="{name}"]')
            dialog.wait_for()
            assert page.inner_text("#module-layer") == f"第 {number} 层 · {name}"
            assert steps.count() == (5 if name == "KDA" else 4)
            for i in range(steps.count()):
                steps.nth(i).click()
                assert steps.nth(i).get_attribute("aria-pressed") == "true"
                assert links.count() > 0 and page.inner_text("#module-text")
                assert all(
                    k.startswith(layer + ".")
                    for k in links.evaluate_all("a=>a.map(b=>b.dataset.nodeId)")
                )
            steps.nth(step).click()
            page.click("#module-question")
            assert page.is_visible("#module-answer")
            page.screenshot(path=out / f"{name}-{number}.png")
            page.click("#module-links summary")
            key = layer + "." + suffix
            page.click(f'#module-anchors [data-node-id="{key}"]')
            page.wait_for_function(
                """id=>document.querySelector('#graph g.selected')?.dataset.nodeId===id
                && document.getElementById('detail-content').dataset.recordId===id""",
                arg=key,
            )
            visited.append(key)
            page.click("#mode-learn")
            page.wait_for_selector("#guide")
            assert page.input_value("#guide-select") == layer
        page.set_viewport_size({"width": 375, "height": 812})
        page.select_option("#guide-select", index=1)
        page.click('[data-topic="KDA"]')
        dialog.wait_for()
        steps.last.click()
        page.click("#module-links summary")
        assert dialog.evaluate("d=>d.scrollWidth<=d.clientWidth")
        page.screenshot(path=out / "phone.png")
        page.keyboard.press("Escape")
        assert not dialog.is_visible()
        browser.close()
    assert not errors, errors
    result = {
        "browser": engine,
        "html_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "topics": groups,
        "visited": visited,
        "errors": errors,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
