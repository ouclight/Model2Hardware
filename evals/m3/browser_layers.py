"""D04 offline layer checks against the M0 table. Screenshots are for human review."""

import csv
import hashlib
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def audit(report: Path, engine: str, table: Path, out: Path):
    with table.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 93
    kinds = {("KDA", "dense"): "A", ("KDA", "MoE"): "B", ("MLA", "MoE"): "C"}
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
        page.locator("#learn-layers").press("Enter")
        page.wait_for_selector("#guide")
        tiles = page.locator("#guide .tile")
        assert tiles.count() == 93 and page.locator("#guide-middle .layer-row").count() == 22
        assert page.locator("#guide-middle").is_hidden()
        assert page.locator("#guide-prev").is_disabled()
        assert page.locator("#guide .tile:visible").count() == 5
        page.screenshot(path=str(out / "folded.png"), full_page=True)
        for kind, i in [("B", 1), ("C", 3), ("A", 0)]:
            page.click(f'#guide-types [data-kind="{kind}"]')
            assert page.locator("#guide-select").evaluate("s=>s.selectedIndex") == i
        page.click("#guide-repeat summary")
        for i, row in enumerate(rows):
            assert int(row["code_index"]) == i and int(row["display_layer"]) == i + 1
            kind = kinds[row["attention"], row["ffn"]]
            tile = tiles.nth(i)
            tile.click()
            assert tile.get_attribute("aria-pressed") == "true"
            assert tile.inner_text().split()[0] == kind + str(i + 1)
            assert page.input_value("#guide-select") == tile.get_attribute("data-layer")
            assert page.input_value("#learn-target") == page.input_value("#guide-select")
            assert f"第 {i + 1} 层" in page.inner_text("#guide-number")
            assert page.inner_text("#guide-number").endswith("Layer " + str(i))
            assert page.inner_text("#guide-name").startswith(kind)
            assert page.locator("#guide-block").is_visible() == (row["attnres_new_block"] == "True")
            assert ("压缩" in page.inner_text("#guide-att-text")) == (kind == "C")
            assert ("896" in page.inner_text("#guide-ffn-text")) == (kind != "A")
        assert page.locator("#guide-next").is_disabled()
        page.click("#guide-prev")
        assert page.inner_text("#guide-name").startswith("C")
        page.click("#guide-next")
        page.click('#guide-types [data-kind="C"]')
        page.click("#guide-repeat summary")
        page.click("#guide-next")
        assert page.locator("#guide-middle").is_visible()
        assert page.input_value("#guide-select").endswith(".004")
        page.select_option("#guide-select", index=24)
        key = page.input_value("#guide-select")
        page.screenshot(path=str(out / "expanded.png"), full_page=True)
        page.click("#guide-repeat summary")
        assert "已选第 25 层" in page.inner_text("#guide-range")
        page.click("#guide-jump")
        page.wait_for_function(
            """id=>document.querySelector('#graph g.selected')?.dataset.nodeId===id
          && document.getElementById('detail-content').dataset.recordId===id""",
            arg=key,
        )
        page.click("#mode-learn")
        page.wait_for_selector("#guide")
        assert page.input_value("#guide-select") == key
        page.click("#mode-engineer")
        page.select_option("#layer-jump", index=93)
        page.wait_for_function("()=>document.getElementById('scope').textContent.endsWith('.092')")
        page.click("#mode-learn")
        page.wait_for_selector("#guide")
        assert page.input_value("#guide-select").endswith(".092")
        page.set_viewport_size({"width": 375, "height": 812})
        page.click('#guide-types [data-kind="B"]')
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(out / "phone.png"), full_page=True)
        page.click("#guide-back")
        page.wait_for_selector("#learn-home")
        assert page.input_value("#learn-target").endswith(".001")
        assert page.locator("#learn-next").is_visible()
        assert not errors, errors
        result = {
            "browser": engine,
            "version": browser.version,
            "layers": len(rows),
            "status": "passed",
            "html_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
            "visual_acceptance": "requires_human_review",
        }
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        browser.close()


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
