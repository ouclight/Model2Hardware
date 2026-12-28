"""Offline D07 checks for the two Kimi 3 v20 baseline reports."""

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
        dialog = page.locator("#data-guide")
        menu = page.locator("#dg-menu button")
        seen = set()

        def choose(label, tag):
            item = page.locator("#dg-menu").get_by_role("button", name=label, exact=True)
            item.click()
            page.wait_for_function(
                """l=>document.querySelector('#dg-menu [aria-pressed=true]')?.textContent===l""",
                arg=label,
            )
            assert page.is_visible("#dg-tag .data-chip." + tag)
            assert page.inner_text("#dg-from") and page.inner_text("#dg-to")
            assert page.inner_text("#dg-id") and page.inner_text("#dg-note")
            seen.add(tag)

        page.click("#learn-data")
        dialog.wait_for()
        assert menu.count() == 6
        assert "未知" in page.inner_text("#dg-storage")
        for label, tag in zip(
            menu.all_inner_texts(),
            ("input", "weight", "feature", "index", "scores", "output"),
            strict=True,
        ):
            choose(label, tag)
        page.screenshot(path=out / "output.png")
        page.keyboard.press("Escape")
        page.click("#learn-layers")
        page.wait_for_selector("#guide")
        for number in (1, 2, 4, 13, 93):
            page.select_option("#guide-select", index=number - 1)
            layer = page.input_value("#guide-select")
            page.click("#guide-data")
            dialog.wait_for()
            assert f"第 {number} 层" in page.inner_text("#data-title")
            assert ("专家编号" in menu.all_inner_texts()) == (number != 1)
            choose("查询投影权重", "weight")
            assert page.inner_text("#dg-id").startswith(layer + ".attention.")
            choose("投影结果", "work")
            choose("寻址信息", "index")
            assert "93 个" in page.inner_text("#dg-count")
            if number != 1:
                choose("专家编号", "index")
                assert "[1, 1, 16]" in page.inner_text("#dg-shape")
            source = 1 + 12 * ((number - 1) // 12)
            choose(f"第 {source} 层保存的块", "block")
            assert f".layer.{source - 1:03}.block_write.copy.out" in page.inner_text("#dg-id")
            if number == 13:
                page.screenshot(path=out / "block.png")
            if number in (4, 93):
                choose("键投影视图", "view")
                assert "weight" in page.inner_text("#dg-role")
                choose("压缩 KV 缓存 · 读入", "kv")
                assert "4096" in page.inner_text("#dg-shape")
                choose("压缩 KV 缓存 · 写回", "kv")
                assert "4097" in page.inner_text("#dg-shape")
                if number == 4:
                    page.screenshot(path=out / "kv.png")
            else:
                choose("短卷积历史 · 读入", "conv")
                choose("递推状态 · 写回", "recurrent")
                if number == 2:
                    page.screenshot(path=out / "recurrent.png")
            assert "下一步" in page.inner_text("#dg-to")
            if number in (2, 4):
                key = page.inner_text("#dg-id")
                page.click("#dg-open")
                page.wait_for_function(
                    "k=>document.querySelector('#detail-content').dataset.recordId===k", arg=key
                )
                assert page.is_visible("#detail-content .data-chip")
                page.click("#mode-learn")
                page.wait_for_selector("#guide")
                assert page.input_value("#guide-select") == layer
            else:
                page.click("#dg-close")
        assert len(seen) == 12
        page.set_viewport_size({"width": 375, "height": 812})
        page.click("#guide-data")
        dialog.wait_for()
        choose("专家编号", "index")
        assert dialog.evaluate("d=>d.scrollWidth<=d.clientWidth")
        page.screenshot(path=out / "phone.png")
        page.keyboard.press("Escape")
        assert not dialog.is_visible()
        browser.close()
    assert not errors, errors
    result = {
        "browser": engine,
        "html_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "categories": sorted(seen),
        "errors": errors,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
