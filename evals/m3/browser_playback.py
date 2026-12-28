"""Offline D08 checks for the two Kimi 3 v20 baseline reports."""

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
        player = page.locator("#player")
        steps = []

        def check(suffix, number, total):
            page.wait_for_function(
                """s=>document.querySelector('#pl-id').textContent.endsWith(s)""",
                arg=suffix,
                timeout=15000,
            )
            assert player.is_visible()
            assert page.inner_text("#pl-count") == f"第 {number} 步 / {total}"
            assert page.input_value("#pl-seek") == str(number)
            assert page.locator("#pl-flow .pl-tensor").count() > 0
            assert page.input_value("#pl-op") == page.inner_text("#pl-id")
            steps.append(page.inner_text("#pl-id"))

        def seek(n):
            page.locator("#pl-seek").evaluate(
                """(s,n)=>{
                s.value=n;s.dispatchEvent(new Event('input'));
            }""",
                n,
            )

        page.click("#learn-play")
        check(".embedding.lookup", 1, 5)
        assert page.is_disabled("#pl-prev")
        assert "未知" in page.inner_text("#pl-flow")
        page.screenshot(path=out / "start.png")
        page.select_option("#pl-speed", "2")
        page.click("#pl-toggle")
        check(".layer.092.residual.add", 2, 5)
        page.click("#pl-toggle")
        page.wait_for_timeout(2150)
        check(".layer.092.residual.add", 2, 5)
        page.click("#pl-prev")
        check(".embedding.lookup", 1, 5)
        page.click("#pl-next")
        check(".layer.092.residual.add", 2, 5)
        seek(4)
        check(".lm_head.projection", 4, 5)
        page.click("#pl-toggle")
        check(".sampling.argmax", 5, 5)
        assert page.is_disabled("#pl-next") and page.inner_text("#pl-state") == "已结束"
        page.click("#pl-toggle")
        check(".embedding.lookup", 1, 5)
        page.click("#pl-reset")
        assert page.inner_text("#pl-state") == "已暂停"
        page.keyboard.press("Escape")
        page.click("#learn-layers")
        page.select_option("#guide-select", index=12)
        page.click("#guide-play")
        check(".012.pre_attention.cast_back", 1, 7)
        page.click("#pl-next")
        check(".block_write.copy", 2, 7)
        page.screenshot(path=out / "boundary.png")
        seek(4)
        check(".attention_prefix.reset", 4, 7)
        page.click("#pl-close")
        page.click("#guide-sequence")
        check(".012.residual.add", 13, 93)
        seek(92)
        check(".091.residual.add", 92, 93)
        assert "MLA" in page.inner_text("#pl-heading")
        page.click("#pl-next")
        check(".092.residual.add", 93, 93)
        page.click("#pl-close")
        page.select_option("#guide-select", index=0)
        page.click("#guide-play")
        seek(6)
        check(".ffn.down_proj", 6, 7)
        page.click("#pl-close")
        page.select_option("#guide-select", index=1)
        page.click("#guide-play")
        check(".001.pre_attention.cast_back", 1, 6)
        seek(5)
        check(".ffn.merge", 5, 6)
        page.screenshot(path=out / "merge.png")
        page.click("#pl-toggle")
        page.select_option("#pl-op", index=1)
        check(".ffn.shared.down_proj", 5, 6)
        assert page.inner_text("#pl-state") == "已暂停"
        page.select_option("#pl-op", index=2)
        check(".ffn.routed_up_proj", 5, 6)
        page.click("#pl-close")
        page.click("#guide-play")
        check(".ffn.routed_up_proj", 5, 6)
        page.click("#pl-close")
        for number, name, step, suffix in [
            (2, "AttnRes", 2, "attention_prefix.add"),
            (4, "MLA", 3, "attention.cache_read"),
            (4, "MoE", 2, "router.gather"),
            (2, "KDA", 4, "recurrence.prediction"),
        ]:
            page.select_option("#guide-select", index=number - 1)
            page.click(f'[data-topic="{name}"]')
            page.click("#module-play")
            player.wait_for()
            seek(step)
            check(suffix, step, 5 if name == "KDA" else 4)
            if name != "KDA":
                page.keyboard.press("Escape")
                assert page.is_visible("#module-lesson") and not player.is_visible()
                page.click("#module-close")
        page.select_option("#pl-op", index=2)
        check(".recurrence.update", 4, 5)
        page.screenshot(path=out / "update.png")
        page.click("#pl-next")
        check(".recurrence.readout", 5, 5)
        page.set_viewport_size({"width": 375, "height": 812})
        page.emulate_media(reduced_motion="reduce")
        assert player.evaluate("d=>d.scrollWidth<=d.clientWidth")
        assert page.locator("#pl-flow").evaluate("d=>d.getAnimations({subtree:true}).length") == 0
        page.screenshot(path=out / "phone.png")
        key = steps[-1]
        page.click("#pl-jump")
        page.wait_for_function(
            """k=>document.querySelector('#graph g.selected')?.dataset.nodeId===k
            && document.getElementById('detail-content').dataset.recordId===k""",
            arg=key,
        )
        page.click("#close-details")
        page.wait_for_selector("#detail-panel", state="hidden")
        page.click("#mode-learn")
        page.wait_for_selector("#guide")
        assert page.input_value("#guide-select").endswith(".001")
        browser.close()
    assert not errors, errors
    result = {
        "browser": engine,
        "html_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "visited": steps,
        "errors": errors,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
