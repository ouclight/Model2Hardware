"""Optional M3 A browser checks; run in an isolated Playwright 1.56.0 environment.

Only opens a copied HTML file with networking disabled. Does not install tools,
change model results, or perform visual acceptance. Screenshots are for humans.
"""

import argparse
import base64
import hashlib
import json
import re
import shutil
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_arrows(page):
    """Check SVG direction/marker geometry, without pixel or visual acceptance."""
    return page.evaluate("""() => {
      const graph = document.getElementById('graph');
      const cards = new Map(Array.from(graph.querySelectorAll('g[data-node-id]'), g =>
        [g.getAttribute('data-node-id'), (g.querySelector('.node-card') ||
          g.querySelector('rect')).getBBox()]));
      const counts = {data: 0, control: 0, internal: 0, boundary: 0};
      const check = (ok, message) => {if (!ok) throw new Error(message);};
      for (const line of graph.querySelectorAll('line, path.edge')) {
        const edge = JSON.parse(line.querySelector('title').textContent);
        const markerId = 'm3-arrow-' + edge.kind;
        const marker = document.getElementById(markerId);
        check(line.getAttribute('marker-end') === 'url(#' + markerId + ')', 'missing end arrow');
        check(marker && marker.parentElement.tagName === 'defs', 'missing marker definition');
        check(marker.getAttribute('orient') === 'auto', 'arrow does not follow line direction');
        check(marker.getAttribute('refX') === '11', 'tip is not at line endpoint');
        check(getComputedStyle(marker.querySelector('path')).fill === getComputedStyle(line).stroke,
          'arrow and edge colours differ');
        check((getComputedStyle(line).strokeDasharray !== 'none') === (edge.kind === 'control'),
          'wrong data/control line style');
        const a = cards.get(edge.before), b = cards.get(edge.after);
        if (line.matches('path.edge')) {
          const length = line.getTotalLength();
          const first = line.getPointAtLength(0), last = line.getPointAtLength(length);
          const near = (p,x,y) => Math.hypot(p.x-x,p.y-y) < 0.5;
          check(length > 0, 'empty routed edge');
          check(a ? near(first,a.x+a.width/2,a.y+a.height) : near(first,20,30),
            'wrong source port');
          check(b ? near(last,b.x+b.width/2,b.y) : near(last,20,graph.viewBox.baseVal.height-30),
            'wrong destination port');
          check(line.getPointAtLength(length-1).y < last.y, 'wrong arrow direction');
          counts[edge.kind] += 1;
          counts[a && b ? 'internal' : 'boundary'] += 1;
          continue;
        }
        const start = a ? {x: a.x + a.width / 2, y: a.y + a.height / 2} : {x: 20, y: 30};
        const end = b ? {x: b.x + b.width / 2, y: b.y + b.height / 2} :
          {x: 20, y: graph.viewBox.baseVal.height - 30};
        const x1 = line.x1.baseVal.value, y1 = line.y1.baseVal.value;
        const x2 = line.x2.baseVal.value, y2 = line.y2.baseVal.value;
        const dx = end.x - start.x, dy = end.y - start.y;
        check(dx * (x2 - x1) + dy * (y2 - y1) > 0, 'reversed or empty edge');
        const distanceFromRay = (x, y) => Math.abs(dx * (y - start.y) - dy * (x - start.x)) /
          Math.hypot(dx, dy);
        check(distanceFromRay(x1, y1) < 0.01 && distanceFromRay(x2, y2) < 0.01,
          'edge does not connect source and target centres');
        const outside = (p, x, y) => !p || x < p.x || x > p.x + p.width ||
          y < p.y || y > p.y + p.height;
        check(outside(a, x1, y1) && outside(b, x2, y2), 'arrow/line hidden inside endpoint card');
        counts[edge.kind] += 1;
        counts[a && b ? 'internal' : 'boundary'] += 1;
      }
      return counts;
    }""")


def descend_to(page, nodes, key):
    """Enter a container by double-clicking through its ancestor chain.

    The report no longer has a dedicated descend button; navigation uses the graph
    double-click (and the tree). Returning to the root first keeps the ancestor chain
    reachable even when the previous view was somewhere else.
    """
    parents = {node["id"]: node["parent_id"] for node in nodes}
    chain = [key]
    while parents.get(chain[-1]) is not None:
        chain.append(parents[chain[-1]])
    chain.reverse()
    if not page.locator("#scope").inner_text().strip().endswith(" · " + chain[0]):
        crumbs = page.locator("#breadcrumbs button")
        if crumbs.count():
            crumbs.first.click()
            page.wait_for_function(
                "key => document.getElementById('scope').textContent.endsWith(' · ' + key)",
                arg=chain[0],
                timeout=60000,
            )
            page.wait_for_selector("#graph g[data-node-id]", timeout=60000)
    for node_id in chain[1:]:
        target = page.locator(f'#graph g[data-node-id="{node_id}"]')
        for _ in range(200):
            if target.count():
                break
            nxt = page.locator("#next")
            if nxt.is_disabled():
                raise AssertionError(f"node {node_id} not reachable from the current view")
            label = page.locator("#page-label").inner_text()
            nxt.click()
            page.wait_for_function(
                "old => document.getElementById('page-label').textContent !== old",
                arg=label,
                timeout=30000,
            )
        if not target.count():
            raise AssertionError(f"node {node_id} not visible after paging")
        # Firefox may leave an SVG group outside the clipped canvas. Scroll the
        # painted rectangle into view and use a real pointer at its visible center.
        card = target.first.locator("rect.node-card")
        card.evaluate("node => node.scrollIntoView({block: 'center', inline: 'center'})")
        box = card.bounding_box()
        assert box, f"missing card bounds for {node_id}"
        page.mouse.dblclick(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.wait_for_function(
            "key => document.getElementById('scope').textContent.endsWith(' · ' + key)",
            arg=node_id,
            timeout=60000,
        )
        page.wait_for_selector("#graph g[data-node-id]", timeout=60000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path)
    parser.add_argument("--browser", choices=["chromium", "firefox"], required=True)
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument(
        "--result-json", type=Path, help="new validation result, outside report_dir"
    )
    args = parser.parse_args()
    manifest = json.loads((args.report_dir / "export_manifest.json").read_text())
    artifact = json.loads((args.report_dir / "analysis.json").read_text())
    nodes = artifact["ir"]["nodes"]
    chosen = [artifact["scenario"]["id"]]
    chosen += [n["id"] for n in nodes if n["kind"] == "phase"]
    if artifact["purpose"] == "synthetic_contract_test":
        chosen += [n["id"] for n in nodes if n["kind"] in ("layer_group", "module")]
    else:
        chosen += [
            n["id"]
            for n in nodes
            if n["kind"] == "layer_group" and n["layer_indices"] in ([0], [1], [24], [92])
        ]
        for label in ("KDA", "MLA", "MoE", "AttnRes"):
            matches = [n["id"] for n in nodes if n["kind"] == "module" and label in n["label"]]
            assert matches, label
            chosen.append(matches[0])
    result = {
        "browser": args.browser,
        "html_sha256": digest(args.report_dir / "report.html"),
        "purpose": artifact["purpose"],
        "visual_acceptance": "requires_human_review",
    }
    with tempfile.TemporaryDirectory(prefix="m3-browser-smoke-") as temporary:
        copied = Path(temporary) / "report.html"
        shutil.copyfile(args.report_dir / "report.html", copied)
        assert list(Path(temporary).iterdir()) == [copied]
        with sync_playwright() as playwright:
            engine = getattr(playwright, args.browser)
            options = {"headless": True, "downloads_path": str(Path(temporary) / "downloads")}
            if args.browser == "chromium":
                options["channel"] = "chromium"
            browser = engine.launch(**options)
            result["browser_version"] = browser.version
            context = browser.new_context(
                offline=True, accept_downloads=True, viewport={"width": 1440, "height": 1000}
            )
            page = context.new_page()
            errors, network = [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "console",
                lambda message: errors.append(message.text) if message.type == "error" else None,
            )
            page.on(
                "request",
                lambda request: network.append(request.url)
                if request.url.startswith(("http:", "https:"))
                else None,
            )
            start = time.perf_counter()
            page.goto(copied.as_uri(), wait_until="load", timeout=120000)
            page.wait_for_function(
                "() => document.getElementById('status').textContent.includes('已加载')",
                timeout=120000,
            )
            if page.locator("#mode-engineer").is_visible():
                page.locator("#mode-engineer").click()
                page.wait_for_selector("#workspace", state="visible")
            result["startup_seconds"] = round(time.perf_counter() - start, 4)

            def inspect(kind, key):
                if page.locator("#advanced").count():
                    page.locator("#advanced").evaluate("node => node.open = true")
                page.locator("#record-kind").select_option(kind)
                page.locator("#record-id").fill(key)
                old = page.locator("#detail").inner_text()
                page.locator("#inspect").click()
                page.wait_for_function(
                    "({old,kind,key}) => { const t=document.getElementById('detail').textContent; "
                    "if(t===old) { try {let d=JSON.parse(t); "
                    "return (d.node||d.storage||d).id===key} "
                    "catch(e){return false}} return true; }",
                    arg={"old": old, "kind": kind, "key": key},
                    timeout=30000,
                )
                if page.locator("#detail-content").count():
                    page.wait_for_function(
                        "key => document.getElementById('detail-content').dataset.recordId === key",
                        arg=key,
                        timeout=30000,
                    )
                return json.loads(page.locator("#detail").inner_text())

            visits = []
            for number, key in enumerate(chosen):
                start = time.perf_counter()
                inspected = inspect("node", key)
                assert inspected["node"]["id"] == key
                if page.locator("#scope").inner_text().endswith(" · " + key):
                    pass
                else:
                    descend_to(page, nodes, key)
                    # The selected container is written after its child SVG is complete.
                    page.wait_for_function(
                        "key => JSON.parse(document.getElementById('detail')"
                        ".textContent).node.id===key",
                        arg=key,
                        timeout=30000,
                    )
                boxes = page.locator("#graph g[data-node-id]").count()
                assert boxes <= 200
                visits.append(
                    {
                        "id": key,
                        "seconds": round(time.perf_counter() - start, 4),
                        "node_boxes": boxes,
                        "svg_elements": page.locator("#graph *").count(),
                        "arrow_checks": check_arrows(page),
                    }
                )
                if args.screenshots:
                    args.screenshots.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(args.screenshots / f"{args.browser}-{number:02}.png"))
            result["visits"] = visits
            for kind in ("tensor", "storage"):
                original = artifact["ir"][kind + "s"][0]
                shown = inspect(kind, original["id"])
                assert (shown.get("storage") or shown)["id"] == original["id"]
            node = inspect("node", chosen[0])
            evidence = inspect("evidence", node["node"]["evidence"][0]["evidence_ref"])
            assert evidence == nodes[0]["evidence"][0]
            # Back navigation, not only direct ID inspection.
            inspect("node", chosen[1])
            descend_to(page, nodes, chosen[1])
            page.locator("#back").click()
            page.wait_for_function(
                "key => document.getElementById('scope').textContent.endsWith(' · '+key)",
                arg=chosen[0],
                timeout=30000,
            )
            result["downloads"] = {}
            downloads = [("download-json", "analysis.json"), ("download-csv", "nodes.csv")]
            if page.locator("#download-html").count():
                downloads.append(("download-html", "report.html"))
            for button, name in downloads:
                start = time.perf_counter()
                with page.expect_download(timeout=120000) as waiting:
                    page.locator("#" + button).click()
                download = waiting.value
                failure = download.failure()
                if failure is not None:
                    result["downloads"][name] = {"status": "failed", "reason": failure}
                    continue
                path = Path(download.path())
                assert download.suggested_filename == name
                assert digest(path) == manifest["files"][name]["sha256"]
                result["downloads"][name] = {
                    "sha256": digest(path),
                    "bytes": path.stat().st_size,
                    "seconds": round(time.perf_counter() - start, 4),
                }
                download.delete()
            if args.browser == "chromium":
                session = context.new_cdp_session(page)
                result["chromium_heap_after_download_bytes"] = session.send("Runtime.getHeapUsage")
            assert not network, network
            assert not errors, errors
            result.update(
                status="functional_checks_failed"
                if any(d.get("status") == "failed" for d in result["downloads"].values())
                else "functional_checks_passed",
                external_requests=network,
                console_errors=errors,
                offline=True,
                html_only=True,
            )
            context.close()
            # Independent failure paths: unsupported native API and a corrupted gzip block.
            negative = browser.new_context(offline=True)
            negative.add_init_script("window.DecompressionStream = undefined")
            missing = negative.new_page()
            missing.goto(copied.as_uri())
            missing.wait_for_function(
                "() => document.getElementById('status').textContent.includes('缺少原生 gzip')"
            )
            negative.close()
            text = copied.read_text(encoding="utf-8")
            bootstrap_match = re.search(r'id="bootstrap">([^<]+)</script>', text)
            assert bootstrap_match
            bootstrap = json.loads(base64.b64decode(bootstrap_match.group(1)))
            marker = 'id="' + bootstrap["index_block"] + '">'
            start = text.index(marker) + len(marker)
            replacement = "A" if text[start] != "A" else "B"
            corrupt = Path(temporary) / "corrupt.html"
            corrupt.write_text(text[:start] + replacement + text[start + 1 :], encoding="utf-8")
            negative = browser.new_context(offline=True)
            damaged = negative.new_page()
            damaged.goto(corrupt.as_uri())
            damaged.wait_for_function(
                "() => document.getElementById('status').textContent.includes('压缩数据校验失败')"
            )
            negative.close()
            result["negative_checks"] = {
                "missing_native_api": "explicit_failure",
                "corrupted_index": "explicit_failure",
            }
            browser.close()
    result_text = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.result_json:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        with args.result_json.open("x", encoding="utf-8") as stream:
            stream.write(result_text)
    print(result_text, end="")
    return 0 if result["status"] == "functional_checks_passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
