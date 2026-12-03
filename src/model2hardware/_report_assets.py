"""Self-contained, fixed M3 A preview assets (not the M3 B product UI)."""

CSS = """
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #182b40; }
body { margin: 0; background: #f4f7fa; }
header, main { padding: 16px 24px; }
header { background: #132c45; color: white; }
h1 { font-size: 22px; margin: 0 0 10px; }
h2 { font-size: 17px; }
p { line-height: 1.6; }
.notice { padding: 10px; border-left: 4px solid #bf7200; background: #fff3d9; }
button, select, input { font: inherit; padding: 7px; margin: 3px; }
button { cursor: pointer; }
button:disabled { cursor: default; }
#record-id { width: min(60vw, 720px); }
#canvas { overflow: auto; max-height: 65vh; background: white; border: 1px solid #bac9d6; }
svg { display: block; }
svg text { font-size: 12px; fill: #182b40; }
svg line { stroke: #456e93; stroke-width: 1.6; }
svg line.control { stroke: #87529f; stroke-dasharray: 5 4; }
svg .arrowhead.data { fill: #456e93; }
svg .arrowhead.control { fill: #87529f; }
svg rect { fill: #eaf3fc; stroke: #456e93; }
svg rect.unsupported { fill: #fff0d5; stroke: #b47721; }
svg g { cursor: pointer; }
svg g:focus rect { stroke-width: 3; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; max-height: 65vh; overflow: auto;
      padding: 12px; background: white; border: 1px solid #bac9d6; font-size: 12px; }
#status { font-weight: bold; }
@media (max-width: 640px) { header, main { padding: 12px; } }
"""

HTML_BODY = """
<header><h1>Model2Hardware · M3 A 数据检查预览</h1>
<div id="status" role="status">等待本地解压与完整性检查…</div></header>
<main>
<p class="notice">这是导出骨架，不是完整 M3 B 界面。来源仍为未完成语义核验的分析。
未知值不是零，known_subtotal 不是总量；时间预算不是预测时延。
尚未提供搜索、缩放、分类详情和窄屏抽屉。图形验收须由人完成。</p>
<p>使用本地浏览器打开，不需要网络或服务器。需原生 gzip 解压与 Web Crypto；
如果加载失败，请保留同目录 JSON/CSV 并报告浏览器版本。</p>
<details><summary>来源、场景、完整性与器件建议状态</summary><pre id="summary"></pre></details>
<section aria-label="数据下载">
<button id="download-json" disabled>下载原始数值 JSON</button>
<button id="download-csv" disabled>下载节点 CSV</button>
<span>CSV 含来源文本；电子表格导入时请按文本处理，勿自动执行公式。</span>
</section>
<h2 id="scope">当前层级</h2>
<button id="back" disabled>上一级</button><button id="previous" disabled>上一页</button>
<button id="next" disabled>下一页</button><span id="page-label"></span>
<p>方向图例：实线箭头＝数据流（生产者 → 消费者）；虚线箭头＝控制依赖（前置 → 后继）。
入口/出口也保留箭头；逻辑依赖不代表实际执行时间线或物理搬运。</p>
<p id="edge-notice"></p><div id="canvas"><svg id="graph" aria-label="当前子图"></svg></div>
<h2>节点与原始记录检查</h2>
<p>点击节点查看记录；选中容器后点击“进入子级”。数值以精确文本显示，
evidence_ref 可在 evidence 类别中查原始证据；空绑定表示尚无运行时对照。</p>
<button id="descend" disabled>进入所选节点子级</button>
<label>类别 <select id="record-kind">
<option>node</option><option>tensor</option><option>storage</option><option>evidence</option>
<option>binding</option><option>relation</option><option>view</option></select></label>
<label>ID <input id="record-id" autocomplete="off"></label>
<button id="inspect" disabled>读取记录</button><pre id="detail"></pre>
<noscript>需要启用 JavaScript 才能查看交互报告；旁边的 JSON/CSV 可直接读取。</noscript>
</main>
"""

SCRIPT = r"""
(function () {
  "use strict";
  var bootstrap, index, current, currentRecord, selected, page = 0, generation = 0;
  var cache = new Map(), cachedBytes = 0, cacheLimit = 32 * 1024 * 1024;
  var ns = "http://www.w3.org/2000/svg";
  function el(id) { return document.getElementById(id); }
  function say(id, text) { el(id).textContent = text; }
  function run(action) {
    return Promise.resolve().then(action).catch(function (error) {
      say("status", "操作失败：" + error.message);
    });
  }
  function base64(text) {
    var decoded = atob(text), bytes = new Uint8Array(decoded.length);
    for (var i = 0; i < decoded.length; i++) bytes[i] = decoded.charCodeAt(i);
    return bytes;
  }
  async function hash(bytes) {
    var result = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    return Array.from(result, function (v) { return v.toString(16).padStart(2, "0"); }).join("");
  }
  function parse(bytes) {
    return JSON.parse(new TextDecoder("utf-8", {fatal: true}).decode(bytes));
  }
  async function rawBlock(key) {
    var meta = bootstrap.blocks[key], tag = el(key);
    if (!meta || !tag || !Number.isSafeInteger(meta.bytes) || meta.bytes < 0 ||
        meta.bytes > 8 * 1024 * 1024 || meta.gzip_bytes > 9 * 1024 * 1024) {
      throw new Error("数据块不存在或超过大小限制");
    }
    if (tag.textContent.length > 12 * 1024 * 1024) throw new Error("编码块超限");
    var compressed = base64(tag.textContent);
    if (compressed.length !== meta.gzip_bytes ||
        await hash(compressed) !== meta.gzip_sha256) throw new Error("压缩数据校验失败");
    var reader = new Blob([compressed]).stream()
      .pipeThrough(new DecompressionStream("gzip")).getReader();
    var bytes = new Uint8Array(meta.bytes), offset = 0;
    try {
      while (true) {
        var item = await reader.read();
        if (item.done) break;
        if (offset + item.value.length > meta.bytes) throw new Error("解压长度超限");
        bytes.set(item.value, offset); offset += item.value.length;
      }
    } catch (error) { await reader.cancel(); throw error; }
    finally { reader.releaseLock(); }
    if (offset !== meta.bytes || await hash(bytes) !== meta.sha256) {
      throw new Error("解压数据校验失败");
    }
    return bytes;
  }
  async function jsonBlock(key) {
    if (cache.has(key)) {
      var hit = cache.get(key); cache.delete(key); cache.set(key, hit); return hit;
    }
    var value = parse(await rawBlock(key));
    // Another concurrent lookup may already have populated the same block.
    if (cache.has(key)) return cache.get(key);
    while (cache.size && cachedBytes + bootstrap.blocks[key].bytes > cacheLimit) {
      var oldest = cache.keys().next().value;
      cachedBytes -= bootstrap.blocks[oldest].bytes; cache.delete(oldest);
    }
    cache.set(key, value); cachedBytes += bootstrap.blocks[key].bytes; return value;
  }
  async function record(kind, id) {
    var ranges = index.catalog[kind] || [];
    var range = ranges.find(function (r) { return r.first <= id && id <= r.last; });
    if (!range) throw new Error("找不到所选记录");
    var values = await jsonBlock(range.block);
    if (!Object.prototype.hasOwnProperty.call(values, id)) throw new Error("找不到所选记录");
    return values[id];
  }
  function svg(name, attributes, text) {
    var node = document.createElementNS(ns, name);
    Object.keys(attributes).forEach(function (key) { node.setAttribute(key, attributes[key]); });
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function edgeCoordinates(a, b, height) {
    // Clip the centre-to-centre segment outside both 250 x 60 node cards.
    // A missing endpoint is an external or off-page port, never a reversed edge.
    var start = a ? {x: a.x + 125, y: a.y + 30} : {x: 20, y: 30};
    var end = b ? {x: b.x + 125, y: b.y + 30} : {x: 20, y: height - 30};
    var dx = end.x - start.x, dy = end.y - start.y;
    var length = Math.hypot(dx, dy);
    var clip = Math.min(dx === 0 ? Infinity : 125 / Math.abs(dx),
      dy === 0 ? Infinity : 30 / Math.abs(dy));
    // Leave four pixels for the card border and arrow tip, independent of angle.
    var offset = length === 0 ? 0 : clip + 4 / length;
    return {
      x1: start.x + (a ? dx * offset : 0), y1: start.y + (a ? dy * offset : 0),
      x2: end.x - (b ? dx * offset : 0), y2: end.y - (b ? dy * offset : 0)
    };
  }
  function edgeDefinitions() {
    var definitions = svg("defs", {});
    ["data", "control"].forEach(function (kind) {
      var marker = svg("marker", {
        id: "m3-arrow-" + kind, viewBox: "0 -6 12 12", refX: 11, refY: 0,
        markerWidth: 12, markerHeight: 12, markerUnits: "userSpaceOnUse", orient: "auto"
      });
      marker.appendChild(svg("path", {
        d: "M0,-5 L11,0 L0,5 Z", "class": "arrowhead " + kind
      }));
      definitions.appendChild(marker);
    });
    return definitions;
  }
  function directedEdge(edge, positions, height) {
    var a = edge.before !== null &&
      Object.prototype.hasOwnProperty.call(positions, edge.before) && positions[edge.before];
    var b = edge.after !== null &&
      Object.prototype.hasOwnProperty.call(positions, edge.after) && positions[edge.after];
    var attributes = edgeCoordinates(a, b, height);
    attributes["class"] = edge.kind;
    attributes["marker-end"] = "url(#m3-arrow-" + edge.kind + ")";
    var line = svg("line", attributes);
    line.appendChild(svg("title", {}, JSON.stringify(edge)));
    return line;
  }
  async function inspect(kind, id) {
    var value = await record(kind, id);
    el("record-kind").value = kind; el("record-id").value = id;
    say("detail", JSON.stringify(value, null, 2));
    selected = kind === "node" ? id : null;
    el("descend").disabled = !selected || !value.navigation.children.length;
  }
  async function render(id, requestedPage) {
    var ticket = ++generation;
    var parent = await record("node", id), view = await record("view", id);
    if (ticket !== generation) return;
    var number = Math.max(0, Math.min(requestedPage, view.pages.length - 1));
    var visible = view.pages[number];
    var nodes = [];
    // Sequential reads avoid redundant decompression of the same record block.
    for (var key of visible.node_ids) nodes.push([key, await record("node", key)]);
    if (ticket !== generation) return;
    current = id; currentRecord = parent; page = number;
    say("scope", parent.navigation.label + " · " + id);
    say("page-label", "第 " + (page + 1) + " / " + view.pages.length + " 页");
    el("back").disabled = parent.navigation.parent_id === null;
    el("previous").disabled = page === 0; el("next").disabled = page + 1 === view.pages.length;
    var graph = el("graph");
    while (graph.firstChild) graph.removeChild(graph.firstChild);
    var width = 600, height = 200;
    Object.values(visible.positions).forEach(function (p) {
      width = Math.max(width, p.x + 290); height = Math.max(height, p.y + 140);
    });
    graph.setAttribute("width", width); graph.setAttribute("height", height);
    graph.setAttribute("viewBox", "0 0 " + width + " " + height);
    graph.appendChild(edgeDefinitions());
    graph.appendChild(svg("text", {x: 10, y: 20}, "↓ 入口 / 跨页来源"));
    graph.appendChild(svg("text", {x: 10, y: height - 10}, "↓ 出口 / 跨页去向"));
    visible.edge_indices.forEach(function (edgeIndex) {
      graph.appendChild(directedEdge(view.edges[edgeIndex], visible.positions, height));
    });
    nodes.forEach(function (pair) {
      var key = pair[0], nav = pair[1].navigation, p = visible.positions[key];
      var group = svg("g", {
        tabindex: 0, role: "button", "aria-label": nav.label, "data-node-id": key
      });
      group.appendChild(svg("rect", {
        x: p.x, y: p.y, width: 250, height: 60, rx: 5, "class": nav.support
      }));
      group.appendChild(svg("title", {}, nav.label + "\n" + key));
      var chars = Array.from(nav.label);
      group.appendChild(svg("text", {x: p.x + 8, y: p.y + 22},
        chars.slice(0, 26).join("") + (chars.length > 26 ? "…" : "")));
      group.appendChild(svg("text", {x: p.x + 8, y: p.y + 44}, nav.kind + " · " + nav.support));
      group.addEventListener("click", function () {
        run(function () { return inspect("node", key); });
      });
      group.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault(); run(function () { return inspect("node", key); });
        }
      });
      graph.appendChild(group);
    });
    say("edge-notice", "当前页仅绘制 " + visible.edge_indices.length + " 条合并边；另有 " +
      visible.omitted_drawing_edges + " 条未绘制，全部保留在 view/关系记录中。" +
      (view.projection_cycle ? "容器投影成环，采用网格布局（不删边）。" : "使用确定性分层布局。"));
    await inspect("node", id);
    say("status", "M3 A 已加载 · semantic_coverage=" + index.summary.semantic_coverage +
      " · purpose=" + index.summary.purpose + " · 非图形验收结论");
  }
  async function download(name) {
    var meta = bootstrap.downloads[name], parts = [], size = 0;
    say("status", "正在校验并拼接下载字节…");
    for (var key of meta.blocks) {
      var bytes = await rawBlock(key); parts.push(bytes); size += bytes.length;
    }
    if (size !== meta.bytes) throw new Error("下载长度校验失败");
    var url = URL.createObjectURL(new Blob(parts, {type: "application/octet-stream"}));
    var link = document.createElement("a"); link.href = url; link.download = name;
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 60000);
    say("status", "下载字节已校验；没有重新计算或解析原始数值。");
  }
  run(async function () {
    if (typeof DecompressionStream === "undefined" || !window.crypto || !crypto.subtle) {
      throw new Error("当前浏览器缺少原生 gzip 解压或 Web Crypto，请使用支持这些功能的浏览器");
    }
    bootstrap = parse(base64(el("bootstrap").textContent));
    index = await jsonBlock(bootstrap.index_block);
    say("summary", JSON.stringify(index.summary, null, 2));
    el("back").addEventListener("click", function () {
      run(function () { return render(currentRecord.navigation.parent_id, 0); });
    });
    el("previous").addEventListener("click", function () {
      run(function () { return render(current, page - 1); });
    });
    el("next").addEventListener("click", function () {
      run(function () { return render(current, page + 1); });
    });
    el("descend").addEventListener("click", function () {
      run(function () { return render(selected, 0); });
    });
    el("inspect").addEventListener("click", function () {
      run(function () { return inspect(el("record-kind").value, el("record-id").value); });
    });
    [["download-json", "analysis.json"], ["download-csv", "nodes.csv"]].forEach(function (pair) {
      el(pair[0]).addEventListener("click", function () {
        run(function () { return download(pair[1]); });
      });
      el(pair[0]).disabled = false;
    });
    el("inspect").disabled = false;
    await render(index.root_id, 0);
  });
})();
"""
