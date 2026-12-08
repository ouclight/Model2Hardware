"""Fixed offline loader and SVG primitives shared by M3 B file/HTTP reports."""

from model2hardware._report_ui import CSS, HTML_BODY, UI_SCRIPT

__all__ = ["CSS", "HTML_BODY", "SCRIPT"]

_CORE = r"""
(function () {
  "use strict";
  var bootstrap, index, current, currentRecord, selected, page = 0, generation = 0;
  var cache = new Map(), cachedBytes = 0, cacheLimit = 32 * 1024 * 1024;
  var ns = "http://www.w3.org/2000/svg";
  var actionQueue = Promise.resolve();
  var rendererSource = document.currentScript.textContent;
  function el(id) { return document.getElementById(id); }
  function say(id, text) { el(id).textContent = text; }
  function run(action) {
    // Serialize asynchronous UI actions so rapid navigation cannot mix views/history.
    actionQueue = actionQueue.then(action).catch(function (error) {
      say("status", "操作失败：" + error.message);
    });
    return actionQueue;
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
  function parse(bytes) { return JSON.parse(new TextDecoder("utf-8", {fatal:
    true}).decode(bytes)); }
  async function rawBlock(key) {
    var meta = bootstrap.blocks[key], tag = el(key);
    if (!meta || !tag || !Number.isSafeInteger(meta.bytes) || meta.bytes < 0 ||
        meta.bytes > 8 * 1024 * 1024 || meta.gzip_bytes > 9 * 1024 * 1024) {
      throw new Error("数据块不存在或超过大小限制：" + key);
    }
    if (tag.textContent.length > 12 * 1024 * 1024) throw new Error("编码块超限：" + key);
    var compressed = base64(tag.textContent);
    if (compressed.length !== meta.gzip_bytes || await hash(compressed) !== meta.gzip_sha256) {
      throw new Error("压缩数据校验失败：" + key);
    }
    var reader = new Blob([compressed]).stream().pipeThrough(new
      DecompressionStream("gzip")).getReader();
    var bytes = new Uint8Array(meta.bytes), offset = 0;
    try {
      while (true) {
        var item = await reader.read(); if (item.done) break;
        if (offset + item.value.length > meta.bytes) throw new Error("解压长度超限：" + key);
        bytes.set(item.value, offset); offset += item.value.length;
      }
    } catch (error) { await reader.cancel(); throw error; }
    finally { reader.releaseLock(); }
    if (offset !== meta.bytes || await hash(bytes) !== meta.sha256) throw new
      Error("解压数据校验失败：" +
      key);
    return bytes;
  }
  async function jsonBlock(key) {
    if (cache.has(key)) {
      var hit = cache.get(key); cache.delete(key); cache.set(key, hit); return hit;
    }
    var value = parse(await rawBlock(key));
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
    var start = a ? {x: a.x + 125, y: a.y + 30} : {x: 20, y: 30};
    var end = b ? {x: b.x + 125, y: b.y + 30} : {x: 20, y: height - 30};
    var dx = end.x - start.x, dy = end.y - start.y;
    var length = Math.hypot(dx, dy);
    var clip = Math.min(dx === 0 ? Infinity : 125 / Math.abs(dx), dy === 0 ? Infinity : 30 /
      Math.abs(dy));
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
      marker.appendChild(svg("path", {d: "M0,-5 L11,0 L0,5 Z", "class": "arrowhead " + kind}));
      definitions.appendChild(marker);
    }); return definitions;
  }
  function directedEdge(edge, positions, height) {
    var a = edge.before !== null && Object.prototype.hasOwnProperty.call(positions, edge.before)
      && positions[edge.before];
    var b = edge.after !== null && Object.prototype.hasOwnProperty.call(positions, edge.after) &&
      positions[edge.after];
    var attributes = edgeCoordinates(a, b, height);
    attributes["class"] = edge.kind; attributes["marker-end"] = "url(#m3-arrow-" + edge.kind + ")";
    var line = svg("line", attributes);
    line.appendChild(svg("title", {}, JSON.stringify(edge))); return line;
  }
  function roundedPath(points, radius) {
    var clean = [];
    points.forEach(function (point) {
      var last = clean[clean.length - 1];
      if (!last || last.x !== point.x || last.y !== point.y) clean.push(point);
    });
    if (clean.length < 2) return "";
    var d = "M" + clean[0].x + " " + clean[0].y;
    for (var i = 1; i < clean.length - 1; i++) {
      var prev = clean[i - 1], current = clean[i], next = clean[i + 1];
      var v1x = current.x - prev.x, v1y = current.y - prev.y;
      var v2x = next.x - current.x, v2y = next.y - current.y;
      var len1 = Math.hypot(v1x, v1y), len2 = Math.hypot(v2x, v2y);
      if (!len1 || !len2) { d += " L" + current.x + " " + current.y; continue; }
      var r = Math.min(radius, len1 / 2, len2 / 2);
      var beforeX = current.x - v1x / len1 * r, beforeY = current.y - v1y / len1 * r;
      var afterX = current.x + v2x / len2 * r, afterY = current.y + v2y / len2 * r;
      d += " L" + beforeX + " " + beforeY + " Q" + current.x + " " + current.y +
        " " + afterX + " " + afterY;
    }
    var last = clean[clean.length - 1];
    return d + " L" + last.x + " " + last.y;
  }
  function routedEdge(edge, positions, height) {
    var a = edge.before !== null && Object.prototype.hasOwnProperty.call(positions, edge.before)
      && positions[edge.before];
    var b = edge.after !== null && Object.prototype.hasOwnProperty.call(positions, edge.after) &&
      positions[edge.after];
    var entryTail = 12, exitTail = 34, radius = 10;
    var points;
    if (a && b) {
      var startX = a.x + 125, startY = a.y + 60, endX = b.x + 125, endY = b.y;
      var obstacles = Object.keys(positions).map(function (key) {
        var p = positions[key];
        return {x: p.x - 8, y: p.y - 8, w: 266, h: 76};
      });
      var maxX = Math.max.apply(null, Object.keys(positions).map(function (key) {
        return positions[key].x + 290;
      }));
      var clearV = function (x, y1, y2) {
        var low = Math.min(y1, y2), high = Math.max(y1, y2);
        return !obstacles.some(function (o) {
          return x >= o.x && x <= o.x + o.w && high >= o.y && low <= o.y + o.h;
        });
      };
      var clearH = function (y, x1, x2) {
        var low = Math.min(x1, x2), high = Math.max(x1, x2);
        return !obstacles.some(function (o) {
          return y >= o.y && y <= o.y + o.h && high >= o.x && low <= o.x + o.w;
        });
      };
      if (Math.abs(startX - endX) < 1 && clearV(startX, startY + entryTail, endY - exitTail)) {
        points = [{x: startX, y: startY}, {x: endX, y: endY}];
      } else {
        var lanes = [];
        Object.keys(positions).forEach(function (key) {
          var p = positions[key];
          lanes.push(p.x - 12); lanes.push(p.x + 262);
        });
        lanes.push(20); lanes.push(maxX - 20);
        var midX = (startX + endX) / 2;
        lanes = lanes.filter(function (value, index, list) {
          return list.indexOf(value) === index;
        }).sort(function (left, right) {
          return Math.abs(left - midX) - Math.abs(right - midX);
        });
        var lane = null;
        for (var i = 0; i < lanes.length; i++) {
          var candidate = lanes[i];
          if (clearV(candidate, startY + entryTail, endY - exitTail) &&
            clearH(startY + entryTail, startX, candidate) &&
            clearH(endY - exitTail, candidate, endX)) { lane = candidate; break; }
        }
        if (lane === null) lane = midX < maxX / 2 ? 20 : maxX - 20;
        points = [{x: startX, y: startY}, {x: startX, y: startY + entryTail},
          {x: lane, y: startY + entryTail}, {x: lane, y: endY - exitTail},
          {x: endX, y: endY - exitTail}, {x: endX, y: endY}];
      }
    } else if (a && !b) {
      points = [{x: a.x + 125, y: a.y + 60}, {x: a.x + 125, y: a.y + 60 + entryTail},
        {x: 20, y: a.y + 60 + entryTail}, {x: 20, y: height - 30}];
    } else if (!a && b) {
      points = [{x: 20, y: 30}, {x: 20, y: b.y - exitTail},
        {x: b.x + 125, y: b.y - exitTail}, {x: b.x + 125, y: b.y}];
    } else {
      points = [{x: 20, y: 30}, {x: 20, y: height - 30}];
    }
    var d = roundedPath(points, radius);
    var path = svg("path", {d: d, "class": "edge " + edge.kind,
      "marker-end": "url(#m3-arrow-" + edge.kind + ")"});
    path.appendChild(svg("title", {}, JSON.stringify(edge))); return path;
  }
  function saveBlob(parts, name) {
    var url = URL.createObjectURL(new Blob(parts, {type: "application/octet-stream"}));
    var link = document.createElement("a"); link.href = url; link.download = name;
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 60000);
  }
  function downloadHTML() {
    var start = "<scr" + "ipt", end = "</scr" + "ipt>";
    var parts = [bootstrap.html_prefix];
    ["bootstrap"].concat(Object.keys(bootstrap.blocks).sort()).forEach(function (key) {
      parts.push(start + ' type="application/octet-stream" id="' + key + '">' +
        el(key).textContent + end + "\n");
    });
    parts.push(start + ">" + rendererSource + end + "</body></html>\n");
    saveBlob(parts, "report.html");
  }
  async function download(name) {
    var meta = bootstrap.downloads[name], parts = [], size = 0;
    say("status", "正在校验并拼接下载字节…");
    for (var key of meta.blocks) { var bytes = await rawBlock(key); parts.push(bytes); size +=
      bytes.length; }
    if (size !== meta.bytes) throw new Error("下载长度校验失败");
    saveBlob(parts, name);
    say("status", "下载字节已校验；没有重新计算或解析原始数值。");
  }
"""

SCRIPT = (
    _CORE
    + UI_SCRIPT
    + r"""
  run(async function () {
    if (typeof DecompressionStream === "undefined" || !window.crypto || !crypto.subtle) {
      throw new Error("当前浏览器缺少原生 gzip 解压或 Web Crypto，请使用支持这些功能的浏览器");
    }
    bootstrap = parse(base64(el("bootstrap").textContent));
    index = await jsonBlock(bootstrap.index_block);
    if (index.view_version !== "m3-view-2-experimental") throw new
      Error("展示格式与渲染器版本不匹配");
    await initializeUI();
  });
})();
"""
)
