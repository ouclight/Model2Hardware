"""Fixed M3 B UI resources, embedded into the same offline and HTTP report."""

CSS = """
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #182b40;
  background: #eef3f7; font-size: 14px; }
* { box-sizing: border-box; }
body { margin: 0; }
header { background: #132c45; color: white; padding: 16px 22px; }
h1 { font-size: 21px; margin: 0 0 8px; } h2 { font-size: 17px; margin: 8px 0; }
h3 { font-size: 15px; margin: 14px 0 6px; } p { line-height: 1.6; }
button, input, select, summary { font: inherit; }
button, input, select { padding: 6px 9px; border: 1px solid #bac9d6; border-radius: 4px; }
button { background: white; color: #182b40; cursor: pointer; }
button:hover { background: #e5eff9; } button:disabled { opacity: .45; cursor: default; }
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible,
summary:focus-visible { outline: 3px solid #d98a17; outline-offset: 2px; }
a { color: #16558c; } header a { color: white; }
.toolbar { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin: 7px 0; }
.notice { padding: 8px 12px; border-left: 4px solid #bf7200; background: #fff3d9; }
.muted { color: #50657a; font-size: 12px; } .warning { color: #8a5000; }
#status { min-height: 24px; } #report-status { font-weight: 600; color: #ffe1a1; }
#scenario-summary { margin: 6px 0; line-height: 1.6; }
#workspace { display: grid; grid-template-columns: 260px minmax(300px, 1fr) 390px;
  gap: 10px; padding: 10px; }
.panel { background: white; border: 1px solid #c6d3df; border-radius: 6px; padding: 12px;
  min-width: 0; }
#navigation { max-height: 85vh; overflow: auto; } #navigation input { width: 100%; }
#navigation input[type="checkbox"] { width: auto; }
#navigation select { max-width: 100%; } #tree ul { padding-left: 16px; list-style: none; }
#tree > ul { padding-left: 0; } #tree li { margin: 3px 0; }
.tree-row { display: flex; gap: 3px; } .tree-label { text-align: left; overflow-wrap: anywhere; }
#breadcrumbs { display: flex; flex-wrap: wrap; gap: 4px; padding-bottom: 8px; }
#breadcrumbs button { max-width: 240px; overflow: hidden; text-overflow: ellipsis; }
#canvas { height: 60vh; min-height: 320px; overflow: auto; background: #fafcfe;
  border: 1px solid #c7d7e6; cursor: grab; touch-action: none; }
#canvas.dragging { cursor: grabbing; } svg { display: block; }
svg text { font-size: 12px; fill: #182b40; pointer-events: none; }
svg line { stroke: #456e93; stroke-width: 1.6; cursor: pointer; }
svg line.control { stroke: #87529f; stroke-dasharray: 5 4; }
svg line:focus { stroke: #d47600; stroke-width: 3; }
svg .arrowhead.data { fill: #456e93; } svg .arrowhead.control { fill: #87529f; }
svg rect { fill: #eaf3fc; stroke: #456e93; }
svg rect.unsupported { fill: #fff0d5; stroke: #b47721; }
svg g[data-node-id] { cursor: pointer; }
svg .node-metric { font-size: 11px; } .legend { color: #50657a; font-size: 12px; }
#detail-panel { max-height: 85vh; overflow: auto; }
#detail-panel.closed { display: none; } #workspace.detail-closed { grid-template-columns: 260px
  1fr; }
.detail-section { border-top: 1px solid #d5e0e9; margin-top: 12px; padding-top: 5px; }
.detail-section:first-child { border-top: 0; }
dl { display: grid; grid-template-columns: minmax(85px, 1fr) minmax(0, 3fr); gap: 7px; }
dt { color: #50657a; } dd { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }
.entry { border-bottom: 1px solid #e0e8ef; padding: 8px 0; overflow-wrap: anywhere; }
.entry button { max-width: 100%; text-align: left; overflow-wrap: anywhere; }
.badge { display: inline-block; padding: 2px 5px; background: #eaf1f7; border-radius: 3px;
  margin: 2px 4px 2px 0; font-size: 12px; }
.badge.incomplete, .badge.unknown, .badge.unsupported { background: #fff0d5; color: #794400; }
.badge.known { background: #e1f1e9; color: #215d3f; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; padding: 8px; background: #f2f6fa;
  border: 1px solid #d7e1eb; font-size: 12px; max-height: 45vh; overflow: auto; }
details > summary { cursor: pointer; padding: 5px 0; }
#record-id { width: min(55vw, 680px); } #advanced { margin: 10px; }
.pager { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin: 8px 0; }
.list-note { margin: 6px 0; font-size: 12px; color: #50657a; }
#search-results { max-height: 50vh; overflow: auto; } #search-progress { min-height: 20px; }
@media (max-width: 1180px) {
  #workspace { grid-template-columns: 230px minmax(300px, 1fr); }
  #workspace.detail-closed { grid-template-columns: 230px minmax(300px, 1fr); }
  #detail-panel { position: fixed; right: 0; top: 0; bottom: 0; z-index: 5;
    width: min(460px, 96vw); max-height: 100vh; border-radius: 0;
    box-shadow: -6px 0 24px #132c4530; }
}
@media (max-width: 700px) {
  #workspace, #workspace.detail-closed { grid-template-columns: 1fr; }
  #navigation { max-height: 40vh; } header { padding: 12px; } #canvas { height: 55vh; }
}

/* Light professional dashboard overrides */
:root {
  --bg: #f6f8fb; --surface: #ffffff; --surface-2: #f1f5f9;
  --ink: #0f172a; --muted: #64748b; --line: #e2e8f0; --line-strong: #cbd5e1;
  --accent: #2563eb; --accent-soft: #dbeafe; --accent-ink: #1d4ed8;
  --known: #15803d; --known-soft: #dcfce7;
  --incomplete: #b45309; --incomplete-soft: #fef3c7;
  --unknown: #475569; --unsupported: #b91c1c; --unsupported-soft: #fee2e2;
  --fam-embedding: #be185d; --fam-attention: #7c3aed; --fam-ff: #0369a1;
  --fam-norm: #78716c; --fam-output: #0f766e; --fam-structure: #64748b;
  --radius: 10px; --radius-sm: 6px; --pill: 999px;
  --shadow: 0 1px 2px rgba(15,23,42,.05), 0 10px 28px rgba(15,23,42,.06);
  color-scheme: light; color: var(--ink); background: var(--bg);
  font-family: system-ui, -apple-system, "Segoe UI", "Noto Sans SC", sans-serif;
}
body { margin: 0; background: var(--bg); }
header { background: var(--surface); color: var(--ink); padding: 14px 20px;
  border-bottom: 1px solid var(--line); position: sticky; top: 0; z-index: 10; }
.header-main { display: flex; align-items: flex-start; justify-content: space-between;
  gap: 16px; }
.brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
.brand-mark { width: 36px; height: 36px; border-radius: 10px; background: var(--accent);
  color: #fff; display: grid; place-items: center; font-size: 11px; font-weight: 700;
  letter-spacing: .04em; flex: 0 0 auto; }
h1 { font-size: 20px; line-height: 1.25; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 8px 0; } h3 { font-size: 14px; margin: 12px 0 6px; }
button, input, select { padding: 6px 10px; border: 1px solid var(--line-strong);
  border-radius: var(--pill); background: var(--surface); color: var(--ink); }
button:hover { background: var(--surface-2); }
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible,
summary:focus-visible { outline: 3px solid var(--accent-soft); outline-offset: 2px; }
a { color: var(--accent-ink); }
.notice { border-left-color: var(--incomplete); background: var(--incomplete-soft);
  border-radius: var(--radius-sm); }
#report-status { display: inline-block; margin-top: 4px; padding: 3px 9px;
  border-radius: var(--pill); background: var(--incomplete-soft); color: var(--incomplete);
  font-size: 12px; font-weight: 600; }
#scenario-summary { color: var(--muted); font-size: 12px; }
#status { color: var(--muted); font-size: 12px; min-height: 20px; }
.summary-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 8px; margin: 10px 0 2px; }
.summary-card { border: 1px solid var(--line); border-radius: var(--radius-sm);
  background: var(--surface); padding: 8px 10px; min-width: 0; }
.summary-value { display: block; font-size: 16px; font-weight: 600;
  font-variant-numeric: tabular-nums; white-space: normal; overflow-wrap: anywhere;
  line-height: 1.25; }
.summary-value.long { font-size: 13px; }
.summary-label { display: block; color: var(--muted); font-size: 11px; margin-top: 2px; }
#workspace { grid-template-columns: 240px minmax(0, 1fr) 380px; gap: 12px; padding: 12px; }
.panel { background: var(--surface); border: 1px solid var(--line);
  border-radius: var(--radius); box-shadow: var(--shadow); }
#navigation, #detail-panel { max-height: calc(100vh - 190px); }
#workspace.detail-closed { grid-template-columns: 240px minmax(0, 1fr); }
#canvas { height: clamp(380px, 68vh, 860px); background: #fbfdff;
  border: 1px solid var(--line); border-radius: var(--radius-sm); }
.zoom-pill { display: inline-flex; align-items: center; gap: 2px; padding: 3px;
  border: 1px solid var(--line); border-radius: var(--pill); background: var(--surface); }
.zoom-pill button { border: 0; padding: 4px 8px; background: transparent; }
#zoom-label { min-width: 44px; text-align: center; color: var(--muted); font-size: 12px;
  font-variant-numeric: tabular-nums; }
svg text { fill: var(--ink); stroke: none; text-shadow: none; paint-order: normal; }
svg text.node-title { font-weight: 600; }
svg text.node-meta, svg text.node-metric { font-size: 11px; fill: var(--muted); }
svg line { stroke: #64748b; stroke-width: 1.4; }
svg line.control { stroke: var(--fam-attention); stroke-dasharray: 5 4; }
svg line:focus { stroke: var(--accent); stroke-width: 3; }
svg .arrowhead.data { fill: #64748b; }
svg .arrowhead.control { fill: var(--fam-attention); }
svg rect.node-card { fill: var(--surface); stroke: var(--line-strong); stroke-width: 1; }
svg rect.node-card.unsupported { fill: var(--unsupported-soft); stroke: var(--unsupported); }
svg rect.node-card.family-embedding { stroke: var(--fam-embedding); }
svg rect.node-card.family-attention { stroke: var(--fam-attention); }
svg rect.node-card.family-ff { stroke: var(--fam-ff); }
svg rect.node-card.family-norm { stroke: var(--fam-norm); }
svg rect.node-card.family-output { stroke: var(--fam-output); }
svg rect.node-card.family-structure { stroke: var(--fam-structure); }
svg rect.node-stripe { fill: var(--fam-structure); }
svg rect.node-stripe.family-embedding { fill: var(--fam-embedding); }
svg rect.node-stripe.family-attention { fill: var(--fam-attention); }
svg rect.node-stripe.family-ff { fill: var(--fam-ff); }
svg rect.node-stripe.family-norm { fill: var(--fam-norm); }
svg rect.node-stripe.family-output { fill: var(--fam-output); }
svg rect.node-stripe.family-structure { fill: var(--fam-structure); }
svg circle.node-status { fill: var(--unknown); }
svg circle.node-status.represented { fill: var(--known); }
svg circle.node-status.unsupported { fill: var(--unsupported); }
svg g.selected rect.node-card,
svg g:focus rect.node-card {
  fill: var(--accent-soft); stroke: var(--accent); stroke-width: 2;
}
svg g.selected rect.node-card.unsupported,
svg g:focus rect.node-card.unsupported {
  fill: var(--unsupported-soft); stroke: var(--unsupported); stroke-width: 2;
}
svg g.selected rect.node-stripe,
svg g:focus rect.node-stripe { stroke: none; }
svg g:hover rect.node-card { stroke: var(--accent-ink); }
svg g[data-node-id], svg g[data-node-id]:focus, svg g[data-node-id]:focus-visible {
  outline: none !important;
}
svg g.related rect.node-card { stroke: var(--accent-ink); }
svg line.related { stroke: var(--accent); stroke-width: 2.4; opacity: 1; }
svg line.dimmed { opacity: .16; }
svg line.module-edge:not(.related):not(.dimmed) { opacity: .55; }
svg path.edge { fill: none; stroke: #64748b; stroke-width: 1.8; cursor: pointer;
  stroke-linejoin: round; stroke-linecap: round; }
svg path.edge.control { stroke: var(--fam-attention); stroke-dasharray: 5 4; }
svg path.edge:focus { stroke: var(--accent); stroke-width: 3; }
svg path.edge.related { stroke: var(--accent); stroke-width: 2.4; opacity: 1; }
svg path.edge.dimmed { opacity: .16; }
svg path.edge.module-edge:not(.related):not(.dimmed) { opacity: .55; }
svg path.edge.bundle { stroke: var(--accent-ink); stroke-width: 2; opacity: .7; }
svg text.bundle-label { font-size: 11px; fill: var(--accent-ink); paint-order: stroke;
  stroke: var(--surface); stroke-width: 3px; }
.detail-summary { border: 1px solid var(--line); border-radius: var(--radius-sm);
  background: var(--surface-2); padding: 10px 12px; margin-bottom: 10px; }
.detail-summary h2 { margin: 0 0 2px; font-size: 15px; }
.metric-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
  gap: 6px; margin-top: 8px; }
.metric-card { border: 1px solid var(--line); border-radius: var(--radius-sm);
  background: var(--surface); padding: 6px 8px; min-width: 0; }
.metric-card .value { display: block; font-weight: 600; font-variant-numeric: tabular-nums;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.metric-card .label { display: block; color: var(--muted); font-size: 11px; }
.detail-section { border-top-color: var(--line); }
.detail-section > summary { font-weight: 600; font-size: 14px; padding: 4px 0; }
.detail-section[open] > summary { margin-bottom: 4px; }
.detail-title-text { font-weight: 600; }
.badge { background: var(--surface-2); border-radius: var(--pill); font-size: 11px; }
.badge.incomplete, .badge.unknown, .badge.unsupported {
  background: var(--incomplete-soft); color: var(--incomplete); }
.badge.known { background: var(--known-soft); color: var(--known); }
pre { background: var(--surface-2); border-color: var(--line); border-radius: var(--radius-sm); }
body.focus-mode header, body.focus-mode #navigation, body.focus-mode #detail-panel,
body.focus-mode #advanced { display: none; }
body.focus-mode #workspace { grid-template-columns: 1fr; padding: 8px; }
body.focus-mode main { border: 0; box-shadow: none; padding: 8px; }
body.focus-mode #canvas { height: calc(100vh - 150px); }
@media (max-width: 1180px) {
  #workspace, #workspace.detail-closed { grid-template-columns: 230px minmax(0, 1fr); }
  #detail-panel { position: fixed; right: 0; top: 0; bottom: 0; z-index: 5;
    width: min(460px, 96vw); max-height: 100vh; border-radius: 0;
    box-shadow: -6px 0 24px rgba(15,23,42,.18); }
}
@media (max-width: 700px) {
  #workspace, #workspace.detail-closed { grid-template-columns: 1fr; }
  #navigation { max-height: 40vh; }
  header { padding: 12px; }
  #canvas { height: 55vh; }
  .header-main { flex-direction: column; }
}
@media (max-width: 700px) {
  .summary-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .toolbar > label { flex: 1 1 45%; }
  #detail-panel { width: 100vw; }
}
#workspace { position: relative; --nav-width: 240px; --detail-width: 380px;
  grid-template-columns: var(--nav-width) minmax(0, 1fr) var(--detail-width); }
#workspace.detail-closed { grid-template-columns: var(--nav-width) minmax(0, 1fr); }
.splitter { position: absolute; top: 12px; bottom: 12px; width: 10px; z-index: 6;
  cursor: col-resize; touch-action: none; }
.splitter::after { content: ""; position: absolute; top: 0; bottom: 0; left: 4px; width: 2px;
  background: var(--line); border-radius: 2px; }
.splitter:hover::after, .splitter.dragging::after,
.splitter:focus-visible::after { background: var(--accent); width: 3px; }
#split-left { left: calc(12px + var(--nav-width) + 1px); }
#split-right { right: calc(12px + var(--detail-width) + 1px); }
#workspace.detail-closed #split-right, body.focus-mode .splitter { display: none; }
@media (max-width: 1180px) {
  #workspace, #workspace.detail-closed { grid-template-columns: var(--nav-width) minmax(0, 1fr); }
  #split-right { display: none; }
}
@media (max-width: 700px) {
  #workspace, #workspace.detail-closed { grid-template-columns: 1fr; }
  .splitter { display: none; }
}
"""

HTML_BODY = """
<header>
<div class="header-main">
<div class="brand"><span class="brand-mark">M2H</span><div>
<h1>Model2Hardware · Decode 工作负载分析</h1>
<div id="report-status"></div></div></div>
<div class="toolbar" aria-label="数据下载">
<button id="download-html" disabled>保存完整 HTML</button>
<button id="download-json" disabled>下载数值 JSON</button>
<button id="download-csv" disabled>下载节点 CSV</button>
<button id="report-info" disabled>报告与来源信息</button></div>
</div>
<p id="scenario-summary"></p>
<div id="summary-cards" class="summary-cards" aria-label="报告摘要"></div>
<div id="status" role="status" aria-live="polite">等待本地解压与完整性检查…</div>
</header>
<div id="workspace">
<aside id="navigation" class="panel" aria-label="层级与检索">
<h2>层级导航</h2><div id="tree"></div>
<label for="layer-jump">跳转到层（零基）</label><select id="layer-jump"><option
  value="">选择层</option></select>
<label for="layer-type">按类型跳转</label><select id="layer-type"><option
  value="">选择类型</option></select>
<h2>全局检索</h2><form id="search-form">
<label for="search-query">ID、节点名称或算子</label><input id="search-query" autocomplete="off">
<div class="toolbar"><label>范围 <select id="search-kind">
<option value="all">节点与 Tensor</option><option value="node">节点</option>
<option value="tensor">Tensor</option><option value="storage">storage 全量清单</option>
</select></label><button type="submit" id="search-submit" disabled>检索</button></div>
<label><input id="orphan-only" type="checkbox">仅无 Tensor 引用的 storage</label></form>
<p id="search-progress" role="status"></p><div id="search-results"></div></aside>
<div class="splitter" id="split-left" role="separator" aria-orientation="vertical"
  aria-label="调整导航宽度" tabindex="0"></div>
<main class="panel" aria-label="语义运算图">
<nav id="breadcrumbs" aria-label="当前位置"></nav><h2 id="scope">当前层级</h2>
<div class="toolbar"><button id="history-back" disabled>后退</button>
<button id="history-forward" disabled>前进</button><button id="back" disabled>上一级</button>
<button id="previous" disabled>上一页</button><button id="next" disabled>下一页</button>
<span id="page-label"></span></div>
<div class="toolbar">
<div class="zoom-pill" role="group" aria-label="缩放">
<button id="zoom-out" disabled aria-label="缩小">−</button>
<button id="zoom-in" disabled aria-label="放大">＋</button>
<button id="fit" disabled>适应</button>
<button id="zoom-reset" disabled>100%</button><span id="zoom-label"></span>
</div>
<button id="focus-mode" disabled>专注图</button>
<button id="show-details" disabled>打开详情</button></div>
<div class="toolbar"><label>状态 <select id="status-filter"><option value="all">全部节点</option>
<option value="unsupported">尚不支持</option><option value="unknown">含未知指标</option>
<option value="incomplete">含不完整小计</option></select></label><button
  id="reset-filter">恢复全部</button>
<label>卡片指标 <select id="metric-select"><option value="flops">FLOPs</option>
<option value="resident_capacity">驻留容量</option><option value="logical_read">逻辑读取</option>
<option value="logical_write">逻辑写入</option><option value="allocated_budget">分配预算</option>
</select></label>
<label>边 <select id="edge-filter"><option value="module">模块边</option>
<option value="bundle">聚合边</option><option value="focus">焦点边</option>
<option value="all">全部</option><option value="data">数据</option>
<option value="control">控制</option></select></label>
<label>层 <select id="layer-filter"><option value="all">全部层</option></select></label>
<button id="overview-toggle" disabled>概览</button></div>
<div id="canvas" tabindex="0" aria-label="图画布，可滚动或拖动平移"><svg id="graph" role="group"
  aria-label="当前子图"></svg></div>
<p id="filter-notice" class="muted"></p>
<p class="legend">实线箭头：生产者 → 消费者；虚线箭头：前置 → 后继。
入口/出口包括跨页关系。逻辑依赖不是 HBM 流量或执行时间线。拖动空白处平移，Ctrl+滚轮缩放。</p>
<p id="edge-notice" class="muted"></p>
<details id="edge-list"><summary>完整依赖列表（包含未绘制边）</summary><div
  id="edges"></div></details>
</main>
<div class="splitter" id="split-right" role="separator" aria-orientation="vertical"
  aria-label="调整详情宽度" tabindex="0"></div>
<aside id="detail-panel" class="panel" aria-label="所选对象详情">
<div class="toolbar"><h2 id="detail-title">详情</h2><button
  id="toggle-details" disabled>全部展开</button><button
  id="close-details">关闭详情</button></div>
<button id="descend" disabled>进入所选节点子级</button><div id="detail-content"></div>
</aside></div>
<details id="advanced" class="panel"><summary>原始记录检查与导出说明</summary>
<p>数值保持原始精度。未知不是零，known_subtotal 不是总量；预算不是预测时延。
CSV 含来源文本，电子表格导入时请按文本处理。界面只读，不重算分析。</p>
<label>类别 <select
  id="record-kind"><option>node</option><option>tensor</option><option>storage</option>
<option>evidence</option><option>binding</option><option>relation</option><option>view</option></select></label>
<label>ID <input id="record-id" autocomplete="off"></label><button id="inspect"
  disabled>读取记录</button>
<pre id="detail"></pre><details><summary>原始报告摘要</summary><pre id="summary"></pre></details>
</details><noscript>需要启用 JavaScript；数值亦可读取随附 JSON/CSV。</noscript>
"""

UI_SCRIPT = r"""
  var currentView, visibleNodes = [], detailGeneration = 0, searchGeneration = 0;
  var zoom = 1, graphWidth = 600, graphHeight = 200, history = [], historyPosition = -1;
  var selection = null, detailReturnFocus = null, splitterState = null;
  var overviewMode = false;
  var listGenerations = new WeakMap();
  var metricNames = {
    macs: "乘累加 MAC", flops: "浮点运算 FLOPs", special_operations: "特殊操作",
    resident_capacity: "驻留容量", logical_read: "逻辑读取", logical_write: "逻辑写入",
    stage_average_compute: "阶段平均算力需求", stage_average_bandwidth: "阶段平均带宽需求",
    local_compute: "局部算力需求", local_bandwidth: "局部带宽需求", allocated_budget: "分配时间预算"
  };
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function element(tag, text, className) {
    var node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  function button(text, action, label) {
    var node = element("button", text); node.type = "button";
    if (label) node.setAttribute("aria-label", label);
    node.addEventListener("click", function () { run(action); }); return node;
  }
  function block(parent, title, note, collapsed) {
    var node = element("details", undefined, "detail-section");
    node.open = !collapsed;
    var summary = element("summary");
    summary.appendChild(element("span", title, "detail-title-text"));
    node.appendChild(summary);
    if (note) node.appendChild(element("p", note, "list-note"));
    parent.appendChild(node); return node;
  }
  function fields(parent, pairs) {
    var list = element("dl");
    pairs.forEach(function (pair) {
      list.appendChild(element("dt", pair[0]));
      list.appendChild(element("dd", pair[1] === null || pair[1] === undefined ? "未提供" :
        String(pair[1])));
    }); parent.appendChild(list);
  }
  function prettyKnown(value) {
    if (!value || value.value === null) return "未知：" + (value && value.reason || "未提供");
    return Array.isArray(value.value) ? "[" + value.value.join(", ") + "]" : String(value.value);
  }
  function metricText(metric) {
    if (!metric) return "尚未提供该指标";
    if (metric.status === "known") return metric.value + " " + metric.unit;
    var label = {unknown: "未知", unsupported: "尚不支持", incomplete: "总量未知"}[metric.status];
    if (metric.status === "incomplete" && metric.known_subtotal !== null) {
      label += "；已知小计 " + metric.known_subtotal + " " + metric.unit;
    }
    return label + "；" + metric.reason;
  }
  function metricBrief(metric) {
    if (!metric) return "尚未提供";
    if (metric.status === "known") return metric.value + " " + metric.unit;
    if (metric.status === "incomplete" && metric.known_subtotal !== null) {
      return "总量未知 · 小计 " + metric.known_subtotal + " " + metric.unit;
    }
    return "未知";
  }
  function nodeFamily(value) {
    var text = ((value.navigation.label || "") + " " + (value.node.operator || ""))
      .toLocaleLowerCase();
    if (/embedding|lookup|token/.test(text)) return "embedding";
    if (/kda|delta|mla|attention|softmax/.test(text)) return "attention";
    if (/moe|expert|ffn|mlp|dense|situ/.test(text)) return "ff";
    if (/norm|attnres|residual/.test(text)) return "norm";
    if (/output|lm head|logits|argmax|sampling/.test(text)) return "output";
    return "structure";
  }
  function layerType(label) {
    var text = (label || "").toLocaleLowerCase();
    if (text.indexOf("kda") >= 0 && text.indexOf("dense") >= 0) return "KDA + dense";
    if (text.indexOf("kda") >= 0) return "KDA + MoE";
    if (text.indexOf("mla") >= 0) return "MLA + MoE";
    return "其他层";
  }
  function compact(text, limit) {
    var chars = Array.from(text); return chars.slice(0, limit).join("") + (chars.length > limit ?
      "…" : "");
  }
  function paged(parent, items, draw, emptyText, pageSize) {
    var body = element("div"), controls = element("div", undefined, "pager"), position = 0, token
      = 0;
    var listToken = {}; listGenerations.set(parent, listToken);
    parent.appendChild(body); parent.appendChild(controls); pageSize = pageSize || 20;
    async function update() {
      var turn = ++token, fragment = document.createDocumentFragment();
      if (!items.length) fragment.appendChild(element("p", emptyText || "无记录", "muted"));
      for (var i = position; i < Math.min(position + pageSize, items.length); i++) {
        await draw(fragment, items[i], i);
      }
      // Nested lists may still live in a fragment. Only a newer list replaces this one.
      if (turn !== token || listGenerations.get(parent) !== listToken) return;
      clear(body); body.appendChild(fragment); clear(controls);
      var previous = button("上一组", function () { position -= pageSize; return update(); });
      var next = button("下一组", function () { position += pageSize; return update(); });
      previous.disabled = position === 0; next.disabled = position + pageSize >= items.length;
      controls.appendChild(previous);
      controls.appendChild(element("span", "共 " + items.length + " 项 · " +
        (items.length ? position + 1 : 0) + "–" + Math.min(position + pageSize, items.length)));
      controls.appendChild(next);
    }
    return update();
  }
  async function pathTo(id) {
    var path = [];
    while (id !== null) {
      var value = await record("node", id); path.unshift({id: id, label: value.navigation.label});
      id = value.navigation.parent_id;
    }
    return path;
  }
  function openDetails(focus) {
    el("detail-panel").classList.remove("closed");
      el("workspace").classList.remove("detail-closed");
    if (focus && window.matchMedia("(max-width: 1180px)").matches) {
      detailReturnFocus = document.activeElement; el("close-details").focus();
    }
  }
  function closeDetails() {
    el("detail-panel").classList.add("closed"); el("workspace").classList.add("detail-closed");
    if (detailReturnFocus && detailReturnFocus.isConnected) detailReturnFocus.focus();
    else el("show-details").focus();
  }
  function badge(parent, text, status) { parent.appendChild(element("span", text, "badge " +
    (status || ""))); }
  function evidenceList(parent, references) {
    return paged(parent, references, async function (list, reference) {
      var value = await record("evidence", reference.evidence_ref), row = element("div",
        undefined, "entry");
      badge(row, value.status, value.status);
      fields(row, [["来源", value.reference], ["说明", value.explanation],
        ["假设", value.assumptions.length ? value.assumptions.join("\n") : "无额外假设"]]);
      // Only user-activated http(s) links; local paths and dangerous schemes stay text.
      try {
        var url = new URL(value.reference);
        if ((url.protocol === "https:" || url.protocol === "http:") && !url.username &&
          !url.password) {
          var link = element("a", "打开来源（需联网）"); link.href = url.href;
          link.target = "_blank"; link.rel = "noopener noreferrer"; row.appendChild(link);
        }
      } catch (_) { /* Relative source references remain copyable text. */ }
      list.appendChild(row);
    }, "尚未提供证据");
  }
  async function showMetrics(parent, metrics, names, note) {
    if (note) parent.appendChild(element("p", note, "list-note"));
    for (var name of names) {
      var rows = metrics.filter(function (row) { return row.name === name; });
      parent.appendChild(element("h3", metricNames[name]));
      if (!rows.length) parent.appendChild(element("p", "尚未提供该指标", "muted"));
      for (var row of rows) {
        var box = element("div", undefined, "entry"); parent.appendChild(box);
        badge(box, row.metric.status, row.metric.status);
        fields(box, [["精度", prettyKnown(row.precision)], ["数值", metricText(row.metric)],
          ["公式", row.metric.formula_ref]]);
        var details = element("details"); details.appendChild(element("summary", "公式依据与假设"));
        box.appendChild(details); await evidenceList(details, [row.metric.evidence]);
      }
    }
  }
  function tensorList(parent, ids, note) {
    if (note) parent.appendChild(element("p", note, "list-note"));
    return paged(parent, ids, async function (list, id) {
      var tensor = await record("tensor", id), row = element("div", undefined, "entry");
      row.appendChild(button(id, function () { return inspect("tensor", id); }));
      row.appendChild(element("p", "逻辑 shape " + prettyKnown(tensor.shape) +
        " · 存储精度 " + prettyKnown(tensor.storage_dtype) + " · " + tensor.role, "muted"));
      list.appendChild(row);
    }, "无直接关联记录");
  }
  function nodeLinks(parent, ids, emptyText) {
    return paged(parent, ids, async function (list, id) {
      var node = await record("node", id), row = element("div", undefined, "entry");
      row.appendChild(button(node.navigation.label + " · " + id, function () {
        return locateNode(id); }));
      list.appendChild(row);
    }, emptyText || "无节点端点（外部边界）");
  }
  function bindingList(parent, ids) {
    return paged(parent, ids, async function (list, id) {
      var binding = await record("binding", id), row = element("div", undefined, "entry");
      badge(row, binding.status, binding.status);
      fields(row, [["框架", binding.framework + " " + binding.version], ["commit", binding.commit],
        ["symbols", binding.symbols.join("\n")], ["kernel / collective",
          binding.primitives.join("\n")],
        ["原因", binding.reason]]);
      Object.keys(binding.conditions).sort().forEach(function (key) {
        fields(row, [[key, prettyKnown(binding.conditions[key])]]);
      });
      list.appendChild(row);
      await nodeLinks(row, binding.node_ids); await evidenceList(row, binding.evidence);
    }, "尚未提供该节点静态映射；不表示已执行或无运行时开销");
  }
  function nodeSummary(value) {
    var node = value.node, grid = element("div", undefined, "metric-grid");
    ["flops", "resident_capacity", "logical_read", "logical_write"].forEach(function (name) {
      var row = value.metrics.filter(function (item) { return item.name === name; })[0];
      if (!row) return;
      var card = element("div", undefined, "metric-card");
      card.appendChild(element("span", metricBrief(row.metric), "value"));
      card.title = metricText(row.metric);
      card.appendChild(element("span", metricNames[name], "label"));
      grid.appendChild(card);
    });
    var box = element("div", undefined, "detail-summary");
    box.appendChild(element("h2", node.label));
    box.appendChild(element("p", node.id + " · " + node.kind + " · " + node.support, "muted"));
    box.appendChild(grid);
    return box;
  }
  async function renderSummaryCards() {
    var container = el("summary-cards"); clear(container);
    var counts = index.summary.counts || {};
    var root = await record("node", index.root_id);
    function metric(name) {
      return root.metrics.filter(function (row) { return row.name === name; })[0];
    }
    [
      ["节点", counts.nodes], ["Tensor", counts.tensors], ["Storage", counts.storages],
      ["指标", counts.metrics], ["unsupported", counts.unsupported_operators],
      ["根 FLOPs", metricBrief((metric("flops") || {}).metric)],
      ["根驻留", metricBrief((metric("resident_capacity") || {}).metric)],
      ["根读取", metricBrief((metric("logical_read") || {}).metric)],
      ["根写入", metricBrief((metric("logical_write") || {}).metric)]
    ].forEach(function (pair) {
      var card = element("div", undefined, "summary-card");
      var text = pair[1] === undefined || pair[1] === null ? "—" : String(pair[1]);
      card.appendChild(element("span", text, "summary-value" + (text.length > 14 ? " long" : "")));
      card.appendChild(element("span", pair[0], "summary-label"));
      container.appendChild(card);
    });
  }
  async function nodeDetails(parent, value) {
    parent.appendChild(nodeSummary(value));
    var node = value.node, identity = block(parent, "身份与语义");
    var path = await pathTo(node.id);
    fields(identity, [["ID", node.id], ["路径", path.map(function (item) { return item.label + " ["
      + item.id + "]"; }).join(" → ")],
      ["层级", node.kind], ["逻辑算子", node.operator], ["层号（零基）",
        node.layer_indices.join(", ")],
      ["支持状态", node.support], ["不支持原因", node.unsupported_reason]]);
    identity.appendChild(element("p", "represented 仅表示已有表征，不等于语义核验通过。", "muted"));
    var io = block(parent, "输入输出与 Tensor 变化", null, true);
    await tensorList(block(io, "直接输入"), value.input_tensor_ids);
    await tensorList(block(io, "直接输出"), value.output_tensor_ids);
    if (value.navigation.children.length) {
      await tensorList(block(io, "后代边界输入"), value.boundary_input_tensor_ids,
        "只列穿过容器边界的 Tensor，不把所有内部数据称为外部输入。");
      await tensorList(block(io, "后代边界输出"), value.boundary_output_tensor_ids);
    }
    await showMetrics(block(parent, "计算特征"), value.metrics, ["macs", "flops",
      "special_operations"],
      "1 FMA = 2 FLOPs；MAC、FLOPs 与特殊操作分别显示。");
    await showMetrics(block(parent, "访存特征"), value.metrics,
      ["resident_capacity", "logical_read", "logical_write"],
      "驻留容量与逻辑访问分别显示；逻辑字节不是 HBM 流量，关联 storage 不能替代已报告容量。");
    await showMetrics(block(parent, "需求与预算", null, true), value.metrics,
      ["stage_average_compute", "stage_average_bandwidth", "local_compute", "local_bandwidth",
        "allocated_budget"],
      "未提供的需求待 M4；时间预算不是预测 E2E、TTFT 或 TPOT。不在界面重算或相加。");
    var runtime = block(parent, "运行时对照",
      "静态证据，不是已执行、实测或唯一命中。", true);
    var sources = index.summary.snapshot && index.summary.snapshot.code_sources || [];
    sources.forEach(function (source) {
      fields(runtime, [["报告代码来源", source.repository], ["revision", source.requested_revision],
        ["commit", source.commit]]);
    });
    if (!sources.length) runtime.appendChild(element("p", "报告尚无运行时代码来源", "muted"));
    await bindingList(block(runtime, "直接绑定"), value.binding_ids);
    await bindingList(block(runtime, "后代绑定索引"), value.descendant_binding_ids);
    var device = index.summary.device_recommendation;
    fields(block(parent, "器件适配建议", null, true), [["状态", device.status], ["目录版本",
      device.catalog_version],
      ["原因", device.reason]]);
    await evidenceList(block(parent, "依据与限制", null, true), node.evidence);
  }
  async function tensorDetails(parent, tensor) {
    fields(block(parent, "Tensor 身份与形状"), [["ID", tensor.id], ["角色", tensor.role],
      ["逻辑 shape", prettyKnown(tensor.shape)], ["stored shape", prettyKnown(tensor.stored_shape)],
      ["存储 dtype", prettyKnown(tensor.storage_dtype)], ["计算 dtype",
        prettyKnown(tensor.compute_dtype)],
      ["累加 dtype", prettyKnown(tensor.accumulation_dtype)]]);
    await nodeLinks(block(parent, "生产者"), tensor.producer === null ? [] : [tensor.producer],
      "外部输入，无 producer");
    await nodeLinks(block(parent, "消费者"), tensor.consumers, "外部输出或无 consumer");
    var storage = await record("storage", tensor.storage_id), linked = block(parent,
      "Storage 与别名");
    linked.appendChild(button(tensor.storage_id, function () { return inspect("storage",
      tensor.storage_id); }));
    await tensorList(linked, storage.tensor_ids,
      "同 storage 的 Tensor 仅表示别名，不自动代表原地更新安全，不添加下一步回边。");
    await evidenceList(block(parent, "来源与假设"), tensor.evidence);
  }
  async function storageDetails(parent, value) {
    var storage = value.storage;
    fields(block(parent, "Storage"), [["ID", storage.id], ["类别", storage.category], ["容量",
      metricText(storage.capacity)],
      ["公式", storage.capacity.formula_ref]]);
    await tensorList(block(parent, "引用与别名 Tensor"), value.tensor_ids,
      value.tensor_ids.length ? "关联列表不作为额外容量相加。" :
        "无 Tensor 引用；模块归属未在契约中表达，不能猜测或从容量中扣除。");
    await evidenceList(block(parent, "容量依据"), [storage.capacity.evidence]);
  }
  async function relationDetails(parent, relation) {
    fields(block(parent, "逻辑关系"), [["种类", relation.kind], ["前置 / producer",
      relation.before],
      ["后继 / consumer", relation.after], ["控制原因", relation.reason]]);
    await nodeLinks(block(parent, "跳转真实端点"), [relation.before, relation.after].filter(function
      (id) { return id !== null; }));
    if (relation.kind === "data") {
      await tensorList(block(parent, "Tensor"), [relation.tensor_id]);
    }
  }
  async function inspect(kind, id, focus) {
    var ticket = ++detailGeneration, value = await record(kind, id);
    if (ticket !== detailGeneration) return;
    selected = kind === "node" ? id : null; selection = {kind: kind, id: id};
    el("record-kind").value = kind; el("record-id").value = id;
    say("detail", JSON.stringify(value, null, 2));
    say("detail-title", kind + " · " + (kind === "node" ? value.node.label : id));
    el("descend").disabled = !selected || !value.navigation.children.length;
    var content = el("detail-content"); clear(content);
    el("toggle-details").textContent = "全部展开";
    content.setAttribute("aria-busy", "true"); content.removeAttribute("data-record-id");
    // Separate stages prevent an older asynchronous selection from replacing newer details.
    var stage = element("div"); content.appendChild(stage);
    openDetails(focus !== false);
    if (kind === "node") await nodeDetails(stage, value);
    else if (kind === "tensor") await tensorDetails(stage, value);
    else if (kind === "storage") await storageDetails(stage, value);
    else if (kind === "binding") await bindingList(stage, [id]);
    else if (kind === "relation") await relationDetails(stage, value);
    else if (kind === "evidence") await evidenceList(stage, [{evidence_ref: id}]);
    else stage.appendChild(element("pre", JSON.stringify(value, null, 2)));
    if (ticket !== detailGeneration) return;
    content.setAttribute("aria-busy", "false"); content.setAttribute("data-record-id", id);
    content.setAttribute("data-record-kind", kind);
    highlight(); applyEdgeFocus(); remember();
  }
  function highlight() {
    var graph = el("graph");
    graph.querySelectorAll("g[data-node-id]").forEach(function (group) {
      group.classList.toggle("selected", group.getAttribute("data-node-id") === selected);
      group.classList.remove("related");
    });
    graph.querySelectorAll("path[data-edge-index]").forEach(function (line) {
      line.classList.remove("related", "dimmed");
    });
    if (!selected || !currentView) return;
    var related = new Set(), neighbors = new Set();
    currentView.edges.forEach(function (edge, index) {
      if (edge.before === selected || edge.after === selected) {
        related.add(String(index));
        if (edge.before) neighbors.add(edge.before);
        if (edge.after) neighbors.add(edge.after);
      }
    });
    graph.querySelectorAll("path[data-edge-index]").forEach(function (line) {
      if (related.has(line.getAttribute("data-edge-index"))) line.classList.add("related");
      else line.classList.add("dimmed");
    });
    graph.querySelectorAll("g[data-node-id]").forEach(function (group) {
      if (neighbors.has(group.getAttribute("data-node-id"))) group.classList.add("related");
    });
  }
  function applyEdgeFocus() {
    if (!currentView || overviewMode) return;
    var mode = el("edge-filter").value;
    if (mode === "bundle") return;
    var visible = currentView.pages[page];
    var selectedInView = selected &&
      Object.prototype.hasOwnProperty.call(visible.positions, selected);
    var lines = [];
    el("graph").querySelectorAll("path[data-edge-index]").forEach(function (line) {
      lines.push(line);
    });
    var chosen = lines.filter(function (line) {
      var edge = currentView.edges[Number(line.getAttribute("data-edge-index"))];
      if (mode === "module" || mode === "all") return true;
      if (mode === "data" || mode === "control") return edge.kind === mode;
      if (selectedInView) return edge.before === selected || edge.after === selected;
      var a = visible.positions[edge.before], b = visible.positions[edge.after];
      return !a || !b;
    });
    // Focus mode is intentionally sparse: 24 drawn edges, full list below.
    if (mode === "focus" && chosen.length > 24) chosen = chosen.slice(0, 24);
    var shown = new Set(chosen);
    lines.forEach(function (line) {
      line.style.display = shown.has(line) ? "" : "none";
      line.classList.toggle("module-edge", mode === "module");
    });
    var labels = {module: "模块边", focus: "焦点边", all: "全部", data: "数据",
      control: "控制"};
    say("edge-notice", "当前显示 " + chosen.length + " 条合并边（边模式：" +
      (labels[mode] || mode) + (mode === "focus" ? "；最多 24 条" : "") +
      (mode === "module" ? "；保留模块前后依赖" : "") + "）；隐藏 " +
      (lines.length - chosen.length) + " 条；完整列表共 " + currentView.edges.length +
      " 条，含筛选隐藏及页外关系。" +
      (currentView.projection_cycle ? "投影成环，网格回退，不删边。" : "确定竖向分层布局。"));
  }
  function snapshot() {
    return {id: current, page: page, selection: selection, zoom: zoom,
      left: el("canvas").scrollLeft, top: el("canvas").scrollTop,
      filter: el("status-filter").value, metric: el("metric-select").value,
      edge: el("edge-filter").value, layer: el("layer-filter").value,
      overview: overviewMode};
  }
  function remember() { if (historyPosition >= 0) history[historyPosition] = snapshot(); }
  function historyButtons() {
    el("history-back").disabled = historyPosition <= 0;
    el("history-forward").disabled = historyPosition + 1 >= history.length;
  }
  function setZoom(value, left, top) {
    zoom = Math.max(0.02, Math.min(4, value));
    var graph = el("graph"); graph.setAttribute("width", graphWidth * zoom);
      graph.setAttribute("height", graphHeight * zoom);
    say("zoom-label", (zoom * 100).toFixed(1) + "%");
    if (left !== undefined) { el("canvas").scrollLeft = left; el("canvas").scrollTop = top; }
    remember();
  }
  function fitGraph() {
    setZoom(Math.min(1, (el("canvas").clientWidth - 12) / graphWidth,
      (el("canvas").clientHeight - 12) / graphHeight), 0, 0);
  }
  function zoomBy(factor) {
    var canvas = el("canvas"), old = zoom;
    setZoom(zoom * factor);
    canvas.scrollLeft = (canvas.scrollLeft + canvas.clientWidth / 2) * zoom / old -
      canvas.clientWidth / 2;
    canvas.scrollTop = (canvas.scrollTop + canvas.clientHeight / 2) * zoom / old -
      canvas.clientHeight / 2;
    remember();
  }
  function matchesStatus(value) {
    var filter = el("status-filter").value;
    if (filter === "all") return true;
    if (filter === "unsupported") return value.node.support === "unsupported";
    return value.metrics.some(function (metric) { return metric.metric.status === filter; });
  }
  function matchesLayer(value) {
    var filter = el("layer-filter").value, nav = value.navigation;
    if (filter === "all") return true;
    if (filter === "其他模块") return nav.kind !== "layer_group";
    if (nav.kind !== "layer_group") return true;
    return layerType(nav.label) === filter;
  }
  function cardMetric(value) {
    var name = el("metric-select").value;
    var metrics = value.metrics.filter(function (metric) { return metric.name === name; });
    if (!metrics.length) return "—";
    return metrics.map(function (row) {
      var item = row.metric;
      if (item.status === "known") return item.value + " " + item.unit;
      if (item.status === "incomplete" && item.known_subtotal !== null) {
        return "小计 " + item.known_subtotal + " " + item.unit;
      }
      return {unknown: "未知", unsupported: "尚不支持"}[item.status] || "未知";
    }).join(" | ");
  }
  function cardMetricFull(value) {
    var name = el("metric-select").value;
    var metrics = value.metrics.filter(function (metric) { return metric.name === name; });
    return metrics.length ? metrics.map(function (row) {
      return prettyKnown(row.precision) + ": " + metricText(row.metric);
    }).join(" | ") : "尚未提供该指标";
  }
  async function edgeDetails(edge) {
    ++detailGeneration; selected = null; selection = null; el("descend").disabled = true;
    say("detail-title", "合并依赖 · " + edge.kind); clear(el("detail-content")); openDetails(true);
    var parent = el("detail-content");
    fields(parent, [["显示起点", edge.before || "入口 / 页外"], ["显示终点", edge.after ||
      "出口 / 页外"],
      ["关系数量", edge.relation_ids.length]]);
    parent.appendChild(element("p", "以下为完整原始关系；边数量不表示额外字节成本。", "muted"));
    await paged(parent, edge.relation_ids, async function (list, id) {
      var relation = await record("relation", id), row = element("div", undefined, "entry");
      row.appendChild(button(id, function () { return inspect("relation", id); }));
      row.appendChild(element("p", (relation.before || "外部输入") + " → " + (relation.after ||
        "外部输出")));
      list.appendChild(row);
      if (relation.kind === "data") await tensorList(row, [relation.tensor_id]);
      else row.appendChild(element("p", "控制原因：" + relation.reason));
    }); highlight(); applyEdgeFocus();
  }
  function drawOverview() {
    var graph = el("graph"), groups = {}, order = [];
    clear(graph);
    visibleNodes.forEach(function (pair) {
      var value = pair[1], nav = value.navigation;
      var type = nav.kind === "layer_group" ? layerType(nav.label) : "其他模块";
      if (!groups[type]) {
        groups[type] = {type: type, count: 0, first: pair[0]}; order.push(type);
      }
      groups[type].count++;
    });
    if (!order.length) {
      graphWidth = 600; graphHeight = 100;
      graph.setAttribute("viewBox", "0 0 " + graphWidth + " " + graphHeight);
      graph.appendChild(svg("text", {x: 10, y: 30}, "当前层级没有可分组子项"));
      setZoom(zoom); return;
    }
    var columns = 2, cardW = 300, cardH = 80;
    graphWidth = 40 + columns * 340;
    graphHeight = 70 + Math.ceil(order.length / columns) * 120;
    graph.setAttribute("viewBox", "0 0 " + graphWidth + " " + graphHeight);
    graph.appendChild(svg("text", {x: 10, y: 24},
      "分组概览：按层类型汇总；计数仅导航，不表示执行顺序"));
    order.forEach(function (type, index) {
      var info = groups[type], x = 40 + 340 * (index % columns),
        y = 70 + 120 * Math.floor(index / columns);
      var family = type.indexOf("KDA") >= 0 || type.indexOf("MLA") >= 0 ? "attention" : "structure";
      var group = svg("g", {tabindex: 0, role: "button",
        "aria-label": type + "，" + info.count + " 项", "data-overview-type": type});
      group.appendChild(svg("rect", {x: x, y: y, width: cardW, height: cardH, rx: 8,
        "class": "node-card represented family-" + family}));
      group.appendChild(svg("rect", {x: x, y: y, width: 4, height: cardH, rx: 3,
        "class": "node-stripe family-" + family}));
      group.appendChild(svg("text", {x: x + 12, y: y + 24, "class": "node-title"}, type));
      group.appendChild(svg("text", {x: x + 12, y: y + 44, "class": "node-meta"},
        info.count + " 项 · 点击展开"));
      group.appendChild(svg("text", {x: x + 12, y: y + 64, "class": "node-metric"},
        "仅导航分组，不合成指标"));
      group.addEventListener("click", function () {
        run(function () {
          el("layer-filter").value = type; overviewMode = false;
          el("overview-toggle").textContent = "概览"; return drawGraph();
        });
      });
      group.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          run(function () {
            el("layer-filter").value = type; overviewMode = false;
            el("overview-toggle").textContent = "概览"; return drawGraph();
          });
        }
      });
      graph.appendChild(group);
    });
    setZoom(zoom);
    say("filter-notice", "概览模式：按层类型分组；点击分组展开对应层。");
    say("edge-notice", "概览模式不绘制依赖边；展开后保留模块前后依赖。");
    clear(el("edges"));
  }
  function bundleType(value) {
    var nav = value.navigation;
    return nav.kind === "layer_group" ? layerType(nav.label) : "其他模块";
  }
  function drawBundles(visible, kept, height) {
    var graph = el("graph"), byId = {}, groups = {};
    kept.forEach(function (pair) { byId[pair[0]] = pair[1]; });
    currentView.edges.forEach(function (edge, index) {
      var before = byId[edge.before], after = byId[edge.after];
      if (!before || !after) return;
      var beforeType = bundleType(before), afterType = bundleType(after);
      var key = beforeType + "\u0000" + afterType + "\u0000" + edge.kind;
      if (!groups[key]) {
        groups[key] = {beforeType: beforeType, afterType: afterType, kind: edge.kind,
          indices: [], sx: 0, sy: 0, ax: 0, ay: 0};
      }
      var bundle = groups[key], start = visible.positions[edge.before],
        end = visible.positions[edge.after];
      bundle.indices.push(index);
      bundle.sx += start.x + 125; bundle.sy += start.y + 30;
      bundle.ax += end.x + 125; bundle.ay += end.y + 30;
    });
    var entries = Object.keys(groups).map(function (key) { return groups[key]; });
    entries.forEach(function (bundle, index) {
      var count = bundle.indices.length, sourceKey = "bundle-src-" + index,
        targetKey = "bundle-dst-" + index, positions = {};
      positions[sourceKey] = {x: bundle.sx / count - 125, y: bundle.sy / count - 30};
      positions[targetKey] = {x: bundle.ax / count - 125, y: bundle.ay / count - 30};
      var path = routedEdge({kind: bundle.kind, before: sourceKey, after: targetKey,
        relation_ids: []}, positions, height);
      path.setAttribute("class", "edge bundle " + bundle.kind);
      path.setAttribute("data-bundle-index", String(index));
      path.setAttribute("tabindex", 0); path.setAttribute("role", "button");
      path.setAttribute("aria-label", "聚合边：" + bundle.beforeType + " → " +
        bundle.afterType + "，" + count + " 条");
      var title = path.querySelector("title");
      if (title) title.textContent = bundle.beforeType + " → " + bundle.afterType +
        " · " + count + " 条模块边";
      path.addEventListener("click", function () {
        run(function () { return bundleDetails(bundle); });
      });
      path.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault(); run(function () { return bundleDetails(bundle); });
        }
      });
      graph.appendChild(path);
      var midX = (bundle.sx + bundle.ax) / (2 * count),
        midY = (bundle.sy + bundle.ay) / (2 * count);
      graph.appendChild(svg("text", {x: midX + 4, y: midY - 4, "class": "bundle-label"},
        count + " 条"));
    });
    say("edge-notice", "聚合边：" + entries.length + " 组，覆盖 " +
      entries.reduce(function (sum, item) { return sum + item.indices.length; }, 0) +
      " 条模块边；点击聚合边查看明细；完整列表共 " + currentView.edges.length + " 条。");
  }
  async function bundleDetails(bundle) {
    ++detailGeneration; selected = null; selection = null; el("descend").disabled = true;
    say("detail-title", "聚合边 · " + bundle.beforeType + " → " + bundle.afterType);
    clear(el("detail-content")); openDetails(true);
    var parent = el("detail-content");
    fields(parent, [["来源类型", bundle.beforeType], ["目标类型", bundle.afterType],
      ["边类型", bundle.kind], ["覆盖边数", bundle.indices.length]]);
    parent.appendChild(element("p", "以下为聚合覆盖的模块边；点击单条查看原始关系。", "muted"));
    await paged(parent, bundle.indices, async function (list, index) {
      var edge = currentView.edges[index], row = element("div", undefined, "entry");
      row.appendChild(button((edge.before || "入口") + " → " + (edge.after || "出口") +
        " · " + edge.kind + " · " + edge.relation_ids.length + " 项",
        function () { return edgeDetails(edge); }));
      list.appendChild(row);
    });
    highlight();
  }
  async function drawGraph() {
    if (overviewMode) { drawOverview(); return; }
    var visible = currentView.pages[page], graph = el("graph"), kept =
      visibleNodes.filter(function (pair) {
        return matchesStatus(pair[1]) && matchesLayer(pair[1]);
      });
    var ids = new Set(kept.map(function (pair) { return pair[0]; }));
    var edgeFilter = el("edge-filter").value;
    clear(graph); graphWidth = 600; graphHeight = 200;
    Object.values(visible.positions).forEach(function (p) {
      graphWidth = Math.max(graphWidth, p.x + 290); graphHeight = Math.max(graphHeight, p.y + 140);
    });
    graph.setAttribute("viewBox", "0 0 " + graphWidth + " " + graphHeight);
    graph.appendChild(edgeDefinitions());
    graph.appendChild(svg("text", {x: 10, y: 20}, "入口 / 跨页来源"));
    graph.appendChild(svg("text", {x: 10, y: graphHeight - 10}, "出口 / 跨页去向"));
    if (edgeFilter === "bundle") {
      drawBundles(visible, kept, graphHeight);
    } else {
      visible.edge_indices.forEach(function (edgeIndex) {
        var edge = currentView.edges[edgeIndex];
        if ((Object.prototype.hasOwnProperty.call(visible.positions, edge.before) &&
          !ids.has(edge.before)) ||
            (Object.prototype.hasOwnProperty.call(visible.positions, edge.after) &&
              !ids.has(edge.after))) return;
        var edgePath = routedEdge(edge, visible.positions, graphHeight);
        edgePath.setAttribute("data-edge-index", String(edgeIndex));
        edgePath.setAttribute("tabindex", 0); edgePath.setAttribute("role", "button");
        edgePath.setAttribute("aria-label", edge.kind + " 依赖：" +
          (edge.before || "入口") + " → " + (edge.after || "出口"));
        edgePath.addEventListener("click", function () { run(function () { return edgeDetails(edge);
          }); });
        edgePath.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") { event.preventDefault(); run(function ()
            { return edgeDetails(edge); }); }
        }); graph.appendChild(edgePath);
      });
    }
    kept.forEach(function (pair) {
      var key = pair[0], value = pair[1], nav = value.navigation, p = visible.positions[key],
        metric = cardMetric(value), family = nodeFamily(value);
      var group = svg("g", {tabindex: 0, role: "button", "aria-label": nav.label, "data-node-id":
        key});
      var clipId = "node-clip-" + key.replace(/[^A-Za-z0-9_-]/g, "_");
      var clip = svg("clipPath", {id: clipId});
      clip.appendChild(svg("rect", {x: p.x + 8, y: p.y + 2, width: 234, height: 56}));
      group.appendChild(clip);
      group.appendChild(svg("rect", {x: p.x, y: p.y, width: 250, height: 60, rx: 8, "class":
        "node-card " + nav.support + " family-" + family}));
      group.appendChild(svg("rect", {x: p.x, y: p.y, width: 4, height: 60, rx: 3, "class":
        "node-stripe family-" + family}));
      group.appendChild(svg("circle", {cx: p.x + 238, cy: p.y + 12, r: 4, "class":
        "node-status " + nav.support}));
      group.appendChild(svg("title", {}, nav.label + "\n" + key + "\n" +
        cardMetricFull(value)));
      group.appendChild(svg("text", {x: p.x + 12, y: p.y + 22, "class": "node-title",
        "clip-path": "url(#" + clipId + ")"}, compact(nav.label, 20)));
      group.appendChild(svg("text", {x: p.x + 12, y: p.y + 43, "class": "node-metric",
        "clip-path": "url(#" + clipId + ")"}, compact(metric, 26)));
      group.addEventListener("click", function () { run(function () { return inspect("node",
        key); }); });
      group.addEventListener("dblclick", function () { if (nav.children.length) run(function () {
        return navigate(key, 0); }); });
      group.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); run(function ()
          { return inspect("node", key); }); }
      }); graph.appendChild(group);
    });
    setZoom(zoom);
    say("filter-notice", "当前页隐藏 " + (visibleNodes.length - kept.length) + " / " +
      visibleNodes.length + " 个节点；父级汇总不随筛选变化。" +
      (el("layer-filter").value === "all" ? "" : "；层过滤：" + el("layer-filter").value));
    clear(el("edges"));
    await paged(el("edges"), currentView.edges, async function (list, edge) {
      var row = element("div", undefined, "entry");
      row.appendChild(button(edge.kind + " · " + (edge.before || "入口") + " → " + (edge.after ||
        "出口") +
        " · " + edge.relation_ids.length + " 项", function () { return edgeDetails(edge); }));
      list.appendChild(row);
    }); highlight(); applyEdgeFocus();
  }
  async function render(id, requestedPage) {
    var ticket = ++generation, parent = await record("node", id), view = await record("view", id);
    var number = Math.max(0, Math.min(requestedPage, view.pages.length - 1)), visible =
      view.pages[number], nodes = [];
    for (var key of visible.node_ids) nodes.push([key, await record("node", key)]);
    var path = await pathTo(id);
    if (ticket !== generation) return;
    current = id; currentRecord = parent; currentView = view; page = number; visibleNodes = nodes;
    say("scope", parent.navigation.label + " · " + id); clear(el("breadcrumbs"));
    path.forEach(function (item) { el("breadcrumbs").appendChild(button(item.label, function () {
      return navigate(item.id, 0); }, item.id)); });
    say("page-label", "第 " + (page + 1) + " / " + view.pages.length + " 页");
    el("back").disabled = parent.navigation.parent_id === null;
    el("previous").disabled = page === 0; el("next").disabled = page + 1 === view.pages.length;
    await drawGraph();
    if (ticket !== generation) return;
    await inspect("node", id, false);
    say("status", "M3 B 已加载 · 只读 · semantic_coverage=" + index.summary.semantic_coverage);
  }
  async function navigate(id, requestedPage, selectedItem) {
    remember(); var position = historyPosition;
    // Reserve a history slot before rendering so intermediate selection updates cannot overwrite
    // the previous entry.
    history = history.slice(0, position + 1); history.push(null); historyPosition++;
    zoom = 1; el("status-filter").value = "all"; el("edge-filter").value = "module";
    overviewMode = false; el("layer-filter").value = "all";
    el("overview-toggle").textContent = "概览";
    el("overview-toggle").setAttribute("aria-pressed", "false");
    await render(id, requestedPage); setZoom(1, 0, 0);
    if (selectedItem) await inspect(selectedItem.kind, selectedItem.id);
    remember(); historyButtons();
  }
  async function historyMove(delta) {
    if (historyPosition + delta < 0 || historyPosition + delta >= history.length) return;
    remember(); historyPosition += delta;
    var saved = history[historyPosition];
    el("status-filter").value = saved.filter; el("metric-select").value = saved.metric;
    el("edge-filter").value = saved.edge || "module";
    el("layer-filter").value = saved.layer || "all";
    overviewMode = !!saved.overview;
    el("overview-toggle").textContent = overviewMode ? "返回层级" : "概览";
    await render(saved.id, saved.page);
    if (saved.selection) await inspect(saved.selection.kind, saved.selection.id, false);
    setZoom(saved.zoom, saved.left, saved.top); remember(); historyButtons();
  }
  async function locateNode(id) {
    var value = await record("node", id), parent = value.navigation.parent_id;
    if (parent === null) return navigate(id, 0);
    var view = await record("view", parent);
    var number = view.pages.findIndex(function (item) { return item.node_ids.includes(id); });
    await navigate(parent, Math.max(0, number), {kind: "node", id: id});
    var p = view.pages[Math.max(0, number)].positions[id];
    if (p) { el("canvas").scrollLeft = Math.max(0, p.x * zoom - 40); el("canvas").scrollTop =
      Math.max(0, p.y * zoom - 40); remember(); }
  }
  async function treeItem(parent, id) {
    var value = await record("node", id), nav = value.navigation, item = element("li"), row =
      element("div", undefined, "tree-row");
    var nested = element("ul"), loaded = false; nested.hidden = true;
    var toggle = button("＋", async function () {
      if (!loaded) {
        await paged(nested, nav.children, function (list, key) { return treeItem(list, key); },
          "无子级", 50);
        loaded = true;
      }
      nested.hidden = !nested.hidden; toggle.textContent = nested.hidden ? "＋" : "−";
      toggle.setAttribute("aria-expanded", String(!nested.hidden));
    }, "展开 " + nav.label);
    toggle.disabled = !nav.children.length; toggle.setAttribute("aria-expanded", "false");
    var choose = button(nav.label, function () { return nav.children.length ? navigate(id, 0) :
      locateNode(id); }, id);
    choose.className = "tree-label"; row.appendChild(toggle); row.appendChild(choose);
    item.appendChild(row); item.appendChild(nested); parent.appendChild(item);
  }
  async function search() {
    var ticket = ++searchGeneration, query = el("search-query").value.trim().toLocaleLowerCase();
    var kind = el("search-kind").value, orphan = el("orphan-only").checked;
    var kinds = kind === "all" ? ["node", "tensor"] : [kind], matches = [];
    clear(el("search-results")); say("search-progress", "正在扫描分块索引…");
    for (var category of kinds) {
      for (var range of index.catalog["search_" + category]) {
        var values = await jsonBlock(range.block);
        if (ticket !== searchGeneration) return;
        Object.keys(values).forEach(function (id) {
          var value = values[id], haystack = id + "\n" + (value.label || "") + "\n" +
            (value.operator || "");
          if (haystack.toLocaleLowerCase().includes(query) && (!orphan || category === "storage"
            && value.orphan)) {
            matches.push({kind: category, value: value});
          }
        });
        await new Promise(function (resolve) { setTimeout(resolve, 0); });
      }
    }
    if (ticket !== searchGeneration) return;
    say("search-progress", "匹配 " + matches.length + " 项；分页显示，无截断。");
    await paged(el("search-results"), matches, async function (list, match) {
      var value = match.value, row = element("div", undefined, "entry");
      row.setAttribute("data-result-id", value.id); row.setAttribute("data-result-kind",
        match.kind);
      row.appendChild(button((value.label || value.id) + " · " + match.kind, async function () {
        if (match.kind === "node") return locateNode(value.id);
        if (match.kind === "tensor" && value.owner_id) {
          await locateNode(value.owner_id); return inspect("tensor", value.id);
        }
        return inspect(match.kind, value.id);
      }));
      if (value.support) badge(row, value.support, value.support);
      var owner = match.kind === "node" ? value.id : value.owner_id;
      var path = owner ? await pathTo(owner) : [];
      row.appendChild(element("p", path.length ? path.map(function (n) { return n.label + " [" +
        n.id + "]"; }).join(" → ") :
        (value.orphan ? "无 Tensor 引用；模块归属未在契约中表达" : "报告级记录 / 外部边界"),
          "muted"));
      row.appendChild(element("p", value.id, "muted")); list.appendChild(row);
    }, "无匹配项");
  }
  async function reportInfo() {
    ++detailGeneration; selected = null; selection = null; el("descend").disabled = true;
    say("detail-title", "报告、来源与导出清单"); clear(el("detail-content")); openDetails(true);
    var parent = el("detail-content");
    fields(parent, [["输入 SHA-256", bootstrap.input_sha256], ["契约",
      index.summary.schema_version],
      ["导出器", bootstrap.export_version], ["展示格式", index.view_version],
      ["公式", index.summary.analysis && index.summary.analysis.formula_version],
      ["说明",
        "含 HTML 哈希的完整清单见随附 export_manifest.json；这里展示内嵌来源及数值文件摘要。"]]);
    parent.appendChild(element("pre", JSON.stringify(bootstrap.downloads, null, 2)));
    parent.appendChild(element("pre", JSON.stringify(index.summary.snapshot, null, 2)));
    await evidenceList(block(parent, "场景假设"), index.summary.scenario.evidence);
  }
  function panelWidth(name) {
    var raw = getComputedStyle(el("workspace")).getPropertyValue("--" + name + "-width");
    var value = parseFloat(raw);
    return Number.isFinite(value) ? value : (name === "nav" ? 240 : 380);
  }
  function updateSplitterAria() {
    var nav = Math.round(panelWidth("nav")), detail = Math.round(panelWidth("detail"));
    var left = el("split-left"), right = el("split-right");
    left.setAttribute("aria-valuenow", String(nav));
    left.setAttribute("aria-valuemin", "180");
    left.setAttribute("aria-valuemax", "420");
    right.setAttribute("aria-valuenow", String(detail));
    right.setAttribute("aria-valuemin", "280");
    right.setAttribute("aria-valuemax", "640");
  }
  function setPanelWidth(kind, value) {
    var ws = el("workspace"), rect = ws.getBoundingClientRect();
    var nav = panelWidth("nav"), detail = panelWidth("detail"), minCenter = 320;
    if (kind === "left") {
      nav = Math.max(180, Math.min(420, Math.min(value, rect.width - detail - minCenter)));
    } else {
      detail = Math.max(280, Math.min(640, Math.min(value, rect.width - nav - minCenter)));
    }
    ws.style.setProperty("--nav-width", Math.round(nav) + "px");
    ws.style.setProperty("--detail-width", Math.round(detail) + "px");
    updateSplitterAria();
  }
  function savePanelWidths() {
    try {
      localStorage.setItem("m2h-ui-widths", JSON.stringify({
        nav: Math.round(panelWidth("nav")), detail: Math.round(panelWidth("detail"))
      }));
    } catch (_) { /* file:// may disable storage; resizing still works. */ }
  }
  function restorePanelWidths() {
    try {
      var saved = JSON.parse(localStorage.getItem("m2h-ui-widths") || "null");
      if (saved && typeof saved === "object") {
        if (typeof saved.nav === "number") setPanelWidth("left", saved.nav);
        if (typeof saved.detail === "number") setPanelWidth("right", saved.detail);
      }
    } catch (_) { /* ignore unavailable or malformed storage */ }
    updateSplitterAria();
  }
  function startSplit(kind, event) {
    event.preventDefault();
    splitterState = {kind: kind, startX: event.clientX, nav: panelWidth("nav"),
      detail: panelWidth("detail")};
    var handle = event.currentTarget;
    handle.setPointerCapture(event.pointerId);
    handle.classList.add("dragging");
  }
  function moveSplit(event) {
    if (!splitterState) return;
    var delta = event.clientX - splitterState.startX;
    if (splitterState.kind === "left") {
      setPanelWidth("left", splitterState.nav + delta);
    } else {
      setPanelWidth("right", splitterState.detail - delta);
    }
  }
  function endSplit() {
    if (!splitterState) return;
    splitterState = null;
    el("split-left").classList.remove("dragging");
    el("split-right").classList.remove("dragging");
    savePanelWidths();
  }
  function resetPanelWidths() {
    setPanelWidth("left", 240);
    setPanelWidth("right", 380);
    savePanelWidths();
  }
  function toggleAllDetails() {
    var details = el("detail-content").querySelectorAll("details.detail-section");
    var anyClosed = Array.prototype.some.call(details, function (item) { return !item.open; });
    details.forEach(function (item) { item.open = anyClosed; });
    el("toggle-details").textContent = anyClosed ? "全部折叠" : "全部展开";
  }
  function setFocusMode(on) {
    var active = !!on;
    document.body.classList.toggle("focus-mode", active);
    var button = el("focus-mode");
    button.textContent = active ? "退出专注" : "专注图";
    button.setAttribute("aria-pressed", String(active));
    if (active) { closeDetails(); setTimeout(fitGraph, 0); }
  }
  async function initializeUI() {
    var summary = index.summary, scenario = summary.scenario;
    say("summary", JSON.stringify(summary, null, 2));
    say("report-status", (summary.purpose === "synthetic_contract_test" ?
      "合成测试，不是 KIMI 模型结果 · "
      : "") +
      (summary.analysis === null ? "尚无资源分析" : summary.analysis.completeness === "partial" ?
        "部分分析" : "已报告指标完整") +
      " · 语义覆盖：" + summary.semantic_coverage + " · 图形待人工验收");
    say("scenario-summary", (summary.snapshot ? summary.snapshot.repository + " @ " +
      summary.snapshot.commit : "合成夹具，无模型快照") +
      " · " + scenario.phase + " · S=" + scenario.history_tokens + " · B=" + scenario.batch_size +
      " · 当前 token=" + scenario.current_tokens + " · 目标=" + scenario.target_tokens_per_second +
      " Token/s（单请求） · 输出=" + scenario.output_boundary + " · plan=" +
        scenario.analysis_plan);
    var tree = element("ul"); el("tree").appendChild(tree); await treeItem(tree, index.root_id);
    index.layers.forEach(function (layer) {
      var option = element("option", "层 " + layer.indices.join(", ") + " · " + layer.label);
        option.value = layer.id;
      el("layer-jump").appendChild(option);
    });
    el("layer-jump").addEventListener("change", function () { if (this.value) run(function () {
      return navigate(el("layer-jump").value, 0); }); });
    var typeSeen = {};
    index.layers.forEach(function (layer) {
      var type = layerType(layer.label);
      if (typeSeen[type]) return;
      typeSeen[type] = true;
      var option = element("option", type); option.value = layer.id;
      el("layer-type").appendChild(option);
    });
    el("layer-type").addEventListener("change", function () {
      var id = this.value;
      if (id) run(function () { return navigate(id, 0); });
    });
    ["KDA + dense", "KDA + MoE", "MLA + MoE", "其他模块"].forEach(function (type) {
      var option = element("option", type); option.value = type;
      el("layer-filter").appendChild(option);
    });
    el("layer-filter").addEventListener("change", function () {
      overviewMode = false; el("overview-toggle").textContent = "概览";
      el("overview-toggle").setAttribute("aria-pressed", "false");
      run(drawGraph);
    });
    el("overview-toggle").addEventListener("click", function () {
      overviewMode = !overviewMode;
      this.textContent = overviewMode ? "返回层级" : "概览";
      this.setAttribute("aria-pressed", String(overviewMode));
      if (!overviewMode) el("layer-filter").value = "all";
      run(drawGraph);
    });
    el("search-form").addEventListener("submit", function (event) { event.preventDefault();
      run(search); });
    el("orphan-only").addEventListener("change", function () {
      if (this.checked) el("search-kind").value = "storage";
    });
    el("search-kind").addEventListener("change", function () {
      if (this.value !== "storage") el("orphan-only").checked = false;
    });
    el("history-back").addEventListener("click", function () { run(function () {
        return historyMove(-1); }); });
    el("history-forward").addEventListener("click", function () { run(function () {
        return historyMove(1); }); });
    el("back").addEventListener("click", function () { run(function () {
        return navigate(currentRecord.navigation.parent_id, 0); }); });
    el("previous").addEventListener("click", function () { run(function () {
        return navigate(current, page - 1); }); });
    el("next").addEventListener("click", function () { run(function () { return navigate(current,
      page + 1); }); });
    el("descend").addEventListener("click", function () { run(function () {
        return navigate(selected, 0); }); });
    el("inspect").addEventListener("click", function () { run(function () {
        return inspect(el("record-kind").value, el("record-id").value); }); });
    el("status-filter").addEventListener("change", function () { run(drawGraph); });
    el("reset-filter").addEventListener("click", function () { el("status-filter").value = "all";
      run(drawGraph); });
    el("metric-select").addEventListener("change", function () { run(drawGraph); });
    el("edge-filter").addEventListener("change", function () { run(drawGraph); });
    el("zoom-in").addEventListener("click", function () { zoomBy(1.25); });
    el("zoom-out").addEventListener("click", function () { zoomBy(0.8); });
    el("zoom-reset").addEventListener("click", function () { setZoom(1); });
    el("fit").addEventListener("click", fitGraph);
    el("show-details").addEventListener("click", function () { openDetails(true); });
    el("toggle-details").addEventListener("click", toggleAllDetails);
    el("close-details").addEventListener("click", closeDetails);
    [["split-left", "left"], ["split-right", "right"]].forEach(function (pair) {
      var handle = el(pair[0]), kind = pair[1];
      handle.addEventListener("pointerdown", function (event) { startSplit(kind, event); });
      handle.addEventListener("pointermove", moveSplit);
      handle.addEventListener("pointerup", endSplit);
      handle.addEventListener("pointercancel", endSplit);
      handle.addEventListener("dblclick", resetPanelWidths);
      handle.addEventListener("keydown", function (event) {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        var delta = event.key === "ArrowLeft" ? -10 : 10;
        if (kind === "left") setPanelWidth("left", panelWidth("nav") + delta);
        else setPanelWidth("right", panelWidth("detail") - delta);
        savePanelWidths();
      });
    });
    restorePanelWidths();
    el("focus-mode").addEventListener("click", function () {
      setFocusMode(!document.body.classList.contains("focus-mode"));
    });
    document.addEventListener("keydown", function (event) {
      var target = event.target;
      if (target && target.closest && target.closest("input, select, textarea")) return;
      if (event.key === "Escape") {
        if (document.body.classList.contains("focus-mode")) setFocusMode(false);
        else closeDetails();
      } else if (event.key === "+" || event.key === "=") {
        event.preventDefault(); zoomBy(1.25);
      } else if (event.key === "-") {
        event.preventDefault(); zoomBy(0.8);
      } else if (event.key === "0") {
        event.preventDefault(); fitGraph();
      }
    });
    el("report-info").addEventListener("click", function () { run(reportInfo); });
    el("download-html").addEventListener("click", function () { run(downloadHTML); });
    [["download-json", "analysis.json"], ["download-csv", "nodes.csv"]].forEach(function (pair) {
      el(pair[0]).addEventListener("click", function () { run(function () {
        return download(pair[1]); }); });
    });
    var canvas = el("canvas"), drag = null;
    canvas.addEventListener("pointerdown", function (event) {
      if (event.button !== 0 ||
        event.target.closest("g[data-node-id], g[data-overview-type], path.edge")) return;
      drag = {x: event.clientX, y: event.clientY, left: canvas.scrollLeft, top: canvas.scrollTop};
      canvas.setPointerCapture(event.pointerId); canvas.classList.add("dragging");
    });
    canvas.addEventListener("pointermove", function (event) {
      if (!drag) return;
      canvas.scrollLeft = drag.left + drag.x - event.clientX; canvas.scrollTop = drag.top +
        drag.y - event.clientY;
    });
    function endDrag() { drag = null; canvas.classList.remove("dragging"); remember(); }
    canvas.addEventListener("pointerup", endDrag); canvas.addEventListener("pointercancel",
      endDrag);
    canvas.addEventListener("scroll", remember);
    canvas.addEventListener("wheel", function (event) {
      if (event.ctrlKey) { event.preventDefault(); zoomBy(event.deltaY > 0 ? 0.8 : 1.25); }
    }, {passive: false});
    ["search-submit", "zoom-in", "zoom-out", "fit", "zoom-reset", "focus-mode",
      "overview-toggle", "toggle-details", "show-details", "report-info", "download-json",
      "download-csv", "download-html", "inspect"].forEach(
      function (id) { el(id).disabled = false; });
    await renderSummaryCards();
    await navigate(index.root_id, 0);
    if (window.matchMedia("(max-width: 1180px)").matches) closeDetails();
  }
"""
