"""Offline D09 comparison of verified, discrete history samples."""

HISTORY_HTML = """
<dialog id="history-view" aria-labelledby="hc-title">
<div class="hc-head"><h2 id="hc-title">上文变长，哪些开销会变化？</h2>
<button id="hc-close" autofocus>关闭</button></div>
<div class="hc-body">
<p id="hc-context"></p>
<div id="hc-tabs" role="group" aria-label="选择对比指标"></div>
<p id="hc-explain"></p>
<div class="hc-tools"><label><input type="checkbox" id="hc-all"> 显示 5758 至 5761</label>
<button id="hc-save">下载对比 JSON</button></div>
<div id="hc-chart" aria-live="polite"></div>
<p class="hc-tip" id="hc-limit"></p>
<div class="hc-tools"><label>查看样本依据　<select id="hc-select"></select></label>
<small>只切换对比样本。工程图始终为 4096 基准。</small></div>
<details id="hc-details"><summary>查看数值状态、未知原因和来源</summary>
<div id="hc-evidence"></div></details>
<small>历史长度不含当前位置。0 是零历史的单步分析边界，不能据此判定实际首步为 Decode。
条形共用零起点与刻度，仅比较已核验样本，不推算其他长度。</small>
</div></dialog>
"""

HISTORY_CSS = """
#learn-history { border:1px solid #00746b; color:#00695f; font-weight:600; margin-bottom:8px; }
#history-view { width:min(1000px,96vw); max-height:93vh; padding:0; border-radius:16px;
  border:none; background:#f3f7fb; font-size:16px; line-height:1.55; color:#143448;
  overflow:auto; overflow-wrap:anywhere; }
#history-view::backdrop { background:#102c40aa; }
#history-view .hc-head, #history-view .hc-tools, #hc-tabs {
  display:flex; gap:8px; align-items:center; flex-wrap:wrap; justify-content:space-between; }
#history-view .hc-head { padding:12px 18px; position:sticky; top:0; z-index:1;
  color:white; background:#12374b; flex-wrap:nowrap; }
#history-view h2 { margin:0; font-size:21px; }
#history-view .hc-body { padding:0 18px 16px; }
#history-view p { margin:12px 0; }
#history-view small { font-size:14px; color:#425b70; }
#history-view #hc-tabs { justify-content:flex-start; }
#hc-tabs [aria-pressed=true] { color:white; background:#00695f; border-color:#00695f; }
#history-view :focus-visible { outline:3px solid #bc5d0a; outline-offset:2px; }
#history-view .hc-tip { background:#fff1d7; border-radius:8px; padding:9px; color:#714509; }
#hc-chart { margin-top:12px; background:white; border:1px solid #ccdce6; border-radius:12px; }
#history-view table { width:100%; table-layout:fixed; border-collapse:collapse; }
#history-view th,#history-view td { text-align:left; padding:9px 12px; white-space:normal;
  border-bottom:1px solid #e0e8ed; font-variant-numeric:tabular-nums; }
#history-view th:first-child { width:17%; }
#history-view thead th { color:#244659; font-size:15px; }
#history-view .hc-active { background:#e9f4fc; }
#history-view .hc-bar { height:9px; border-radius:4px; background:#e4ecf1; margin-top:5px; }
#history-view .hc-bar div { height:100%; border-radius:4px; background:#007968; }
#history-view td:last-child .hc-bar div { background:#6156b4; }
#history-view td:nth-child(3):not(:last-child) .hc-bar div { background:#2072aa; }
#hc-details { padding:10px; border-radius:8px; background:white; margin:10px 0; }
#hc-details summary { cursor:pointer; color:#00695f; font-weight:bold; }
#hc-evidence code { display:block; font-size:13px; color:#435c6c; }
@media(max-width:680px){
  #history-view .hc-body { padding:0 10px 12px; }
  #history-view .hc-head { padding:10px; }
  #history-view h2 { font-size:18px; }
  #history-view th, #history-view td, #history-view thead th { padding:7px 3px; font-size:12px; }
  #history-view td { letter-spacing:-.3px; }
  #history-view th:first-child { width:16%; }
}
"""

HISTORY_SCRIPT = r"""
  function setupHistory(raw) {
    if (!raw) return;
    var data = JSON.parse(raw), points = data.points, current = "flops";
    var dialog = el("history-view"), select = el("hc-select");
    var names = {KDA:"第 2 层 KDA", MLA:"第 4 层 MLA", conv:"KDA 短卷积",
      recurrent:"KDA 递推", kv:"MLA 压缩 KV"};
    var tabs = {
      flops:["计算量", "FLOPs / 步",
        "KDA 每步更新固定大小的状态。MLA 要对更多有效位置打分并汇总内容，浮点运算量随之增加。"],
      state:["状态容量", "B",
        "KDA 的两种状态大小保持不变。MLA 每增加一个位置，就在压缩 KV 缓存中多保留一条记录。"],
      logical_read:["逻辑读", "B / 步",
        "MLA 会读取更多历史记录。模块小计还包含权重等读取，所以缓存增幅与模块读取增幅不同。"],
      logical_write:["逻辑写", "B / 步",
        "这里的两组写入小计各自保持不变。MLA 只需追加当前位置的记录，无需每步重写全部历史。"]
    };
    function keys() { return current === "state" ? ["conv","recurrent","kv"] : ["KDA","MLA"]; }
    function metric(point,key) {
      return current === "state" ? point.state[key] : point[key][current];
    }
    function amount(m) { return m.status === "known" ? m.value : m.known_subtotal; }
    function evidence() {
      var point = points[select.selectedIndex], box = el("hc-evidence");
      clear(box);
      say("hc-context", "单请求 · 每步 1 个 Token · 目标 " + data.target + " Token/s · " +
        (data.plan.endsWith("materialized_v20") ? "门控单独物化" : "门控融合") +
        " · 两个代表层，非全模型合计");
      box.appendChild(element("code", data.plan + " · " + data.formula + " · " +
        data.completeness + " · " + data.coverage));
      box.appendChild(element("code", "历史 " + point.history + " · 原始 JSON SHA-256 " +
        point.sha256));
      keys().forEach(function (key) {
        var m = metric(point,key);
        box.appendChild(element("p", names[key] + " · " + m.status + " · " + metricText(m)));
        box.appendChild(element("code", (data.nodes[key] || data.states[key]) + " · " +
          m.formula_ref));
      });
    }
    function render() {
      var state = current === "state", info = tabs[current], all = el("hc-all").checked;
      var cols = keys();
      Array.from(el("hc-tabs").children).forEach(function (b) {
        b.setAttribute("aria-pressed", String(b.dataset.metric === current));
      });
      say("hc-explain", info[2]);
      say("hc-limit", current === "flops" ?
        "只比较注意力模块的浮点运算次数。特殊操作另计，不能直接换算执行时间。" :
        "总量未知，表中仅列已知小计。" + (state ?
          "按本步更新后的有效状态分别展示，不含权重、池内余量和分配开销。" :
          "逻辑访问不等于 HBM 实际流量，也不能直接确定硬件带宽。"));
      var table = element("table"), head = table.createTHead().insertRow();
      var body = table.createTBody(), chart = el("hc-chart");
      head.appendChild(element("th","历史 Token"));
      cols.forEach(function (k) {
        var th = element("th",names[k]); th.appendChild(element("br"));
        th.appendChild(element("small",(current === "flops" ? "" : "已知小计 · ") + info[1]));
        head.appendChild(th);
      });
      // Scaling only changes bar geometry. Every label comes from a pinned metric.
      var peak = Math.max.apply(null,points.flatMap(function (p) {
        return cols.map(function (k) { return amount(metric(p,k)); });
      }));
      Array.from(select.options).forEach(function (o) {
        o.hidden = !all && !["0","4096","8192"].includes(o.value);
        o.disabled = o.hidden;
      });
      if (select.selectedOptions[0].hidden) select.value = "4096";
      var selectedPoint = select.value;
      points.forEach(function (point,i) {
        if (select.options[i].hidden) return;
        var row = body.insertRow(), label = String(point.history);
        if (label === selectedPoint) row.className = "hc-active";
        row.appendChild(element("th",label));
        cols.forEach(function (k) {
          var value = amount(metric(point,k)), td = row.insertCell();
          td.appendChild(element("span",value.toLocaleString("en-US")));
          var bar = element("div",undefined,"hc-bar"), fill = element("div");
          bar.setAttribute("aria-hidden","true");
          fill.style.width = (peak ? value/peak*100 : 0) + "%";
          bar.appendChild(fill); td.appendChild(bar);
        });
      });
      chart.replaceChildren(table); evidence();
    }
    points.forEach(function (p) {
      var option = element("option",String(p.history)); option.value = String(p.history);
      select.appendChild(option);
    });
    select.value = "4096";
    Object.keys(tabs).forEach(function (key) {
      var tab = button(tabs[key][0],function () { current = key; render(); });
      tab.dataset.metric = key; el("hc-tabs").appendChild(tab);
    });
    select.onchange = function () { render(); el("hc-details").open = true; };
    el("hc-all").onchange = render;
    el("hc-close").onclick = function () { dialog.close(); };
    el("hc-save").onclick = function () { saveBlob([raw],"history.json"); };
    el("learn-history").hidden = false;
    el("learn-history").onclick = function () { render(); dialog.showModal(); dialog.scrollTop=0; };
  }
"""
