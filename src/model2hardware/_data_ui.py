"""D07 purpose badges and a read-only, offline Tensor explorer."""

DATA_HTML = """
<dialog id="data-guide" aria-labelledby="data-title">
<div class="dg-head"><h2 id="data-title"></h2><button id="dg-close" autofocus>关闭</button></div>
<div class="dg-body">
<p>点选一个例子，看它从哪里来、交给谁、什么时候还会用到。列表按用途组织。</p>
<div class="dg-grid">
<div id="dg-menu" role="group" aria-label="数据示例"></div>
<section><div aria-live="polite">
<div id="dg-tag"></div><h3 id="dg-name"></h3>
<p id="dg-note"></p>
<div class="dg-flow"><div>来源<strong id="dg-from"></strong></div><b>→</b>
<div>张量 · 逻辑形状<strong id="dg-shape"></strong></div><b>→</b>
<div>去向<strong id="dg-to"></strong></div></div>
<p id="dg-count"></p>
<code id="dg-id"></code>
<p id="dg-role"></p><p id="dg-storage"></p>
</div>
<button id="dg-open">查看工程详情与全部关联 →</button>
</section></div>
<small>箭头表示逻辑用途。使用范围不能证明实际驻留时长、独立分配或硬件流量。</small>
</div></dialog>
"""

DATA_CSS = """
#learn-data, #guide-data, #dg-open { background:#00695f; color:white; border-color:#00695f; }
#learn-data { margin-bottom:8px; }
.data-chip { display:inline-block; font:600 13px/1.5 sans-serif; margin:2px 5px 4px 0;
  padding:3px 9px; border-radius:8px; color:#15447c; background:#e0edff; }
.data-chip.weight,.data-chip.view { background:#ebe6ff; color:#52328b; }
.data-chip.block { background:#fae3f0; color:#892c5a; }
.data-chip.conv,.data-chip.recurrent,.data-chip.kv { background:#d0f3ea; color:#00574c; }
.data-chip.index { background:#fff0c8; color:#784900; }
.data-chip.work { background:#e8edf2; color:#384b60; }
.data-chip.output,.data-chip.scores { background:#ffe2d6; color:#873418; }
#data-guide { border:0; border-radius:16px; padding:0; background:#f3f7fb; color:#15334b;
  width:min(1020px,96vw); max-height:93vh; overflow:auto; font-size:16px; line-height:1.55;
  overflow-wrap:anywhere; }
#data-guide::backdrop { background:#102c40aa; }
#data-guide .dg-head { background:#12374b; color:white; padding:12px 18px; position:sticky;
  top:0; display:flex; align-items:center; justify-content:space-between; z-index:1; }
#data-guide h2,#data-guide h3 { font-size:20px; margin:0; }
#data-guide .dg-body { padding:0 18px 16px; }
#data-guide .dg-grid { display:grid; grid-template-columns:26% minmax(0,1fr); gap:14px;
  margin-bottom:10px; align-items:start; }
#dg-menu { display:grid; gap:4px; max-height:54vh; overflow:auto; padding:3px; }
#dg-menu button { font-size:15px; text-align:left; white-space:normal; padding:7px 10px; }
#dg-menu [aria-pressed=true] { background:#00695f; color:white; border-color:#00695f; }
#data-guide section { min-width:0; background:white; border:1px solid #ccdae5;
  border-radius:12px; padding:16px; }
#data-guide .dg-flow { display:grid; grid-template-columns:1fr auto 1.15fr auto 1fr;
  align-items:center; text-align:center; gap:7px; color:#22507d; font-size:14px; }
#data-guide .dg-flow div { padding:12px 6px; background:#e9f2fc; border-radius:10px; }
#data-guide .dg-flow div:nth-child(3) { color:#065952; background:#d7f3eb; }
#data-guide strong { display:block; font-size:16px; }
#dg-count, #dg-role, #dg-storage, #dg-id, #data-guide small { color:#425c70; font-size:14px; }
#dg-id { display:block; background:#eff3f7; padding:7px; }
@media(max-width:700px) {
  #data-guide .dg-grid, #data-guide .dg-flow { grid-template-columns:minmax(0,1fr); gap:5px; }
  #dg-menu { grid-template-columns:1fr 1fr; max-height:24vh; }
  #dg-menu button { padding:5px; font-size:14px; }
  #data-guide .dg-flow b { transform:rotate(90deg); justify-self:center; }
  #data-guide .dg-body,#data-guide section { padding:0 10px 10px; }
  #data-guide .dg-flow div { padding:5px; }
}
"""

DATA_SCRIPT = r"""
  function dataBadge(parent, id, explain) {
    var data = lessonData && lessonData.data;
    if (!data) return;
    var key = data.tags[id], info = data.legend[key];
    if (!info) return;
    parent.appendChild(element("span", info[0], "data-chip " + key));
    if (explain) parent.appendChild(element("p", info[1] + " · " + info[2], "op-note"));
  }

  function setupDataGuide(data, mode) {
    var dialog = el("data-guide"), menu = el("dg-menu");
    el("dg-close").onclick = function () { dialog.close(); };
    async function open(layer) {
      var examples = layer ? data.layers[layer] : data.overview;
      var index = el("guide-select").selectedIndex;
      say("data-title", layer ? "第 " + (index+1) + " 层 · 数据去向" :
        "一次 Decode 用到哪些数据？");
      clear(menu);
      async function choose(i) {
        var label = examples[i][0], id = examples[i][1], key = data.tags[id];
        var t = await record("tensor", id), storage = await record("storage", t.storage_id);
        async function name(nodeId) {
          return (await record("node", nodeId)).node.label;
        }
        var source = t.producer ? await name(t.producer) : t.role === "weight" ?
          "模型参数" : t.role === "state_input" ? "本步开始时的状态" : "外部输入";
        var target = t.consumers.find(function (k) {
          return layer && k.startsWith(layer + ".");
        }) || t.consumers[0];
        var dest = target ? await name(target) : t.role === "state_output" ?
          "留给下一步" : t.role === "output" ? "返回生成结果" : "未列出消费者";
        Array.from(menu.children).forEach(function (b,j) {
          b.setAttribute("aria-pressed", String(i === j));
        });
        clear(el("dg-tag")); dataBadge(el("dg-tag"), id, false);
        say("dg-name", label + " · " + data.legend[key][1]);
        say("dg-note", data.legend[key][2]);
        say("dg-from", source); say("dg-shape", prettyKnown(t.shape)); say("dg-to", dest);
        say("dg-count", t.consumers.length > 1 ? "共 " + t.consumers.length +
          " 个直接消费者，上图仅展示其中一个。" : "范围为当前单步计算图。");
        say("dg-id", id);
        say("dg-role", "张量角色 " + t.role + "　·　存储类别 " + storage.storage.category);
        say("dg-storage", "存储形状 " + prettyKnown(t.stored_shape) +
          "　·　存储类型 " + prettyKnown(t.storage_dtype));
        el("dg-open").onclick = function () {
          dialog.close();
          run(async function () {
            mode(false); el("mode-learn").focus(); await inspect("tensor", id);
            el("detail-content").scrollTop = 0;
          });
        };
      }
      examples.forEach(function (pair,i) {
        menu.appendChild(button(pair[0], function () { return choose(i); }));
      });
      await choose(0);
      dialog.showModal(); dialog.scrollTop = 0; menu.scrollTop = 0;
    }
    el("learn-data").hidden = !data.overview.length;
    el("learn-data").onclick = function () { run(function () { return open(null); }); };
    el("guide-data").onclick = function () {
      var layer = el("guide-select").value;
      run(function () { return open(layer); });
    };
  }
"""
