"""Offline Kimi 3 layer sequence and shared explanations for the learning view."""

LAYER_CSS = """
#learn-layers { margin-top: 12px; font-weight: 650; color: #00695f; border-color: #008576; }
#guide-grid { display: grid; grid-template-columns: 1.1fr 1fr; gap: 18px; align-items: start; }
#guide-types { display: flex; gap: 8px; flex-wrap: wrap; margin: 14px 0; }
#guide-types button { font-size: 14px; text-align: left; padding: 9px 12px; }
#guide .kind-A { background: #fff0cb; color: #744813; border-color: #e7ca89; }
#guide .kind-B { background: #dcf5ed; color: #07544f; border-color: #a6d6c8; }
#guide .kind-C { background: #e7e8ff; color: #3c4186; border-color: #c2c6ef; }
#guide-types [aria-pressed=true] { box-shadow: inset 0 -3px currentColor; }
#guide .layer-row { display: grid; grid-template-columns: repeat(4,minmax(0,1fr)); gap: 6px;
  margin: 6px 0; }
#guide .tile { padding: 6px 1px; font: 600 15px/26px monospace; }
#guide .tile[aria-pressed=true] { background: #14364b; color: white; border-color: #14364b; }
#guide-middle { max-height: 302px; overflow-y: auto; padding: 0 5px; margin: 4px -5px; }
#guide #guide-repeat { border: 1px dashed #91a7bb; border-radius: 10px; padding: 10px;
  margin: 8px 0; }
#guide #guide-repeat summary { padding: 2px 0; }
#guide .route { font-weight: 600; color: #395668; font-size: 14px; }
#guide article h4 { margin: 12px 0 2px; font-size: 15px; color: #00695f; }
#guide #guide-block { background: #fff1d5; color: #754510; border-radius: 8px; padding: 9px; }
#guide .actions { margin-top: 10px; }
#guide-jump { color: white; background: #00746b; }
#guide .actions button { font-size: 14px; }
@media (max-width: 940px) {
  #guide-grid { grid-template-columns: 1fr; gap: 12px; }
  #guide-types { gap: 5px; }
  #guide-types button { padding: 6px; font-size: 13px; }
  #guide-middle { max-height: 200px; }
}
"""

LAYER_HTML = """
<div id="guide" hidden>
<button id="guide-back">← 返回生成流程</button>
<h2 id="guide-title" tabindex="-1">93 层都做同样的事吗？</h2>
<p>按层号依次计算。每层先用注意力结合历史，再用前馈网络加工特征。
选一个类型看代表层，或点下方的具体层号。</p>
<div id="guide-types" role="group" aria-label="三种典型层"></div>
<div id="guide-grid">
<section aria-label="93 层执行顺序">
<div class="kicker">从左到右，逐行向下</div>
<div class="route">词嵌入 ↓ 第 1 至 4 层</div>
<div id="guide-start"></div>
<details id="guide-repeat"><summary>第 5 至 92 层 · B → B → B → C　× 22 组
<span id="guide-range"></span></summary>
<div id="guide-middle"></div></details>
<div id="guide-end"></div>
<div class="route">↓ 最终特征汇聚与归一化</div>
<p><small>字母表示类型，数字表示自然层号。◆ 表示保存跨层块。
同类型层复用讲解，每一层仍有独立的权重和状态。</small></p>
<label for="guide-select">跳转到层 </label><select id="guide-select"></select>
</section>
<article id="guide-detail">
<div aria-live="polite" aria-atomic="true">
<div class="kicker" id="guide-number"></div>
<h3 id="guide-name"></h3>
<p id="guide-block" hidden></p>
<h4 id="guide-attention"></h4><p id="guide-att-text"></p>
<h4 id="guide-ffn"></h4><p id="guide-ffn-text"></p>
<p class="tip" id="guide-note"></p>
</div>
<div id="guide-topics"></div>
<div class="actions"><button id="guide-prev">← 上一层</button>
<button id="guide-next">下一层 →</button>
<button id="guide-play" hidden>播放本层</button>
<button id="guide-sequence" hidden>从本层往后播放</button>
<button id="guide-data">看本层数据</button>
<button id="guide-q" hidden>看 Q 投影怎么算</button>
<button id="guide-jump">在工程图中查看</button></div>
<details><summary>同一类层为什么还要重复计算？</summary>
<p>结构相同，权重各自学习。前一层的输出会参与下一层计算；折叠只改变展示，
每组的四层仍然按顺序执行。第 92 和 93 层连续使用 MLA。</p></details>
<details><summary>为什么要保存跨层块？</summary>
<p>为了让后续 AttnRes 能再次取用前面层块的特征，每隔 12 层保存一次当前累积特征。
这些特征用于同一个生成步，和为下一个 Token 保留的注意力状态不同。</p></details>
</article></div></div>
"""

LAYER_SCRIPT = r"""
  function initLayerGuide(guide, select, jump) {
    var rows = guide.layers, types = guide.types, currentIndex = 0, tiles = [], tabs = [];
    var labels = {A: "KDA + Dense", B: "KDA + MoE", C: "MLA + MoE"};
    var menu = el("guide-select"), repeat = el("guide-repeat"), middle = el("guide-middle");
    function choose(i, reveal) {
      currentIndex = i;
      var row = rows[i], kind = row.kind, info = types[kind];
      menu.value = row.id;
      moduleGuide(row.id, i+1, jump);
      el("guide-play").hidden = !lessonData.playback[row.id];
      el("guide-data").hidden = !lessonData.data.layers[row.id].length;
      var projection = row.id + ".attention.q_proj";
      el("guide-q").hidden = !lessonData.projections[projection];
      el("guide-q").onclick = function () {
        run(function () { return openProjection(projection, jump); });
      };
      select(row.id);
      tiles.forEach(function (tile, n) { tile.setAttribute("aria-pressed", String(n === i)); });
      tabs.forEach(function (tab) {
        tab.setAttribute("aria-pressed", String(tab.dataset.kind === kind));
      });
      say("guide-range", i >= 4 && i < 92 ? " · 已选第 " + (i+1) + " 层" : "");
      if (i >= 4 && i < 92) {
        repeat.open = true;
        var box = tiles[i].getBoundingClientRect(), region = middle.getBoundingClientRect();
        if (box.top < region.top || box.bottom > region.bottom) {
          middle.scrollTop += (box.top + box.bottom - region.top - region.bottom) / 2;
        }
      }
      say("guide-number", "第 " + (i+1) + " 层 / 93　·　源码 Layer " + i);
      say("guide-name", kind + " 型　" + labels[kind]);
      el("guide-block").hidden = !row.block;
      say("guide-block", row.block ? "◆ 保存跨层块，供后面的层汇聚特征。" : "");
      say("guide-attention", "① " + (kind === "C" ? "MLA" : "KDA") + " · 如何利用历史？");
      say("guide-att-text", info.attention);
      say("guide-ffn", "② " + (kind === "A" ? "Dense" : "MoE") + " · 如何加工特征？");
      say("guide-ffn-text", info.ffn);
      say("guide-note", i === 0 ? "首层还没有旧层块。只有这一层使用固定的 Dense 前馈网络。" :
        i === 92 ? "最后两层都使用 MLA。第 93 层之后汇聚最终特征，准备给词表打分。" :
        "下一层为第 " + (i+2) + " 层（" + labels[rows[i+1].kind] +
        "）。传给它的是当前 Token 的特征。");
      el("guide-prev").disabled = !i;
      el("guide-next").disabled = i === rows.length-1;
      if (reveal && window.matchMedia("(max-width: 940px)").matches) {
        el("guide-detail").scrollIntoView({block: "nearest"});
      }
    }
    ["A","B","C"].forEach(function (kind) {
      var first = rows.findIndex(function (row) { return row.kind === kind; });
      var count = rows.filter(function (row) { return row.kind === kind; }).length;
      var tab = button(kind + " · " + labels[kind] + "　× " + count,
        function () { choose(first, true); }, labels[kind] + "，查看第 " + (first+1) + " 层");
      tab.className = "kind-" + kind; tab.dataset.kind = kind;
      el("guide-types").appendChild(tab); tabs.push(tab);
    });
    var group;
    rows.forEach(function (row, i) {
      if (i % 4 === 0) {
        group = element("div", undefined, "layer-row");
        (i === 0 ? el("guide-start") : i === 92 ? el("guide-end") : middle).appendChild(group);
      }
      var name = "第 " + (i+1) + " 层 · Layer " + i;
      var tile = button(row.kind + (i+1) + (row.block ? " ◆" : ""),
        function () { choose(i, true); },
        name + "，" + labels[row.kind] + (row.block ? "，保存跨层块" : ""));
      tile.className = "tile kind-" + row.kind; tile.dataset.layer = row.id;
      tiles.push(tile); group.appendChild(tile);
      var option = element("option", name);
      option.value = row.id; menu.appendChild(option);
    });
    menu.onchange = function () { choose(menu.selectedIndex, true); };
    el("guide-prev").onclick = function () { if (currentIndex) choose(currentIndex-1, false); };
    el("guide-next").onclick = function () {
      if (currentIndex < rows.length-1) choose(currentIndex+1, false);
    };
    el("guide-jump").onclick = function () { jump(rows[currentIndex].id); };
    function display(open) {
      el("learn-home").hidden = open;
      el("guide").hidden = !open;
      el("learn").setAttribute("aria-labelledby", open ? "guide-title" : "learn-title");
    }
    el("guide-back").onclick = function () {
      display(false); el("learn-layers").focus();
    };
    return function (id, open) {
      var i = rows.findIndex(function (row) { return row.id === id; });
      if (i < 0) { display(false); return; }
      if (!open && el("guide").hidden) return;
      display(true);
      choose(i, false);
      if (open) {
        el("guide-title").focus({preventScroll:true});
        window.scrollTo(0,0);
      }
    };
  }
"""
