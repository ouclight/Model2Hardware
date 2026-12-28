"""Offline, explicitly controlled playback of verified semantic examples."""

PLAY_HTML = """
<dialog id="player" aria-labelledby="pl-title">
<div class="pl-head"><strong id="pl-title"></strong><button id="pl-close">关闭</button></div>
<div class="pl-body">
<div class="pl-controls">
<button id="pl-prev">上一步</button><button id="pl-toggle" autofocus>播放</button>
<button id="pl-next">下一步</button><button id="pl-reset">回到开头</button>
<label>每步停留 <select id="pl-speed"><option value="2">2 秒</option>
<option value="5" selected>5 秒</option><option value="10">10 秒</option></select></label>
<span id="pl-state" role="status"></span></div>
<label class="pl-line"><b id="pl-count"></b>
<input id="pl-seek" type="range" min="1" aria-label="选择教学步骤"></label>
<section aria-live="polite">
<h2 id="pl-heading"></h2><p id="pl-text"></p>
<label>示例算子 <select id="pl-op"></select></label>
<div class="pl-flow" id="pl-flow"></div>
</section>
<code id="pl-id"></code>
<button id="pl-jump">在工程图中查看此算子 →</button>
<p class="pl-note">动画只展示当前算子的直接输入和输出。每步选取代表算子，
分支可以切换查看。播放节奏与真实调度、执行时延无关。</p>
</div></dialog>
"""

PLAY_CSS = """
#learn-play, #guide-play, #module-play, #pl-toggle, #pl-jump {
  color:white; background:#00695f; border-color:#00695f; font-weight:600; }
#learn-play, #module-play { margin:0 6px 8px 0; }
#player { width:min(1000px,96vw); max-height:93vh; overflow:auto; padding:0; border:none;
  border-radius:16px; background:#f3f7fb; color:#16344b; font-size:16px; line-height:1.55;
  overflow-wrap:anywhere; }
#player::backdrop { background:#102c40aa; }
#player .pl-head { display:flex; justify-content:space-between; align-items:center;
  position:sticky; top:0; z-index:1; background:#12374b; color:white; padding:12px 18px; }
#player .pl-body { padding:14px 18px; }
#player .pl-controls, #player .pl-line { display:flex; align-items:center; gap:8px;
  flex-wrap:wrap; margin-bottom:10px; }
#player button:focus-visible, #player select:focus-visible, #pl-seek:focus-visible {
  outline:3px solid #bc5d0a; outline-offset:2px; }
#pl-seek { accent-color:#00766c; min-width:80px; flex:1; cursor:pointer; }
#pl-toggle { min-width:86px; }
#pl-state { color:#00695f; font-weight:bold; }
#player h2 { font-size:21px; margin:0; }
#player p { margin:6px 0 12px; }
#player section { background:white; border:1px solid #cbdce6; border-radius:12px;
  padding:16px; }
#pl-op { max-width:100%; }
#player .pl-flow { display:grid; grid-template-columns:1fr auto .92fr auto 1fr;
  gap:9px; align-items:center; text-align:center; margin-top:14px; color:#125854; }
#pl-flow > div { min-width:0; background:#eef4fb; border-radius:10px; color:#12374b;
  padding:12px 6px; box-shadow:inset 0 0 0 1px #d8e4ef; }
#pl-flow > div:nth-child(3) { background:#d9f4ed; color:#084f48; }
#pl-flow small, #pl-flow strong { display:block; }
#pl-flow small { font-size:14px; margin:5px; }
#pl-flow code { display:block; font-size:13px; }
#pl-flow .pl-tensor { padding:5px 0; }
#pl-id, #player .pl-note { display:block; color:#425c70; font-size:14px; margin:10px 0; }
@media(prefers-reduced-motion:no-preference) {
  @keyframes pl-trace { 0% { box-shadow:0 0 0 3px #008a79; } 100% { box-shadow:none; } }
  #pl-flow > div { animation:pl-trace .65s ease-out; }
  #pl-flow > div:nth-child(3) { animation-delay:.45s; }
  #pl-flow > div:last-child { animation-delay:.9s; }
}
@media(max-width:700px) {
  #player .pl-body, #player section { padding:10px; }
  #player .pl-controls { gap:5px; }
  #player button { padding:6px; font-size:14px; }
  #pl-toggle { min-width:68px; }
  #player .pl-flow { grid-template-columns:minmax(0,1fr); gap:3px; }
  #pl-flow > b { transform:rotate(90deg); justify-self:center; }
  #pl-flow > div { padding:6px; }
}
"""

PLAY_SCRIPT = r"""
  function setupPlayback(home, jump) {
    var dialog = el("player"), tracks = home.playback, memory = new Map();
    var key, frames, pos, playing = false, timer, version = 0;
    function controls() {
      var last = pos === frames.length-1;
      el("pl-prev").disabled = !pos; el("pl-next").disabled = last;
      say("pl-toggle", playing ? "暂停" : last ? "重新播放" : pos ? "继续播放" : "播放");
      say("pl-state", playing ? "播放中" : last ? "已结束" : "已暂停");
      el("pl-toggle").setAttribute("aria-pressed", String(playing));
    }
    function pause() {
      clearTimeout(timer); playing = false;
      if (frames) controls();
    }
    function schedule() {
      clearTimeout(timer);
      if (!playing || !dialog.open || document.hidden || pos === frames.length-1) {
        pause(); return;
      }
      timer = setTimeout(function () {
        if (playing && dialog.open) run(function () {
          if (playing && dialog.open) return render(pos+1, 0);
        });
      }, Number(el("pl-speed").value)*1000);
    }
    async function port(title, ids) {
      var column = element("div");
      column.appendChild(element("strong", title));
      if (!ids.length) column.appendChild(element("small", "无直接关联记录"));
      for (var id of ids.slice(0,3)) {
        var tensor = await record("tensor", id), card = element("div", undefined, "pl-tensor");
        card.dataset.tensorId = id; card.title = id;
        dataBadge(card,id,false);
        card.appendChild(element("code", prettyKnown(tensor.shape)));
        card.appendChild(element("code", prettyKnown(tensor.storage_dtype)));
        column.appendChild(card);
      }
      if (ids.length > 3) column.appendChild(element("small", "另有 " + (ids.length-3) +
        " 项，见工程详情"));
      return column;
    }
    async function render(i, choice) {
      var ticket = ++version;
      try { await draw(i, choice, ticket); }
      catch (error) {
        if (dialog.open && version === ticket) {
          pause(); say("pl-state","读取失败，请重新选择步骤");
          el("pl-jump").disabled = true;
        }
        throw error;
      }
    }
    async function draw(i, choice, ticket) {
      var frame = frames[i], op = frame.node_ids[choice];
      clearTimeout(timer);
      var value = await record("node", op);
      var inputs = await port("输入", value.input_tensor_ids);
      var outputs = await port("输出", value.output_tensor_ids);
      if (ticket !== version || !dialog.open) return;
      pos = i; memory.set(key, [pos,choice]);
      var select = el("pl-op"); clear(select);
      frame.node_ids.forEach(function (id) {
        var label = id.split(".").slice(-2).join(".");
        var option = element("option", label);
        option.value = id; select.appendChild(option);
      });
      select.selectedIndex = choice; select.disabled = frame.node_ids.length === 1;
      say("pl-heading", frame.title); say("pl-text", frame.text);
      say("pl-count", "第 " + (pos+1) + " 步 / " + frames.length);
      el("pl-seek").value = pos+1;
      var center = element("div");
      center.appendChild(element("strong", value.node.label));
      center.appendChild(element("small", home.operator_notes[value.node.operator] ||
        "请查看工程详情。"));
      var flow = el("pl-flow");
      flow.replaceChildren(inputs, element("b","→"), center, element("b","→"), outputs);
      say("pl-id",op); el("pl-jump").disabled = false;
      schedule(); controls();
    }
    function manual(i, choice) {
      pause();
      var request = ++version;
      run(function () {
        if (dialog.open && request === version) {
          return render(Math.max(0,Math.min(frames.length-1,i)),choice);
        }
      });
    }
    function open(track, title, start) {
      pause();
      key = track; frames = tracks[key];
      var saved = memory.get(key) || [start,0];
      pos = saved[0]; controls();
      say("pl-title",title); el("pl-seek").max = frames.length;
      clear(el("pl-flow")); clear(el("pl-op")); say("pl-id","");
      say("pl-heading","读取当前步骤…"); say("pl-text",""); say("pl-count","");
      el("pl-jump").disabled = true;
      dialog.showModal(); dialog.scrollTop = 0;
      manual(pos,saved[1]);
    }
    el("pl-prev").onclick = function () { manual(pos-1,0); };
    el("pl-next").onclick = function () { manual(pos+1,0); };
    el("pl-reset").onclick = function () { manual(0,0); };
    el("pl-seek").oninput = function () { manual(Number(this.value)-1,0); };
    el("pl-op").onchange = function () { manual(pos,this.selectedIndex); };
    el("pl-speed").onchange = schedule;
    el("pl-toggle").onclick = function () {
      if (playing) { pause(); return; }
      playing = true; controls();
      if (pos === frames.length-1) run(function () { return render(0,0); });
      else schedule();
    };
    el("pl-close").onclick = function () { dialog.close(); };
    dialog.onclose = function () { ++version; pause(); };
    document.addEventListener("visibilitychange", function () { if (document.hidden) pause(); });
    window.addEventListener("pagehide",pause);
    el("pl-jump").onclick = function () {
      var id = el("pl-id").textContent;
      pause(); dialog.close();
      if (el("module-lesson").open) el("module-lesson").close();
      jump(id);
    };
    el("learn-play").hidden = !tracks.decode;
    el("learn-play").onclick = function () { open("decode","一次 Decode",0); };
    var menu = el("guide-select");
    el("guide-sequence").hidden = !tracks.layers;
    el("guide-sequence").onclick = function () {
      memory.delete("layers"); open("layers","逐层走读 · 每层查看出口",menu.selectedIndex);
    };
    el("guide-play").onclick = function () {
      open(menu.value,"第 " + (menu.selectedIndex+1) + " 层 · 层内流程",0);
    };
    el("module-play").onclick = function () {
      open(this.dataset.track,el("module-layer").textContent,0);
    };
  }
"""
