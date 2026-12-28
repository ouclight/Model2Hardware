"""Offline module walkthroughs scoped to the selected layer."""

MODULE_HTML = """
<dialog id="module-lesson" aria-labelledby="module-name">
<header><div><small id="module-layer"></small><h2 id="module-name"></h2></div>
<button id="module-close" autofocus>关闭</button></header>
<section><p id="module-why"></p>
<button id="module-play" hidden>播放本节</button>
<div class="module-grid">
<div id="module-list" role="group" aria-label="讲解步骤"></div>
<article><div aria-live="polite">
<small id="module-progress"></small><h3 id="module-title"></h3>
<p id="module-text"></p></div>
<details id="module-links"><summary>定位到工程图中的对应节点</summary>
<div id="module-anchors"></div></details></article></div>
<details id="module-test"><summary id="module-question"></summary>
<p id="module-answer"></p></details>
<small id="module-source"></small></section></dialog>
"""

MODULE_CSS = """
#guide-topics { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin:12px 0; }
#guide-topics button { background:#e7f6f3; color:#095954; border-color:#92ccc4; }
#module-lesson { border:0; padding:0; border-radius:16px; color:#15334b;
  background:#f3f7fb; width:min(920px,95vw); max-height:92vh; overflow:auto;
  line-height:1.65; font-size:16px; overflow-wrap:anywhere; }
#module-lesson::backdrop { background:#102c40aa; }
#module-lesson header { display:flex; align-items:center; justify-content:space-between;
  background:#13384b; padding:14px 22px; color:white; gap:12px; }
#module-lesson section { padding:0 22px 18px; }
#module-lesson h2, #module-lesson h3 { margin:0; font-size:20px; }
#module-lesson small { font-size:13px; }
#module-close { flex:none; color:#13384b; background:white; }
#module-lesson .module-grid { display:grid; grid-template-columns: 31% 1fr; gap:14px; }
#module-list { display:grid; gap:6px; }
#module-list button { text-align:left; font-size:15px; padding:10px; white-space:normal; }
#module-list [aria-pressed=true] { color:white; background:#00695f; border-color:#00695f; }
#module-lesson article { min-width:0; background:white; border:1px solid #cbdce6;
  padding:16px; border-radius:12px; }
#module-progress, #module-lesson summary { color:#00695f; font-weight:bold; }
#module-lesson summary { cursor:pointer; }
#module-anchors button { display:block; margin:5px 0; text-align:left; font:13px/1.6 monospace;
  white-space:normal; overflow-wrap:anywhere; max-width:100%; }
#module-test { margin:14px 0; background:#e2f2ed; padding:12px; border-radius:10px; }
#module-source { color:#476074; }
@media(max-width:680px){
  #module-lesson .module-grid { grid-template-columns:minmax(0,1fr); gap:8px; }
  #module-list { grid-template-columns:1fr 1fr; }
  #module-list button { font-size:14px; padding:6px; }
  #module-lesson section { padding:0 12px 12px; }
  #module-lesson header { padding:10px 12px; }
}
"""

MODULE_SCRIPT = r"""
  function moduleGuide(layer, number, jump) {
    var topics = lessonData.modules[layer], box = el("guide-topics");
    clear(box);
    box.appendChild(element("b", "拆开看"));
    var intro = {
      AttnRes: ["为什么一层要汇聚两次？",
        "注意力和前馈网络都需要输入。AttnRes 让它们各自挑选同一生成步内不同层块的特征。",
        "第二次能直接沿用第一次的结果吗？",
        "不能。注意力已经改变了当前累积特征，前馈网络需要重新汇聚。保存的层块供本步使用。",
        "docs/M2_F09_FUSION_REVIEW.md"],
      KDA: ["怎样用有限的状态记住上文？",
        "短卷积保留最近几个位置的信息，递推矩阵把更早的信息压进一份不断更新的状态。",
        "查询 Q 读的是更新前还是更新后的状态？",
        "更新后。先用键 K 预测值 V，利用误差修正状态，再用 Q 读出。状态留给下一步。",
        "docs/M2_F09_KDA_RECURRENCE_REVIEW.md"],
      MLA: ["怎样回看不同位置？",
        "每个位置保留一条压缩的键值记录。查询决定哪些位置更相关，值提供取回的内容。",
        "历史变长时，需要保留的有效数据会怎样变化？",
        "有效记录随位置增加。压缩减少每条记录的数据量，仍需保留历史。设备实际分配量还取决于分页等条件。",
        "docs/M2_F03_MLA_SPEC.md"],
      MoE: ["怎样只调用部分专家？",
        "专家是各自带有权重的前馈网络。路由器根据当前输入选择一部分专家，另有共享分支处理每个位置。",
        "选中 16 个专家，是否只需存 16 份专家权重？",
        "不能这样推断。下一个位置可能选中其他专家。每步使用哪些参数和整套参数如何存放是两个问题。",
        "docs/M2_F04_SEMANTICS_SPEC.md"]
    };
    function open(name, steps) {
      var info = intro[name], menu = el("module-list"), dialog = el("module-lesson");
      el("module-play").dataset.track = layer + "." + name;
      el("module-play").hidden = !lessonData.playback[layer + "." + name];
      say("module-layer", "第 " + number + " 层 · " + name);
      say("module-name", info[0]); say("module-why", info[1]);
      say("module-question", "想一想 · " + info[2]); say("module-answer", info[3]);
      say("module-source", "阅读顺序不表示内核调度或耗时。依据见 " + info[4]);
      el("module-test").open = false;
      el("module-close").onclick = function () { dialog.close(); };
      function show(i) {
        var step = steps[i], anchors = el("module-anchors");
        Array.from(menu.children).forEach(function (b,j) {
          b.setAttribute("aria-pressed", String(i === j));
        });
        say("module-progress", "第 " + (i+1) + " 步 / " + steps.length);
        say("module-title", step.title); say("module-text", step.text);
        clear(anchors); el("module-links").open = false;
        step.node_ids.forEach(function (key) {
          var link = element("button", key.slice(layer.length+1) + " →");
          link.title = key; link.dataset.nodeId = key;
          link.onclick = function () { dialog.close(); jump(key); };
          anchors.appendChild(link);
        });
      }
      clear(menu);
      steps.forEach(function (step,i) {
        menu.appendChild(button((i+1) + "　" + step.title, function () { show(i); }));
      });
      show(0); dialog.showModal(); dialog.scrollTop = 0;
    }
    Object.keys(topics).forEach(function (name) {
      var steps = topics[name];
      if (!steps.length) {
        box.appendChild(element("small", name + " 讲解依据不足，请查看工程详情。"));
        return;
      }
      var entry = button(name, function () { open(name, steps); });
      entry.dataset.topic = name; box.appendChild(entry);
    });
  }
"""
