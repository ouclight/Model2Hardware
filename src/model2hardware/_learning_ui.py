"""Decode overview and layer guide. All dynamic strings are assigned via textContent."""

from ._layer_guide import LAYER_CSS, LAYER_HTML, LAYER_SCRIPT

LEARN_CSS = (
    LAYER_CSS
    + """
#mode-switch:not([hidden]) { display: flex; border-radius: 12px; padding: 3px;
  background: #e8eef2; align-self: center; gap: 3px; }
#mode-switch button { border: 0; background: transparent; font-weight: 600;
  white-space: nowrap; border-radius: 10px; }
#mode-switch button[aria-pressed=true] { color: white; background: #00695f; }
body.learning #workspace, body.learning #advanced, body.learning #summary-cards,
body.learning #scenario-summary, body.learning #report-info { display: none; }
body.learning header { position: static; }
#learn { max-width: 1140px; margin: 0 auto; padding: 20px; font-size: 16px;
  color: #152b40; line-height: 1.6; }
#learn h2 { font-size: clamp(23px, 3vw, 32px); line-height: 1.3; margin: 6px 0; }
#learn h3 { font-size: 21px; margin: 6px 0; }
#learn p { margin: 8px 0; }
#learn .kicker { font: bold 13px/1.6 monospace; color: #00695f; letter-spacing: 1px; }
#learn .context { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 18px; }
#learn .context span { padding: 5px 11px; background: #e0ecf6; color: #254966;
  border-radius: 8px; font-size: 14px; }
#learn-grid { display: grid; grid-template-columns: 1.05fr 1fr; gap: 18px; align-items: start; }
#learn section, #learn article { padding: 20px; min-width: 0; border-radius: 15px;
  background: white; border: 1px solid #cfdde5; }
#learn article { border-top: 4px solid #008576; }
#learn button, #learn select { border-radius: 9px; max-width: 100%; }
#learn button:focus-visible, #mode-switch button:focus-visible { outline: 3px solid #ad5600; }
#learn .step { display: flex; align-items: center; gap: 12px; padding: 9px 13px;
  width: 100%; text-align: left; line-height: 1.4; }
#learn .step[aria-pressed=true] { background: #e6f6f1; border-color: #008576;
  box-shadow: inset 3px 0 #008576; color: #064e49; }
#learn .step b { display: block; }
#learn small { font-size: 14px; color: #506578; }
#learn .num { flex: none; background: #e3edf4; border-radius: 7px; width: 30px;
  font: bold 15px/30px monospace; text-align: center; }
#learn .step[aria-pressed=true] .num, #learn-next { color: white; background: #00746b; }
#learn .flow { padding-left: 23px; color: #25615b; font-size: 14px; line-height: 26px; }
#learn .tip { padding: 12px; color: #1e4667; background: #ecf4fb; border-radius: 10px; }
#learn details { padding: 9px 0; border-bottom: 1px solid #dae5ea; font-size: 14px; }
#learn summary { color: #00695f; font-weight: bold; }
#learn .actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 14px; }
#learn-next { margin-left: auto; }
#learn-jump { border-color: #00746b; color: #00695f; font-weight: 600; }
#learn-source { overflow-wrap: anywhere; }
@media (max-width: 940px) {
  .header-main { flex-wrap: wrap; gap: 6px; }
  #learn-grid { grid-template-columns: 1fr; gap: 12px; }
  #learn, #learn section, #learn article { padding: 12px; }
  #learn .flow { line-height: 22px; }
  #learn .step { padding: 6px 10px; }
  #learn select { width: 100%; }
  #learn-explain { scroll-margin-top: 12px; }
}
"""
)

MODE_HTML = """
<div id="mode-switch" role="group" aria-label="报告模式" hidden>
<button id="mode-learn" aria-pressed="false">学习模式</button>
<button id="mode-engineer" aria-pressed="true">工程模式</button>
</div>
"""

LEARN_HTML = (
    """
<main id="learn" aria-labelledby="learn-title" hidden>
<div id="learn-home">
<div class="kicker">KIMI 3　/　DECODE 单步</div>
<h2 id="learn-title">模型如何选出下一个 Token？</h2>
<p>Token 是分词器划分的文本单位。上文已经处理完，现在只送入一个新编号。</p>
<div id="learn-context" class="context"></div>
<div id="learn-grid">
<section aria-label="生成流程"><div id="learn-steps"></div>
<small>箭头表示理解顺序。每层仍在处理同一个位置。</small></section>
<article id="learn-explain">
<div aria-live="polite" aria-atomic="true">
<div class="kicker" id="learn-count"></div><h3 id="learn-question"></h3>
<p id="learn-text"></p><p id="learn-tip" class="tip"></p></div>
<div class="actions"><button id="learn-prev">← 上一步</button>
<button id="learn-next"></button></div>
<button id="learn-play" hidden>播放 Decode 流程</button>
<button id="learn-data">看单步数据</button>
<button id="learn-history" hidden>对比上下文长度</button>
<div class="actions"><label for="learn-target">对应节点</label>
<select id="learn-target"></select><button id="learn-jump">在工程图中查看 →</button></div>
<details><summary>这个步骤用到的术语</summary><div id="learn-terms"></div></details>
<details><summary>想一想 · 经过一层就产生一个新 Token 吗？</summary>
<p>不会。93 层共同处理当前位置，直到最后才选出下一个编号。</p></details>
<details><summary>场景与依据</summary><p id="learn-scenario"></p><small id="learn-source"></small>
<p>本页是逻辑讲解，未运行模型。工程模式保留不支持项、未知原因和不完整小计。</p></details>
</article></div></div>
"""
    + LAYER_HTML
    + """
</main>
"""
)

LEARN_SCRIPT = (
    LAYER_SCRIPT
    + r"""
  function initLearning(home) {
    lessonData = home;
    var stages = [
      ["embedding", "输入编号 → 查表", "Embedding · 词嵌入", "7,168 维特征",
        "编号只用来选取一行。取出的 7,168 个数构成当前 Token 的初始特征。"],
      ["layers", "结合历史，更新特征", "Transformer × 93", "7,168 维特征",
        "69 层 KDA 更新递推状态与短卷积历史，24 层 MLA 使用压缩键值缓存。新状态供下一步使用。"],
      ["final", "汇聚并调整特征", "最终 AttnRes + RMSNorm", "7,168 维特征",
        "RMSNorm 按均方根调整特征的尺度。向量的长度没有变，里面的值已经改变。"],
      ["head", "为每个候选编号打分", "LM Head · 输出投影和得分处理", "163,840 个得分",
        "这些得分称为 logits，可以为负。当前选择策略只需要找出最高分。"],
      ["greedy", "取最高分的编号", "Greedy Argmax · 贪心选择", "",
        "练习：若三个候选得分为 0.2、1.7、−0.4，就选择第二个。这些示例分数不是推理结果。"]
    ];
    var steps = home.steps.slice(1), scenario = index.summary.scenario, active = 0;
    var targets = el("learn-target"), cards = [], chosen = [], lastNode = null;
    var savedScroll = 0, savedCanvas = [0, 0];
    if (home.version !== "kimi3-learn-1" || steps.length !== stages.length ||
        !steps.every(function (s, i) {
          return s.template === stages[i][0] && s.node_ids.length > 0;
        })) throw new Error("学习首页版本或步骤不匹配");
    function showStep(number) {
      active = number;
      var step = steps[number];
      cards.forEach(function (card, i) {
        card.setAttribute("aria-pressed", String(i === number));
      });
      say("learn-count", "步骤 0" + (number + 1) + " / 05");
      say("learn-question", step.title);
      say("learn-text", step.text);
      say("learn-tip", stages[number][4]);
      say("learn-source", step.source + " · " + scenario.analysis_plan);
      el("learn-prev").disabled = !number;
      say("learn-next", number === 4 ? "回到输入 ↺" : "下一步 →");
      clear(el("learn-terms")); clear(targets);
      step.terms.forEach(function (term) {
        el("learn-terms").appendChild(element("p", term + " · " + home.glossary[term]));
      });
      step.node_ids.forEach(function (id, i) {
        var option = element("option", home.labels[id]);
        option.value = id; targets.appendChild(option);
      });
      targets.value = chosen[number] || step.node_ids[0];
    }
    function mode(learn) {
      if (learn === document.body.classList.contains("learning")) return;
      if (learn) {
        savedScroll = window.scrollY;
        savedCanvas = [el("canvas").scrollLeft, el("canvas").scrollTop];
        var key = selected || current;
        if (key && key !== lastNode) {
          steps.forEach(function (step, i) {
            var match = step.node_ids.find(function (id) {
              return key === id || key.startsWith(id + ".");
            });
            if (match) { chosen[i] = match; showStep(i); }
          });
        }
        lastNode = key;
      }
      el("learn").hidden = !learn;
      document.body.classList.toggle("learning", learn);
      el("mode-learn").setAttribute("aria-pressed", String(learn));
      el("mode-engineer").setAttribute("aria-pressed", String(!learn));
      if (!learn) {
        el("canvas").scrollLeft = savedCanvas[0]; el("canvas").scrollTop = savedCanvas[1];
      }
      if (learn && guide) guide(active === 1 ? targets.value : null, false);
      window.scrollTo(0, learn ? 0 : savedScroll);
    }
    stages.forEach(function (stage, i) {
      var card = button("", function () {
        showStep(i);
        if (window.matchMedia("(max-width: 940px)").matches) {
          el("learn-explain").scrollIntoView({block:"nearest"});
        }
      });
      card.className = "step";
      card.appendChild(element("span", String(i+1), "num"));
      var copy = element("span");
      copy.appendChild(element("b", stage[1])); copy.appendChild(element("small", stage[2]));
      card.appendChild(copy); cards.push(card); el("learn-steps").appendChild(card);
      if (i === 1 && home.layer_guide) {
        var enter = button("查看 93 层结构 →", function () {
          showStep(1); guide(targets.value, true);
        });
        enter.id = "learn-layers"; el("learn-steps").appendChild(enter);
      }
      if (stage[3]) el("learn-steps").appendChild(element("div", "↓　" + stage[3], "flow"));
    });
    ["历史 " + scenario.history_tokens + " 个 Token", "当前 " + scenario.current_tokens +
      " 个 Token", "批大小 " + scenario.batch_size + " 个请求", "单请求目标 " +
      scenario.target_tokens_per_second + " Token/s（非实测）"].forEach(function (text) {
      el("learn-context").appendChild(element("span", text));
    });
    say("learn-scenario", home.steps[0].text);
    targets.addEventListener("change", function () { chosen[active] = targets.value; });
    el("learn-prev").onclick = function () { if (active) showStep(active-1); };
    el("learn-next").onclick = function () { showStep((active+1)%5); };
    el("mode-learn").onclick = function () { run(function () { mode(true); }); };
    el("mode-engineer").onclick = function () { run(function () { mode(false); }); };
    function jump(id) {
      run(async function () {
        mode(false);
        el("mode-learn").focus();
        await locateNode(id);
        el("canvas").scrollIntoView({block:"nearest"});
      });
    }
    el("learn-jump").onclick = function () { jump(targets.value); };
    var guide = home.layer_guide && initLayerGuide(home.layer_guide, function (id) {
      targets.value = id; chosen[1] = id;
    }, jump);
    setupDataGuide(home.data, mode);
    setupPlayback(home, jump);
    setupHistory(home.history_json);
    showStep(0);
    el("mode-switch").hidden = false;
    mode(true);
  }
"""
)
