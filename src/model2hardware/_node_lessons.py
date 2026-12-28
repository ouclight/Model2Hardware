"""Operator reading aids and the shared KDA query lesson for verified reports."""

NODE_CSS = """
.op-note { padding: 10px 12px; border-radius: 10px; background: #eef8f6; color: #163f42;
  margin: 10px 0; font-size: 14px; overflow-wrap: anywhere; }
.op-note p { margin: 5px 0; }
.op-note .op-flow { font: 13px/1.6 monospace; padding: 5px 0; }
.op-note button, #guide-q { color: #00695f; border-color: #00746b; font-weight: 600; }
#q-lesson { padding: 0; width: min(1040px, 96vw); max-height: 92vh; overflow: auto;
  border: none; border-radius: 16px; color: #152b40; background: #f2f6f9; font-size: 16px;
  line-height: 1.55; overflow-wrap: anywhere; }
#q-lesson::backdrop { background: #102c40aa; }
#q-lesson .q-bar { display: flex; align-items: center; gap: 12px; justify-content: space-between;
  background: #113449; color: white; padding: 12px 20px; position: sticky; top: 0; z-index: 1; }
#q-lesson h2 { margin: 0; font-size: 19px; }
#q-lesson h3 { margin: 0 0 10px; font-size: 19px; }
#q-lesson p { margin: 8px 0; }
#q-lesson button { border-radius: 8px; white-space: nowrap; }
#q-lesson button:focus-visible { outline: 3px solid #c26500; }
#q-lesson .q-main { padding: 14px 20px 20px; }
#q-lesson .q-path { display: grid; grid-template-columns: 1fr auto 1fr auto 1fr; gap: 12px;
  margin: 15px 0; align-items: center; text-align: center; }
#q-lesson .q-path div { background: #e3effc; border-radius: 10px; padding: 11px 6px; }
#q-lesson #q-w { background: #ede8fc; color: #52318c; }
#q-lesson #q-y { background: #d5f2e9; color: #055249; }
#q-lesson code { display: block; font: 15px/1.7 monospace; overflow-wrap: anywhere; }
#q-lesson .q-menu { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
#q-lesson [aria-pressed=true], #q-engineer { color: white; background: #00746b; }
#q-lesson .q-card { padding: 16px; border: 1px solid #d7e1e6; border-radius: 12px;
  background: white; }
#q-lesson .q-eqn { background: #123749; color: #fff; border-radius: 9px; margin: 10px 0;
  padding: 12px; font: 16px/1.8 monospace; white-space: pre-wrap; }
#q-lesson .q-row { padding: 8px 0; border-bottom: 1px solid #d5e0e9; }
#q-lesson summary { cursor: pointer; font-weight: 600; color: #00695f; }
#q-lesson .q-ref { font-size: 13px; color: #486072; margin-top: 12px; }
#q-lesson .q-limit { color: #734108; background: #fff2d9; padding: 8px; border-radius: 6px; }
#q-engineer { margin-top: 12px; }
@media (max-width: 680px) {
  #q-lesson .q-main, #q-lesson .q-bar, #q-lesson .q-card { padding: 10px; }
  #q-lesson .q-path { grid-template-columns: 1fr; gap: 4px; }
  #q-lesson .q-path div { padding: 5px; }
  #q-lesson .q-menu button { font-size: 14px; }
}
"""

NODE_HTML = """
<dialog id="q-lesson" aria-labelledby="q-title">
<div class="q-bar"><h2 id="q-title"></h2><button id="q-close" autofocus>关闭</button></div>
<div class="q-main">
<p>Q 是查询向量，决定后续从递推状态中读取哪方面的信息。下面跟踪当前一个 Token。</p>
<div class="q-path" aria-label="逻辑输入乘以权重得到查询向量">
<div>输入 X<code id="q-x"></code></div><b>×</b>
<div id="q-w">权重 W<code id="q-weight"></code></div><b>=</b>
<div id="q-y">查询 Q<code id="q-out"></code></div>
</div>
<div id="q-menu" class="q-menu" role="group" aria-label="选择讲解"></div>
<div id="q-content" class="q-card" aria-live="polite"></div>
<button id="q-engineer">在工程图中查看 Q 投影 →</button>
<div class="q-ref" id="q-source"></div>
</div></dialog>
"""

NODE_SCRIPT = r"""
  var lessonData = null;
  async function operatorGuide(parent, value) {
    var node = value.node;
    if (!lessonData || node.kind !== "operator") return;
    var box = element("div", undefined, "op-note");
    box.appendChild(element("b", "这个算子做什么？"));
    var notes = lessonData.operator_notes;
    var text = Object.prototype.hasOwnProperty.call(notes, node.operator) ?
      notes[node.operator] : "暂无讲解，请查阅工程依据。";
    box.appendChild(element("p", node.support === "unsupported" ?
      "尚不支持：" + node.unsupported_reason : text));
    async function preview(ids) {
      if (!ids.length) return "无直接关联记录";
      var parts = [];
      for (var id of ids.slice(0, 3)) {
        var t = await record("tensor", id);
        parts.push(prettyKnown(t.shape) + " · " + prettyKnown(t.storage_dtype));
      }
      if (ids.length > 3) parts.push("另有 " + (ids.length - 3) + " 项");
      return parts.join("；");
    }
    box.appendChild(element("p", "逻辑形状 · 存储类型", "muted"));
    box.appendChild(element("div", "输入　" + await preview(value.input_tensor_ids), "op-flow"));
    box.appendChild(element("div", "↓ 输出　" + await preview(value.output_tensor_ids), "op-flow"));
    if (lessonData.projections[node.id]) {
      var open = button("看 Q 投影怎么算", function () { return openProjection(node.id); });
      open.id = "node-q"; box.appendChild(open);
    }
    parent.appendChild(box);
  }

  async function openProjection(id, jump) {
    var lesson = lessonData.projections[id];
    if (!lesson) return;
    var node = await record("node", id), tensors = [];
    for (var key of lesson.tensors) tensors.push(await record("tensor", key));
    var x = tensors[0], w = tensors[1], y = tensors[2];
    var metrics = new Map(node.metrics.map(function (m) { return [m.name, m.metric]; }));
    var dialog = el("q-lesson"), menu = el("q-menu"), content = el("q-content");
    say("q-title", "第 " + lesson.number + " 层 · KDA 查询投影");
    say("q-x", prettyKnown(x.shape)); say("q-weight", prettyKnown(w.shape));
    say("q-out", prettyKnown(y.shape));
    say("q-source", id + " · " + lesson.sources.join(" · ") +
      " · 单请求单步逻辑分析，非实测。");
    el("q-close").onclick = function () { dialog.close(); };
    el("q-engineer").hidden = !jump;
    el("q-engineer").onclick = function () { dialog.close(); if (jump) jump(id); };

    function line(text, style) { content.appendChild(element("p", text, style)); }
    function section(title) { content.appendChild(element("h3", title)); }
    function example() {
      section("先手算一个输出元素");
      line("取输入的一行和权重的一列。对应位置相乘，再把乘积相加，得到一个数。");
      line("练习数据 · 假设 X = [2, 3]，W 的一列为 [4, 5]。");
      var prompt = element("details");
      prompt.appendChild(element("summary", "展开点积答案"));
      prompt.appendChild(element("div", "2 × 4 + 3 × 5 = 23", "q-eqn"));
      content.appendChild(prompt);
      line("换下一列重复这个过程，就得到 Q 的下一项。练习数字不来自模型权重。");
      line(lesson.product);
    }
    function math() {
      section("从一个点积到整行 Q");
      var width = w.shape.value[0], columns = w.shape.value[1];
      line("Q = XW。固定第 j 列，Q[j] = Σᵢ X[i] × W[i,j]。");
      line("本步只有一行输入。每列按 " + width + " 次乘加计，输出有 " +
        columns + " 列。一次乘加按 2 次浮点运算计。");
      function amount(name, expression) {
        var m = metrics.get(name);
        line(expression + (m && m.status === "known" ? "\n= " : "\n") + metricText(m), "q-eqn");
      }
      amount("macs", "乘加次数：1 × " + width + " × " + columns);
      amount("flops", "浮点运算次数：2 × MAC");
      line("96 个头 × 每头 128 维已经包含在输出列数里，无需再乘 96。这里仅计 Q 投影。");
      line("公式用于解释工作量，结果取自所选节点。公式依据可在工程详情查看。", "q-ref");
    }
    function formats() {
      section("逻辑形状与存储形状");
      line("输入和输出依次标出请求数、当前位置数和特征数。存储时前两轴合为一行。");
      tensors.forEach(function (t, i) {
        var row = element("div", undefined, "q-row");
        row.appendChild(element("b", ["输入 X", "权重 W", "查询 Q"][i]));
        row.appendChild(element("code", "逻辑 " + prettyKnown(t.shape) + " → 存储 " +
          prettyKnown(t.stored_shape) + " · " + prettyKnown(t.storage_dtype)));
        var info = element("details");
        info.appendChild(element("summary", "计算和累加精度 · 查看原因"));
        info.appendChild(element("p", "计算 " + prettyKnown(t.compute_dtype)));
        info.appendChild(element("p", "累加 " + prettyKnown(t.accumulation_dtype)));
        info.appendChild(element("code", t.id)); row.appendChild(info); content.appendChild(row);
      });
      line("W 的两个轴顺序相反，仅凭此不能断定有额外转置复制。BF16 存储也不能推定计算精度。");
    }
    function access() {
      section("哪些开销归到了这个节点？");
      line(lesson.explanation, "q-limit");
      ["resident_capacity", "logical_read", "logical_write"].forEach(function (name) {
        var row = element("div", undefined, "q-row"), m = metrics.get(name);
        row.appendChild(element("b", metricNames[name]));
        row.appendChild(element("p", metricText(m)));
        content.appendChild(row);
      });
      line("单行输入下，同一权重的复用机会较少。若每步都从外部取权重，带宽可能限制速度。");
    }
    var chapters = [example, math, formats, access];
    function choose(i) {
      Array.from(menu.children).forEach(function (tab, n) {
        tab.setAttribute("aria-pressed", String(i === n));
      });
      clear(content); chapters[i]();
    }
    clear(menu);
    ["手算示例", "计算量推导", "形状与精度", "容量与读写"].forEach(function (title, i) {
      menu.appendChild(button(title, function () { choose(i); }));
    });
    choose(0); dialog.showModal(); dialog.scrollTop = 0;
  }
"""
