import json
import re
import shutil
import subprocess

import pytest

from model2hardware._report_assets import SCRIPT
from model2hardware._report_ui import CSS, HTML_BODY


def evaluate_format(expression):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Optional Node check; browser checks exercise the real DOM separately")
    helpers = SCRIPT[SCRIPT.index("  function prettyKnown(") : SCRIPT.index("  function compact(")]
    result = subprocess.run(
        [node],
        input=helpers + "\nconsole.log(JSON.stringify(" + expression + "));",
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "metric,expected",
    [
        (None, "尚未提供该指标"),
        ({"status": "known", "value": "0", "unit": "B"}, "0 B"),
        (
            {"status": "known", "value": "9007199254740993", "unit": "FLOPs"},
            "9007199254740993 FLOPs",
        ),
        ({"status": "unknown", "reason": "布局未核验"}, "未知；布局未核验"),
        ({"status": "unsupported", "reason": "未知算子"}, "尚不支持；未知算子"),
        (
            {"status": "incomplete", "known_subtotal": "0", "unit": "B", "reason": "总量未知"},
            "总量未知；已知小计 0 B；总量未知",
        ),
        (
            {"status": "incomplete", "known_subtotal": None, "unit": "B", "reason": "未闭合"},
            "总量未知；未闭合",
        ),
    ],
)
def test_metric_display_never_turns_unknown_into_zero(metric, expected):
    assert evaluate_format(f"metricText({json.dumps(metric)})") == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        ({"value": [], "reason": None}, "[]"),
        ({"value": None, "reason": "未确认"}, "未知：未确认"),
        ({"value": ["1", "9007199254740993"], "reason": None}, "[1, 9007199254740993]"),
        ({"value": "BF16", "reason": None}, "BF16"),
    ],
)
def test_shapes_and_precisions_stay_exact(value, expected):
    assert evaluate_format(f"prettyKnown({json.dumps(value)})") == expected


def test_interaction_uses_native_controls_and_no_eval_or_html_injection():
    for identifier in (
        "search-form",
        "layer-jump",
        "layer-type",
        "split-left",
        "split-right",
        "layer-filter",
        "overview-toggle",
        "toggle-details",
        "history-back",
        "history-forward",
        "close-details",
        "zoom-in",
        "fit",
        "status-filter",
        "metric-select",
        "edge-filter",
        "edge-list",
    ):
        assert f'id="{identifier}"' in HTML_BODY
    assert "innerHTML" not in SCRIPT
    assert "eval(" not in SCRIPT
    assert "fetch(" not in SCRIPT
    assert "noopener noreferrer" in SCRIPT
    assert "data-record-id" in SCRIPT
    # Embedded JS is not reformatted by Ruff; a newline here silently returns undefined.
    assert not re.search(r"\breturn[ \t]*\n", SCRIPT)


def test_selected_nodes_disable_default_svg_outline_and_clip_text():
    assert "outline: none !important" in CSS
    assert '"clip-path": "url(#" + clipId + ")"' in SCRIPT


def test_nested_pagination_renders_before_fragment_is_connected():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Optional Node check; real browsers also check nested lists")
    helper = SCRIPT[SCRIPT.index("  function paged(") : SCRIPT.index("  async function pathTo(")]
    setup = """
    var listGenerations = new WeakMap();
    function element(tag, text) {
      return {tag:tag, text:text, isConnected:false, children:[],
        appendChild: function(child) { this.children.push(child); }};
    }
    function clear(node) { node.children = []; }
    function button(text, action) { return element('button', text); }
    var document = {createDocumentFragment: function() { return element('fragment'); }};
    """
    check = """
    (async function() {
      var parent = element('div');
      await paged(parent, ['outer'], async function(list) {
        var row = element('div'); list.appendChild(row);
        await paged(row, ['nested evidence'], async function(nested, item) {
          nested.appendChild(element('p', item));
        });
      });
      console.log(JSON.stringify(parent));
    })().catch(function(e) { console.error(e); process.exitCode = 1; });
    """
    result = subprocess.run([node], input=setup + helper + check, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert '"text":"nested evidence"' in result.stdout


def test_detail_panel_has_no_descend_button_or_duplicate_metric_grid():
    assert 'id="descend"' not in HTML_BODY
    assert 'el("descend")' not in SCRIPT
    assert "metric-grid" not in SCRIPT
    assert 'block(parent, "计算特征")' in SCRIPT
    assert 'block(parent, "访存特征")' in SCRIPT


def test_node_cards_show_only_label():
    assert '" · " + nav.support' not in SCRIPT
    assert "悬停提示指标" in HTML_BODY
    assert "双击进入子级" in HTML_BODY
    assert "cardMetricFull(value)" in SCRIPT
    assert "compact(metric, 26)" not in SCRIPT
    assert "compact(nav.label, 30)" in SCRIPT
    assert "width: 250, height: 44" in SCRIPT


def test_summary_cards_wrap_and_notices_sit_below_graph():
    block = CSS.split(".summary-value {")[1].split("}")[0]
    assert "text-overflow: ellipsis" not in block
    assert "white-space: normal" in block
    assert ".summary-value.long" in CSS
    canvas = HTML_BODY.index('id="canvas"')
    assert canvas < HTML_BODY.index('id="filter-notice"')
    assert canvas < HTML_BODY.index('id="edge-notice"')
    assert canvas < HTML_BODY.index('class="legend"')


@pytest.mark.parametrize(
    "label,expected",
    [
        ("Layer 0 · KDA + dense", "KDA + dense"),
        ("Layer 1 · KDA + MoE", "KDA + MoE"),
        ("Layer 3 · MLA + MoE", "MLA + MoE"),
        ("Embedding", "其他层"),
    ],
)
def test_layer_type_groups_are_display_only(label, expected):
    assert evaluate_format(f"layerType({json.dumps(label)})") == expected
