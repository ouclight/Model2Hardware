"""M3/RI functional checks in isolated Playwright; never pixel/visual acceptance."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

from browser_smoke import check_arrows, descend_to, digest
from playwright.sync_api import sync_playwright


def exercise(page, artifact, screenshot_dir, browser_name):
    nodes = artifact["ir"]["nodes"]
    root = artifact["scenario"]["id"]
    containers = [n for n in nodes if n["kind"] in ("layer_group", "module")]
    operator = next(n for n in nodes if n["kind"] == "operator")
    result = {}

    def ready(key):
        page.wait_for_function(
            "key => document.getElementById('detail-content').dataset.recordId === key && "
            "document.getElementById('detail-content').getAttribute('aria-busy') === 'false'",
            arg=key,
            timeout=60000,
        )

    def inspect(kind, key):
        page.locator("#advanced").evaluate("node => node.open = true")
        page.locator("#record-kind").select_option(kind)
        page.locator("#record-id").fill(key)
        page.locator("#inspect").click()
        ready(key)
        return json.loads(page.locator("#detail").inner_text())

    def descend(key):
        descend_to(page, nodes, key)
        ready(key)

    def search(query, category, orphan=False):
        page.locator("#search-query").fill(query)
        page.locator("#search-kind").select_option(category)
        page.locator("#orphan-only").set_checked(orphan)
        page.locator("#search-submit").click()
        page.wait_for_function(
            "() => document.getElementById('search-progress').textContent.startsWith('匹配 ')",
            timeout=60000,
        )
        page.wait_for_function(
            "() => document.querySelector('#search-results .pager') !== null", timeout=60000
        )

    ready(root)
    status = page.locator("#report-status").inner_text()
    assert artifact["semantic_coverage"] in status
    if artifact["purpose"] == "synthetic_contract_test":
        assert "合成测试，不是 KIMI 模型结果" in status
    assert page.locator("#graph g[data-node-id]").count() == 1
    # Native keyboard selection, then graph double-click to descend (no dedicated button).
    page.locator("#graph g[data-node-id]").first.focus()
    page.keyboard.press("Enter")
    phase = next(n["id"] for n in nodes if n["kind"] == "phase")
    ready(phase)
    page.locator(f'#graph g[data-node-id="{phase}"]').first.dblclick()
    page.wait_for_function(
        "key => document.getElementById('scope').textContent.endsWith(' · ' + key)", arg=phase
    )
    ready(phase)
    result["phase_arrows"] = check_arrows(page)
    assert page.locator("#graph g[data-node-id]").count() <= 200
    # Metric filters must not change the parent record.
    parent_record = page.locator("#detail").inner_text()
    page.locator("#status-filter").select_option("unsupported")
    page.wait_for_timeout(100)
    assert page.locator("#detail").inner_text() == parent_record
    assert "隐藏" in page.locator("#filter-notice").inner_text()
    page.locator("#reset-filter").click()
    page.locator("#metric-select").select_option("logical_read")
    page.locator("#zoom-in").click()
    assert page.locator("#zoom-label").inner_text() == "125.0%"
    saved_zoom = page.locator("#zoom-label").inner_text()
    # Use actual pointer events on empty canvas, not a programmatic scroll as proof of panning.
    pan = page.locator("#canvas").evaluate("""canvas => {
      const axes = [['scrollLeft', 'scrollWidth', 'clientWidth', 'x'],
        ['scrollTop', 'scrollHeight', 'clientHeight', 'y']];
      const axis = axes.find(a => canvas[a[1]] - canvas[a[2]] > 100);
      if (!axis) return null;
      canvas[axis[0]] = 50;
      const r = canvas.getBoundingClientRect();
      for (let y = r.y + 45; y < r.y + canvas.clientHeight - 20; y += 23) {
        for (let x = r.x + 45; x < r.x + canvas.clientWidth - 20; x += 23) {
          const hit = document.elementFromPoint(x, y);
          if (hit && canvas.contains(hit) && !hit.closest('g[data-node-id], line, path.edge'))
            return {x, y, property: axis[0], axis: axis[3], before: canvas[axis[0]]};
        }
      }
      throw new Error('no empty canvas point found for pointer test');
    }""")
    if pan:
        page.mouse.move(pan["x"], pan["y"])
        page.mouse.down()
        page.mouse.move(
            pan["x"] - (30 if pan["axis"] == "x" else 0),
            pan["y"] - (30 if pan["axis"] == "y" else 0),
            steps=3,
        )
        page.mouse.up()
        pan["after"] = page.locator("#canvas").evaluate("(c, key) => c[key]", pan["property"])
        assert abs(pan["after"] - pan["before"] - 30) <= 1, pan
    if artifact["purpose"] != "synthetic_contract_test":
        assert pan, "real phase must exercise pointer panning"
    result["pointer_pan"] = pan
    page.locator("#back").click()
    ready(root)
    page.locator("#history-back").click()
    ready(phase)
    page.wait_for_function("() => document.getElementById('zoom-label').textContent === '125.0%'")
    assert page.locator("#zoom-label").inner_text() == saved_zoom
    assert page.locator("#metric-select").input_value() == "logical_read"
    if pan:
        page.wait_for_function(
            "p => Math.abs(document.getElementById('canvas')[p.property] - p.after) <= 1",
            arg=pan,
        )
    page.locator("#history-forward").click()
    ready(root)
    expected_fit = page.evaluate("""() => {
      const c = document.getElementById('canvas');
      const g = document.getElementById('graph').viewBox.baseVal;
      const z = Math.max(0.02, Math.min(1, (c.clientWidth - 12) / g.width,
        (c.clientHeight - 12) / g.height));
      return (z * 100).toFixed(1) + '%';
    }""")
    page.locator("#fit").click()
    assert page.locator("#zoom-label").inner_text() == expected_fit
    assert page.locator("#canvas").evaluate("c => c.scrollLeft === 0 && c.scrollTop === 0")
    page.locator("#zoom-reset").click()
    assert page.locator("#zoom-label").inner_text() == "100.0%"
    # Lazy tree expansion and actual layer IDs, not parsed ID naming conventions.
    page.locator("#tree .tree-row button").first.click()
    page.wait_for_function("() => document.querySelectorAll('#tree li').length > 1")
    layer = next(n for n in nodes if n["kind"] == "layer_group")
    page.locator("#layer-jump").select_option(layer["id"])
    ready(layer["id"])
    # Search includes every hit, returns parent paths, can locate a leaf.
    search(operator["id"], "node")
    matches = page.locator("#search-results [data-result-id]")
    assert matches.count() > 0
    target = page.locator("#search-results [data-result-id]").evaluate_all(
        "nodes => nodes.map(n => n.getAttribute('data-result-id'))"
    )
    assert operator["id"] in target
    for row in matches.all():
        if row.get_attribute("data-result-id") == operator["id"]:
            row.locator("button").first.click()
            break
    ready(operator["id"])
    assert "身份与语义" in page.locator("#detail-content").inner_text()
    for title in ("计算特征", "访存特征", "需求与预算", "运行时对照", "器件适配建议", "依据与限制"):
        assert title in page.locator("#detail-content").inner_text()
    assert "未提供" in page.locator("#detail-content").inner_text()
    if artifact["analysis"] is None:
        assert "尚无资源分析" in status
        assert "尚未提供该指标" in page.locator("#detail-content").inner_text()
    # Tensor endpoint -> node -> storage/alias navigation.
    tensor = artifact["ir"]["tensors"][0]
    search(tensor["id"], "tensor")
    for row in page.locator("#search-results [data-result-id]").all():
        if row.get_attribute("data-result-id") == tensor["id"]:
            row.locator("button").first.click()
            break
    ready(tensor["id"])
    detail = page.locator("#detail-content")
    assert "stored shape" in detail.inner_text()
    assert "累加 dtype" in detail.inner_text()
    detail.get_by_role("button", name=tensor["storage_id"], exact=True).click()
    ready(tensor["storage_id"])
    assert "引用与别名 Tensor" in detail.inner_text()
    orphan_ids = {s["id"] for s in artifact["ir"]["storages"]} - {
        t["storage_id"] for t in artifact["ir"]["tensors"]
    }
    search("", "storage", orphan=True)
    assert f"匹配 {len(orphan_ids)} 项" in page.locator("#search-progress").inner_text()
    if orphan_ids:
        page.locator("#search-results [data-result-id] button").first.click()
        page.wait_for_function(
            "() => document.getElementById('detail-content').textContent"
            ".includes('无 Tensor 引用；模块归属未在契约中表达')"
        )
    # Full search result paging; must not truncate or create one enormous DOM.
    search("", "node")
    assert f"匹配 {len(nodes)} 项" in page.locator("#search-progress").inner_text()
    assert page.locator("#search-results [data-result-id]").count() <= 20
    if len(nodes) > 20:
        before = page.locator("#search-results [data-result-id]").first.get_attribute(
            "data-result-id"
        )
        page.locator("#search-results .pager").get_by_role("button", name="下一组").click()
        page.wait_for_function(
            "before => document.querySelector('#search-results [data-result-id]')"
            ".dataset.resultId !== before",
            arg=before,
        )
    visits = []
    selected = containers[:2]
    if artifact["purpose"] != "synthetic_contract_test":
        selected = [
            n
            for n in nodes
            if n["kind"] == "layer_group" and n["layer_indices"] in ([0], [24], [92])
        ]
        for label in ("KDA", "MLA", "MoE", "AttnRes"):
            selected.append(next(n for n in nodes if n["kind"] == "module" and label in n["label"]))
    for number, node in enumerate(selected):
        start = time.perf_counter()
        descend(node["id"])
        arrows = check_arrows(page)
        assert page.locator("#graph g[data-node-id]").count() <= 200
        visits.append(
            {"id": node["id"], "seconds": round(time.perf_counter() - start, 4), "arrows": arrows}
        )
        if screenshot_dir:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{browser_name}-{number:02}-node.png"
            page.screenshot(path=str(screenshot_dir / filename))
            visits[-1]["node_screenshot"] = filename
        if page.locator("#graph path.edge").count():
            edge = json.loads(page.locator("#graph path.edge title").first.text_content())
            page.locator("#graph path.edge").first.focus()
            page.keyboard.press("Enter")
            page.wait_for_function(
                "() => document.getElementById('detail-title').textContent.startsWith('合并依赖')"
            )
            assert "完整原始关系" in page.locator("#detail-content").inner_text()
            visits[-1]["edge_relation_ids"] = edge["relation_ids"]
            if screenshot_dir:
                filename = f"{browser_name}-{number:02}-edge.png"
                page.screenshot(path=str(screenshot_dir / filename))
                visits[-1]["edge_screenshot"] = filename
    result["visits"] = visits
    version = (artifact["analysis"] or {}).get("formula_version")
    fusion = version == "m2-resource-32-fusion"
    expert_down = fusion or version == "m2-resource-31-expert-down"
    kda_recurrence = expert_down or version == "m2-resource-30-kda-recurrence"
    mla_attention = kda_recurrence or version == "m2-resource-29-mla-attention"
    mla_bmm = mla_attention or version == "m2-resource-28-mla-bmm"
    mla_linear = mla_bmm or version == "m2-resource-27-mla-linear"
    expert_workspace = mla_linear or version == "m2-resource-26-expert-workspace"
    kda_projection = expert_workspace or version == "m2-resource-25-kda-projection-storage"
    ffn_storage = kda_projection or version == "m2-resource-24-ffn-storage"
    projection_storage = ffn_storage or version == "m2-resource-23-moe-projection-storage"
    merge_storage = projection_storage or version == "m2-resource-22-merge-storage"
    address = merge_storage or version == "m2-resource-21-active-addresses"
    if artifact["purpose"] != "synthetic_contract_test":
        if address:
            assert all(n["support"] == "represented" for n in nodes)
            detail_samples = [("node", root + ".decode.metadata.addressing")]
        else:
            detail_samples = [
                ("node", next(n["id"] for n in nodes if n["support"] == "unsupported"))
            ]
        for role in ("state_input", "state_output", "weight"):
            tensor = next((t for t in artifact["ir"]["tensors"] if t["role"] == role), None)
            if tensor:
                detail_samples.append(("tensor", tensor["id"]))
        if orphan_ids:
            detail_samples.append(("storage", sorted(orphan_ids)[0]))
        result["review_details"] = []
        for number, (kind, key) in enumerate(detail_samples):
            inspect(kind, key)
            item = {"kind": kind, "id": key}
            if screenshot_dir:
                filename = f"{browser_name}-detail-{number:02}.png"
                page.screenshot(path=str(screenshot_dir / filename))
                item["screenshot"] = filename
            result["review_details"].append(item)
    counts = address or version == "m2-resource-20-decode-counts"
    activation = counts or version == "m2-resource-17-activation-attention"
    hybrid = activation or version == "m2-resource-14-addressing-consumer"
    weights = hybrid or version == "m2-resource-11-weight-reads"
    output = weights or version == "m2-resource-8-decode-output"
    mla = output or version == "m2-resource-5-mla-projection"
    conv = mla or version == "m2-resource-3-kda-conv"
    if conv or artifact["scenario"]["analysis_plan"].endswith(".kda_baseline_v1"):
        # Delivery checks only: arithmetic is independently tested outside the browser.
        # Inspect classified UI text as well as the lossless machine-readable record.
        state = next(
            s for s in artifact["ir"]["storages"] if s["id"].endswith(".recurrent.storage")
        )
        attention = state["id"].removesuffix(".recurrent.storage")
        recurrence = attention + ".recurrence"
        metrics = {(r["node_id"], r["name"]): r["metric"] for r in artifact["analysis"]["metrics"]}
        samples = [
            ("storage", state["id"], ["总量未知；已知小计", "完整池"]),
            (
                "storage",
                attention + ".convolution.runtime.decode_weight",
                ["0 B", "不分配"],
            ),
            (
                "node",
                recurrence + ".state_float",
                [
                    "state_indices",
                    "6291460 B" if conv else "总量未知；已知小计",
                    "不是 HBM",
                    "region=",
                ],
            ),
            ("node", attention + ".recurrent_write", ["region=", "不是 HBM"]),
            ("node", recurrence + ".update", ["0 B", "融合边界口径下无独立物化/访问"]),
            ("node", root, ["总量未知；已知小计", "完整池"]),
        ]
        if conv:
            convolution = attention + ".convolution"
            descend(convolution)
            result["conv_arrows"] = check_arrows(page)
            assert result["conv_arrows"]["internal"] > 0
            samples.extend(
                [
                    ("node", convolution, ["884740 B", "73728 B"]),
                    ("node", convolution + ".window", ["state_indices", "221188 B"]),
                    ("node", convolution + ".product", ["589824 B", "q_conv1d.weight"]),
                    ("node", convolution + ".input_cast", ["0 B", "无独立副本"]),
                    ("node", attention + ".conv_history_write", ["221184 B", "region="]),
                    ("node", recurrence + ".gate_bias", ["总量未知；已知小计", "raw_g"]),
                ]
            )
            for channel, owner in zip("qkv", ("q_l2.cast", "k_l2.cast", "error"), strict=True):
                for key in (convolution + "." + channel, recurrence + "." + owner):
                    samples.append(("node", key, ["packed_qkv", "24576 B"]))
        kda_count = len(samples)
        result["kda_boundary_checks"] = []
        if mla:
            assert "部分分析" in status and "not_verified" in status
            result["mla_boundary_checks"] = []
            prefix = root + ".decode.layer.003.attention"
            descend(prefix)
            result["mla_arrows"] = check_arrows(page)
            assert result["mla_arrows"]["internal"] > 0
            samples.extend(
                [
                    ("node", prefix, ["总量未知；已知小计", "尚未提供该节点静态映射"]),
                    ("node", prefix + ".cache_append", ["8 B", "INT64"]),
                    ("node", prefix + ".cache_read", ["总量未知；已知小计", "incomplete"]),
                    ("node", prefix + ".latent_values", ["0 B"]),
                    ("node", prefix + ".qk", ["110592 B", "MAC", "FLOPs"]),
                    ("node", prefix + ".pv", ["98496 B"]),
                    ("node", prefix + ".q_absorb", ["6291456 MAC", "12582912 FLOPs", "偏移 0"]),
                    ("node", prefix + ".v_expand", ["12681216 B", "偏移 65536"]),
                    ("storage", prefix + ".kv_b_weight.storage", ["25165824 B", "BF16"]),
                    ("storage", prefix + ".latent_kv.storage", ["总量未知；已知小计"]),
                    ("node", root + ".decode.layer.092.attention.v_expand", ["12681216 B"]),
                ]
            )
        previous_count = len(samples)
        if output:
            result["f04_boundary_checks"] = []
            router = root + ".decode.layer.001.ffn.router."
            final = root + ".decode."
            samples.extend(
                [
                    ("node", attention + ".output_norm.rsqrt", ["384 B", "rstd"]),
                    ("node", attention + ".output_gated", ["24576 B", "原位写回", "copy_"]),
                    (
                        "node",
                        attention + ".output_norm.affine",
                        ["256 B", "共享 BF16"] if weights else ["运行时存储类型未知"],
                    ),
                    ("node", router + "corrected", ["3584 B", "仅用于选择"]),
                    ("node", router + "topk", ["64 B", "较小 ID", "INT32"]),
                    ("node", router + "gather", ["原 sigmoid 分数"]),
                    ("node", router + "runtime_routing", ["64 B", "FP32"]),
                    (
                        "node",
                        final + "output.final_norm.square",
                        ["28672 B", "选行源读"] if activation else ["14336 B", "行选择"],
                    ),
                    (
                        "node",
                        final + "lm_head.projection",
                        ["327680 B", "1174405120 MAC", "2348810240 FLOPs"],
                    ),
                    (
                        "node",
                        final + "logits_processing.unexpanded",
                        ["同址透传", "0 B", "无整行副本"],
                    ),
                    (
                        "node",
                        final + "sampling.argmax",
                        ["328328 B", "1928 B", "胜出 ID", "INT64", "NaN"],
                    ),
                ]
            )
        weight_start = len(samples)
        if weights:
            result["f05_boundary_checks"] = []
            ffn = final + "layer.001.ffn."
            expert = ffn + "selected_experts."
            samples.extend(
                [
                    ("node", root, ["总量未知；已知小计", "额外副本未知"]),
                    ("node", final + "embedding.lookup", ["14336 B", "输入索引读取未知"]),
                    (
                        "storage",
                        "language_model.model.layers.0.self_attention_res_norm.weight.storage",
                        ["14336 B"],
                    ),
                    (
                        "node",
                        ffn + "shared.gate_proj",
                        ["88094720 B" if activation else "88080384 B", "incomplete"],
                    ),
                    ("storage", expert + "w13_weight.storage", ["9865003008 B"]),
                    ("storage", expert + "w13_weight_scale.storage", ["616562688 B"]),
                    ("node", expert + "gate_gather", ["16/896", "93585408 B", "5505024 B", "未知"]),
                    ("node", expert + "up_gather", ["w13_weight_scale", "88080384 B"]),
                    ("node", expert + "down_gather", ["w2_weight_scale", "93585408 B"]),
                    ("node", final + "output.final_norm.affine", ["14336 B", "内部读取未知"]),
                    ("node", final + "lm_head.projection", ["2348824576 B", "14336 B"]),
                ]
            )
        hybrid_start = len(samples)
        if hybrid:
            result["f06_boundary_checks"] = []
            phase = root + ".decode"
            status_tag = "represented" if address else "unsupported"
            samples.extend(
                [
                    ("node", phase, ["null 块", "不计入请求", "整池块数和容量未知"]),
                    ("storage", phase + ".hybrid.kda_padding", ["8478720 B", "页内填充"]),
                    ("storage", phase + ".hybrid.unused_layers", ["19906560 B", "组内空位"]),
                    ("storage", phase + ".hybrid.mla_tail", ["MLA 尾页"]),
                    (
                        "node",
                        phase + ".metadata.addressing",
                        ["有效行", "持久表更新", "incomplete", status_tag],
                    ),
                    (
                        "node",
                        phase + ".layer.003.attention.cache_read",
                        ["input_block_tables", "seq_lens", "incomplete", status_tag],
                    ),
                    (
                        "node",
                        phase + ".layer.092.attention.cache_read",
                        ["input_block_tables", "seq_lens", "incomplete", status_tag],
                    ),
                ]
            )
        activation_start = len(samples)
        if activation:
            mode = artifact["scenario"]["formats_and_conditions"]["mla_sigmoid_case"]["value"]
            assert mode in ("fused", "materialized")
            separate = mode == "materialized"
            result["f07_boundary_checks"] = []
            samples.extend(
                [
                    (
                        "node",
                        phase,
                        ["F07-I04", f"MLA sigmoid = {mode}", "临时峰值和物理流量仍未知"],
                    ),
                    ("node", phase + ".layer.012.pre_ffn.cast_back", ["AttnRes", "无额外复制"]),
                    ("node", phase + ".final_attnres.cast_back", ["143360 B", "28672 B"]),
                    (
                        "node",
                        phase + ".output.final_norm.square",
                        ["runtime.hidden_selection", "索引未计"],
                    ),
                    ("node", expert + "combine", ["114688 B", "7168 B", "无 finalize 复制"]),
                    ("node", ffn + "merge", ["28672 B", "后续消费归 AttnRes"]),
                    ("node", attention + ".q_proj", ["98752 B", "单次读取输入"]),
                    ("node", recurrence + ".beta_sigmoid", ["192 B", "raw_beta"]),
                    (
                        "node",
                        recurrence + ".cast_back",
                        ["runtime.copy_to_core", "24576 B", "49152 B", "incomplete"],
                    ),
                    ("node", prefix + ".q_a_proj", ["4224 B", "与 gate 分开读取输入"]),
                    ("node", prefix + ".g_proj", ["24576 B", "独立 gate 投影"]),
                    (
                        "node",
                        prefix + ".output_sigmoid",
                        ["24576 B", "单独物化 sigmoid", "incomplete"]
                        if separate
                        else ["未注册物化/访问计划", "unknown"],
                    ),
                    (
                        "node",
                        prefix + ".gate_mul",
                        ["49152 B", "读取物化 sigmoid" if separate else "融合 sigmoid"],
                    ),
                    ("node", phase + ".layer.092.attention.o_proj", ["14336 B", "门控后输出投影"]),
                ]
            )
        counts_start = len(samples)
        if counts:
            result["f08_boundary_checks"] = []
            samples.extend(
                [
                    (
                        "node",
                        root,
                        ["分页 KV 逻辑寻址" if address else "F08-I04", "总量未知；已知小计"],
                    ),
                    (
                        "node",
                        router + "topk",
                        ["5584 count", "F-C-COMPARE-2", "128 个填充位置", "64 B", "较小索引"],
                    ),
                    (
                        "node",
                        phase + ".layer.092.ffn.router.topk",
                        ["5584 count", "0 MAC", "0 FLOPs"],
                    ),
                    (
                        "node",
                        prefix + ".query_format",
                        ["identity", "BF16 同型透传", "0 MAC", "0 FLOPs", "0 B"],
                    ),
                    (
                        "node",
                        prefix + ".cache_format",
                        ["identity", "BF16 同型透传", "无独立转换", "0 B"],
                    ),
                    (
                        "node",
                        prefix + ".cache_read",
                        ["paged_kv_read", "24582 count", "F-C-PAGE-1", "V 复用", "incomplete"]
                        if address
                        else ["unsupported", "V 复用", "scale 加载", "incomplete"],
                    ),
                    (
                        "node",
                        phase + ".metadata.addressing",
                        ["active_slot_mapping", "16 count", "F-C-SLOT-1", "长度加法归 length"]
                        if address
                        else ["unsupported", "93 条控制边", "224 条有效字段记录", "不重复计入"],
                    ),
                ]
            )
            for role in ("gate", "up", "down"):
                part = "w2" if role == "down" else "w13 的独立分区"
                samples.extend(
                    [
                        (
                            "node",
                            expert + role + "_format",
                            [
                                "mxfp4_group_decode",
                                part,
                                "176160768 FLOPs",
                                "176160768 count",
                                "F-C-MXFP4-1",
                                "0 MAC",
                                "unknown",
                            ],
                        ),
                        (
                            "tensor",
                            expert + role + "_format.out",
                            ["BF16", "格式解码不涉及累加", part],
                        ),
                        (
                            "tensor",
                            expert + role + "_proj.out",
                            [
                                "MMA 输入 BF16",
                                "累加 FP32",
                                "乘法归 weighted"
                                if role == "down"
                                else "gate/up 合并写入 BF16 缓冲",
                            ],
                        ),
                    ]
                )
        merge_start = len(samples)
        if merge_storage:
            result["f09_boundary_checks"] = []
            for layer in ("001", "011", "092"):
                tid = phase + ".layer." + layer + ".ffn.merge.out"
                samples.extend(
                    [
                        ("tensor", tid, ["BF16", "单份有效载荷", "view"]),
                        ("storage", tid + ".storage", ["14336 B", "F-C-MERGE-1"]),
                    ]
                )
        if projection_storage:
            for layer in ("001", "011", "092"):
                for branch in ("shared.down_proj", "routed_up_proj"):
                    tid = f"{phase}.layer.{layer}.ffn.{branch}.out"
                    samples.extend(
                        [
                            ("tensor", tid, ["BF16 操作数", "库请求 FP32", "内部归约精度未知"]),
                            ("storage", tid + ".storage", ["14336 B", "F-C-MOE-PROJ-1"]),
                        ]
                    )
        if ffn_storage:
            result["ffn_alias_navigation"] = []
            for i in (0, 1, 92):
                prefix = f"{phase}.layer.{i:03d}.ffn."
                pair = prefix + ("shared." if i else "")
                d = 6144 if i else 33792
                sid = pair + "gate_up_proj.out.storage"
                down = prefix + ("routed_down_proj.out" if i else "down_proj.out")
                samples.extend(
                    [
                        ("tensor", pair + "gate_proj.out", ["Gate 前半区", f"[0, {2 * d}) B"]),
                        ("tensor", pair + "up_proj.out", ["Up 后半区", f"[{2 * d}, {4 * d}) B"]),
                        ("storage", sid, [f"{4 * d} B", "F-C-FFN-1", "Gate/Up 共享"]),
                        ("tensor", down, ["独立下投影", "BF16"]),
                        ("storage", down + ".storage", ["7168 B" if i else "14336 B", "F-C-FFN-1"]),
                    ]
                )
                gate, up = pair + "gate_proj.out", pair + "up_proj.out"
                assert inspect("tensor", gate)["storage_id"] == sid
                for dest in (sid, up, sid, gate):
                    detail.locator("details").evaluate_all(
                        "nodes => nodes.forEach(n => n.open = true)"
                    )
                    detail.get_by_role("button", name=dest, exact=True).click()
                    ready(dest)
                result["ffn_alias_navigation"].append(sid)
        projection_widths = {}
        if kda_projection:
            result["kda_projection_navigation"] = []
            for index in (0, 46, 90):
                prefix = f"{phase}.layer.{index:03d}.attention."
                sid = prefix + "in_proj_qkvgfab.out.storage"
                for role, start, end in (
                    ("q", 0, 24576),
                    ("k", 24576, 49152),
                    ("v", 49152, 73728),
                    ("g", 73728, 98304),
                    ("f_a", 98304, 98560),
                    ("b", 98560, 98752),
                    ("f_b", 0, 24576),
                    ("o", 0, 14336),
                ):
                    tid = prefix + role + "_proj.out"
                    projection_widths[tid] = (end - start) // 2
                    samples.append(("tensor", tid, [f"[{start}, {end}) B", "BF16"]))
                fb = prefix + "f_b_proj.out.storage"
                for storage, size in [
                    (sid, 98752),
                    (fb, 24576),
                    (prefix + "o_proj.out.storage", 14336),
                ]:
                    samples.append(("storage", storage, [f"{size} B", "F-C-KDA-PROJ-1"]))
                for src, storage, peer in [
                    ("f_a_proj", sid, "b_proj"),
                    ("g_proj", sid, "output_gate_heads"),
                    ("f_b_proj", fb, "gate_heads"),
                ]:
                    src_id = prefix + src + ".out"
                    peer_id = prefix + peer + ".out"
                    assert inspect("tensor", src_id)["storage_id"] == storage
                    for target in (storage, peer_id, storage, src_id):
                        detail.locator("details").evaluate_all(
                            "nodes => nodes.forEach(n => n.open = true)"
                        )
                        detail.get_by_role("button", name=target, exact=True).click()
                        ready(target)
                    result["kda_projection_navigation"].append([src_id, storage, peer_id])
        if expert_workspace:
            result["expert_workspace_navigation"] = []
            for index in (1, 11, 92):
                base = f"{phase}.layer.{index:03d}.ffn.selected_experts."
                gate, up = base + "gate_proj.out", base + "up_proj.out"
                sid = base + "gate_up_proj.out.storage"
                for tid, offset in [(gate, 0), (up, 6144)]:
                    samples.append(
                        (
                            "tensor",
                            tid,
                            [
                                "非连续视图",
                                "行跨度 12288 B",
                                f"[{offset}, {offset + 6144}) B",
                                f"[{offset + 184320}, {offset + 190464}) B",
                                "复用前 114688 B",
                            ],
                        )
                    )
                samples.append(("storage", sid, ["196608 B", "F-C-EXPERT-PROJ-1", "总峰值未知"]))
                assert inspect("tensor", gate)["storage_id"] == sid
                for target in (sid, up, sid, gate):
                    detail.locator("details").evaluate_all(
                        "nodes => nodes.forEach(n => n.open = true)"
                    )
                    detail.get_by_role("button", name=target, exact=True).click()
                    ready(target)
                result["expert_workspace_navigation"].append([gate, sid, up])
        mla_shapes = {}
        if mla_linear:
            result["mla_linear_navigation"] = []
            for i in ("003", "091", "092"):
                base = f"{phase}.layer.{i}.attention."
                qkv = base + "fused_qkv_a_proj.out.storage"
                q = base + "q_b_proj.out.storage"
                for role, rows, width, start, stride in [
                    ("q_a_proj", 1, 1536, 0, 4224),
                    ("kv_a_proj", 1, 576, 3072, 4224),
                    ("kv_latent", 1, 512, 3072, 4224),
                    ("kv_shared", 1, 64, 4096, 4224),
                    ("q_heads", 96, 192, 0, 384),
                    ("q_nope", 96, 128, 0, 384),
                    ("q_shared", 96, 64, 256, 384),
                ]:
                    tid = base + role + ".out"
                    mla_shapes[tid] = ([rows, width], qkv if rows == 1 else q)
                    last = start + (rows - 1) * stride
                    samples.append(
                        (
                            "tensor",
                            tid,
                            [
                                f"行跨度 {stride} B",
                                f"首行 [{start}, {start + width * 2}) B",
                                f"末行 [{last}, {last + width * 2}) B",
                            ],
                        )
                    )
                for sid, size in [
                    (qkv, 4224),
                    (q, 36864),
                    (base + "g_proj.out.storage", 24576),
                    (base + "o_proj.out.storage", 14336),
                ]:
                    samples.append(("storage", sid, [f"{size} B", "F-C-MLA-LINEAR-1"]))
                for src, sid, peer in [("q_a_proj", qkv, "kv_shared"), ("q_nope", q, "q_shared")]:
                    first = base + src + ".out"
                    second = base + peer + ".out"
                    assert inspect("tensor", first)["storage_id"] == sid
                    for target in (sid, second, sid, first):
                        detail.locator("details").evaluate_all(
                            "nodes => nodes.forEach(n => n.open = true)"
                        )
                        detail.get_by_role("button", name=target, exact=True).click()
                        ready(target)
                    result["mla_linear_navigation"].append([first, sid, second])
        if mla_bmm:
            result["mla_bmm_navigation"] = []
            for i in ("003", "091", "092"):
                base = f"{phase}.layer.{i}.attention."
                qid = base + "q_absorb.out"
                vid = base + "v_expand.out"
                flat = base + "flatten.out"
                sid = vid + ".storage"
                samples.extend(
                    [
                        (
                            "tensor",
                            qid,
                            ["调用 [96,1,512]", "输入头跨度 384 B", "输出头跨度 1024 B"],
                        ),
                        ("tensor", vid, ["调用 [96,1,128]", "不读 LSE", "预分配 attn_out"]),
                        ("tensor", flat, ["共享", "24576 B"]),
                        ("storage", qid + ".storage", ["98304 B", "F-C-MLA-BMM-1"]),
                        ("storage", sid, ["24576 B", "F-C-MLA-BMM-1"]),
                    ]
                )
                mla_shapes[qid] = ([96, 512], qid + ".storage")
                mla_shapes[vid] = ([96, 128], sid)
                mla_shapes[flat] = ([1, 12288], sid)
                assert inspect("tensor", vid)["storage_id"] == sid
                for target in (sid, flat, sid, vid):
                    detail.locator("details").evaluate_all(
                        "nodes => nodes.forEach(n => n.open = true)"
                    )
                    detail.get_by_role("button", name=target, exact=True).click()
                    ready(target)
                result["mla_bmm_navigation"].append([vid, sid, flat])
        if mla_attention:
            for i in ("003", "091", "092"):
                base = f"{phase}.layer.{i}.attention."
                qk = base + "qk.out"
                pv = base + "pv.out"
                samples.extend(
                    [
                        ("tensor", qk, ["完整分数矩阵未独立写出", "片上用量与溢出未知"]),
                        ("storage", qk + ".storage", ["未知", "完整分数矩阵未独立写出"]),
                        (
                            "tensor",
                            pv,
                            ["BF16 latent O 98304 B", "独立 LSE 192 B", "V 扩展只读 O 和权重"],
                        ),
                        ("storage", pv + ".storage", ["98304 B", "F-C-MLA-ATTENTION-1"]),
                    ]
                )
                mla_shapes[pv] = ([1, 96, 512], pv + ".storage")
        if kda_recurrence:
            for i in ("000", "045", "090"):
                base = f"{phase}.layer.{i}.attention."
                r = base + "recurrence."
                for role, label in (("prediction", "更新前预测"), ("readout", "更新后读出")):
                    tid = r + role + ".out"
                    samples.append(("tensor", tid, [label, "未独立写出", "tl.sum"]))
                    samples.append(("storage", tid + ".storage", [label, "未知", "溢出未知"]))
                samples.extend(
                    [
                        ("node", base + "recurrent_write", ["region=", "6291456 B"]),
                        ("node", r + "cast_back", ["runtime.copy_to_core", "49152 B"]),
                    ]
                )
        if expert_down:
            for i in ("001", "046", "092"):
                base = f"{phase}.layer.{i}.ffn.selected_experts."
                samples.extend(
                    [
                        ("tensor", base + "down_proj.out", ["加权前投影", "未独立写出"]),
                        ("storage", base + "down_proj.out.storage", ["未知", "写小计 114688 B"]),
                        ("tensor", base + "weight_view.out", ["FP32"]),
                        (
                            "tensor",
                            base + "weighted.out",
                            ["复用 workspace2", "写入已归 down_proj"],
                        ),
                        (
                            "storage",
                            base + "weighted.out.storage",
                            ["114688 B", "F-C-EXPERT-WEIGHTED-1"],
                        ),
                        ("tensor", base + "combine.out", ["FP32 累加", "控制依赖"]),
                        (
                            "storage",
                            base + "combine.out.storage",
                            ["7168 B", "F-C-EXPERT-COMBINE-1"],
                        ),
                        ("node", base + "down_proj", ["98304 B", "114688 B"]),
                        ("node", base + "weighted", ["未知"]),
                        ("node", base + "combine", ["114688 B", "7168 B", "无 finalize 复制"]),
                    ]
                )
        fusion_shapes = {}
        if fusion:
            for suffix, terms, rows, width in [
                ("layer.000.pre_attention", ["首层 native", "28672 B"], 1, 7168),
                ("layer.012.pre_attention", ["1 个历史块", "43008 B"], 1, 7168),
                ("layer.012.pre_ffn", ["前缀引用替换", "2 个历史块"], 1, 7168),
                ("final_attnres", ["8 个历史块", "143360 B"], 1, 7168),
                ("layer.000.ffn.situ", ["Gate/Up", "67584 B"], 1, 33792),
                ("layer.012.ffn.shared.situ", ["Gate/Up", "12288 B"], 1, 6144),
                ("layer.092.ffn.selected_experts.situ", ["复用 workspace13", "98304 B"], 16, 3072),
            ]:
                key = phase + "." + suffix + ".cast_back"
                tid = key + ".out"
                fusion_shapes[tid] = [rows, width]
                amount = f"{2 * rows * width} B"
                rule = "F-C-SITU-1" if suffix.endswith("situ") else "F-C-ATTNRES-1"
                samples.extend(
                    [
                        ("tensor", tid, terms),
                        ("storage", tid + ".storage", [amount, rule]),
                        ("node", key, [amount]),
                    ]
                )
            for suffix, term in [
                ("layer.000.pre_attention.prefix_only", "融合内部视图"),
                ("layer.012.pre_attention.score_product", "保留权重读取 14336 B"),
                ("layer.012.pre_attention.weights_view", "融合内部视图"),
                ("layer.012.attention_prefix.reset", "前缀引用替换"),
                ("layer.012.block_write.copy", "保存更新后的前缀"),
                ("layer.092.residual.add", "final_attnres.cast_back"),
                ("layer.000.ffn.situ.gate_mul", "融合内部计算"),
                ("layer.012.ffn.shared.situ.up_float", "融合内部计算"),
                ("layer.092.ffn.selected_experts.situ.multiply", "融合内部计算"),
            ]:
                tid = phase + "." + suffix + ".out"
                fusion_shapes[tid] = None
                samples.append(("tensor", tid, [term, "激活读写归"]))
        for number, (kind, key, expected) in enumerate(samples):
            family = "kda" if number < kda_count else "mla"
            if number >= previous_count:
                family = "f05" if number >= weight_start else "f04"
            if number >= hybrid_start:
                family = "f06"
            if number >= activation_start:
                family = "f07"
            if number >= counts_start:
                family = "f08"
            if number >= merge_start:
                family = "f09"
            shown = inspect(kind, key)
            content = page.locator("#detail-content")
            content.locator("details").evaluate_all("nodes => nodes.forEach(n => n.open = true)")
            text = content.inner_text()
            for value in expected:
                assert value in text, (key, value)
            if kind == "node":
                for name in ("resident_capacity", "logical_read", "logical_write"):
                    metric = metrics[(key, name)]
                    shown_metric = next(r["metric"] for r in shown["metrics"] if r["name"] == name)
                    for field in ("value", "known_subtotal"):
                        value = metric[field]
                        assert shown_metric[field] == (None if value is None else str(value))
                        if value is not None:
                            assert f"{value} B" in text, (key, name)
                    assert shown_metric["status"] == metric["status"]
                if family == "f08":
                    actual = {r["name"]: r["metric"] for r in shown["metrics"]}
                    for name in ("macs", "flops", "special_operations"):
                        original = metrics.get((key, name))
                        if original is None:
                            assert name not in actual
                            continue
                        value = original["value"]
                        assert actual[name]["value"] == (None if value is None else str(value))
                        assert actual[name]["status"] == original["status"]
                        assert actual[name]["formula_ref"] == original["formula_ref"]
            elif (
                expert_workspace
                and kind == "tensor"
                and key.endswith(
                    (".selected_experts.gate_proj.out", ".selected_experts.up_proj.out")
                )
            ):
                assert shown["storage_dtype"]["value"] == shown["compute_dtype"]["value"] == "BF16"
                assert shown["accumulation_dtype"]["value"] == "FP32"
                assert list(map(int, shown["stored_shape"]["value"])) == [16, 3072]
                assert shown["storage_id"] == key.rsplit(".", 2)[0] + ".gate_up_proj.out.storage"
            elif (
                kda_recurrence
                and kind == "tensor"
                and key.endswith((".recurrence.prediction.out", ".recurrence.readout.out"))
            ):
                assert (
                    shown["storage_id"] == key + ".storage"
                    and shown["compute_dtype"]["value"] == "FP32"
                )
                for field in ("storage_dtype", "stored_shape", "accumulation_dtype"):
                    assert shown[field]["value"] is None
            elif (
                kda_recurrence
                and kind == "storage"
                and key.endswith(
                    (".recurrence.prediction.out.storage", ".recurrence.readout.out.storage")
                )
            ):
                cap = shown["storage"]["capacity"]
                assert cap["status"] == "unknown" and cap["value"] is None
            elif mla_attention and kind == "tensor" and key.endswith(".attention.qk.out"):
                assert shown["storage_id"] == key + ".storage"
                for field in (
                    "storage_dtype",
                    "stored_shape",
                    "compute_dtype",
                    "accumulation_dtype",
                ):
                    assert shown[field]["value"] is None
            elif mla_attention and kind == "storage" and key.endswith(".attention.qk.out.storage"):
                cap = shown["storage"]["capacity"]
                assert cap["status"] == "unknown" and cap["value"] is None
            elif kind == "tensor" and key in mla_shapes:
                shape, sid = mla_shapes[key]
                assert list(map(int, shown["stored_shape"]["value"])) == shape
                assert shown["storage_id"] == sid and shown["storage_dtype"]["value"] == "BF16"
            elif (
                expert_down
                and kind == "tensor"
                and key.endswith(".selected_experts.weight_view.out")
            ):
                assert shown["storage_dtype"]["value"] == "FP32"
                assert (
                    shown["storage_id"]
                    == key.split("selected_experts.")[0] + "router.runtime_routing.out.storage"
                )
            elif (
                expert_down and kind == "tensor" and key.endswith(".selected_experts.down_proj.out")
            ):
                assert shown["storage_dtype"]["value"] is shown["stored_shape"]["value"] is None
                assert (
                    shown["compute_dtype"]["value"] == "BF16"
                    and shown["accumulation_dtype"]["value"] == "FP32"
                )
            elif (
                expert_down
                and kind == "storage"
                and key.endswith(".selected_experts.down_proj.out.storage")
            ):
                cap = shown["storage"]["capacity"]
                assert cap["status"] == "unknown" and cap["value"] is None
            elif (
                expert_down
                and kind == "tensor"
                and key.endswith(
                    (".selected_experts.weighted.out", ".selected_experts.combine.out")
                )
            ):
                combined = key.endswith(".combine.out")
                assert list(map(int, shown["stored_shape"]["value"])) == [
                    1 if combined else 16,
                    3584,
                ]
                assert (
                    shown["storage_id"] == key + ".storage"
                    and shown["storage_dtype"]["value"] == "BF16"
                )
                assert shown["compute_dtype"]["value"] == (None if combined else "BF16")
                assert shown["accumulation_dtype"]["value"] == ("FP32" if combined else None)
            elif kind == "tensor" and key in fusion_shapes:
                shape = fusion_shapes[key]
                if shape:
                    assert shown["storage_dtype"]["value"] == "BF16"
                    assert list(map(int, shown["stored_shape"]["value"])) == shape
                else:
                    assert shown["storage_dtype"]["value"] is shown["stored_shape"]["value"] is None
                sid = key.replace(".weights_view.out", ".softmax.divide.out") + ".storage"
                assert shown["storage_id"] == sid
            elif kind == "tensor" and family == "f09":
                assert shown["storage_dtype"]["value"] == "BF16"
                width = projection_widths.get(key, 7168)
                if key.endswith(".routed_down_proj.out"):
                    width = 3584
                elif key.endswith((".gate_proj.out", ".up_proj.out")):
                    width = 6144 if ".shared." in key else 33792
                assert list(map(int, shown["stored_shape"]["value"])) == [1, width]
                assert (
                    shown["compute_dtype"]["value"] is shown["accumulation_dtype"]["value"] is None
                )
            elif kind == "tensor":
                assert shown["compute_dtype"]["value"] == "BF16"
                assert shown["accumulation_dtype"]["value"] == (
                    "FP32" if key.endswith("_proj.out") else None
                )
                assert shown["storage_dtype"]["value"] is None
                assert shown["stored_shape"]["value"] is None
            else:
                assert shown["storage"]["capacity"]["status"] in {"known", "incomplete"}
                if family == "f06":
                    source = next(s for s in artifact["ir"]["storages"] if s["id"] == key)
                    value = source["capacity"]["value"]
                    assert shown["storage"]["capacity"]["value"] == str(value)
                    assert f"{value} B" in text
            item = {"kind": kind, "id": key, "checked_text": expected}
            if screenshot_dir:
                filename = f"{browser_name}-{family}-{number:02}.png"
                content.screenshot(path=str(screenshot_dir / filename))
                item["screenshot"] = filename
            result[family + "_boundary_checks"].append(item)
        assert artifact["runtime_bindings"] == []
    if (artifact["analysis"] or {}).get("formula_version") == "synthetic-ui-test":
        # Independent expected values, not derived by parsing the rendered metric JSON.
        inspect("node", "matmul")
        text = page.locator("#detail-content").inner_text()
        for expected in (
            "9007199254740993 FLOPs",
            "0 FLOPs",
            "0 MAC",
            "BF16",
            "FP32",
            "总量未知；已知小计 0 B",
            "未知；合成缺口",
            "尚不支持；合成缺口",
            "0.000125 s",
            "synthetic_collective",
            "未知：合成未知条件",
        ):
            assert expected in text, expected
        # Nested binding/evidence lists must render even while their row is in a fragment.
        binding = (
            page.locator("#detail-content section")
            .filter(has=page.get_by_role("heading", name="直接绑定", exact=True))
            .last
        )
        assert binding.get_by_role("button", name="不支持 <script>", exact=False).count() == 1
        assert "假设" in binding.inner_text()
        inspect("tensor", "scalar-inner")
        assert "[]" in page.locator("#detail-content").inner_text()
        inspect("tensor", "w")
        assert "未知：合成未知逻辑形状" in page.locator("#detail-content").inner_text()
        inspect("tensor", "x")
        assert "[1, 9007199254740993]" in page.locator("#detail-content").inner_text()
        assert "不添加下一步回边" in page.locator("#detail-content").inner_text()
        inspect("node", "op-000")
        assert page.locator("#detail-content script, #detail-content img").count() == 0
        assert '<script>alert("x")</script>' in page.locator("#detail-content").inner_text()
        links = page.locator("#detail-content a").evaluate_all(
            "nodes => nodes.map(n => ({href: n.href, target: n.target, rel: n.rel}))"
        )
        assert links == [
            {
                "href": "https://example.invalid/reference",
                "target": "_blank",
                "rel": "noopener noreferrer",
            }
        ]
        assert "10.125" in page.locator("#scenario-summary").inner_text()
        descend("linear")
        assert page.locator("#graph g[data-node-id]").count() == 200
        page.locator("#next").click()
        page.wait_for_function(
            "() => document.getElementById('page-label').textContent === '第 2 / 2 页'"
        )
        assert page.locator("#graph g[data-node-id]").count() == 26
        check_arrows(page)
        page.locator("#previous").click()
        page.wait_for_function(
            "() => document.getElementById('page-label').textContent === '第 1 / 2 页'"
        )
        control = page.locator("#graph path.edge.control").first
        control.focus()
        page.keyboard.press("Enter")
        page.wait_for_function(
            "() => document.getElementById('detail-content').textContent.includes('合成跨页控制')"
        )
        assert "scalar-inner" not in page.locator("#detail-content").inner_text()
        data = page.locator("#graph path.edge.data").first
        data.focus()
        page.keyboard.press("Enter")
        page.wait_for_function(
            "() => document.getElementById('detail-content').textContent.includes('逻辑 shape')"
        )
        result["boundary_checks"] = [
            "exact_integers",
            "precision_and_status",
            "nested_binding_evidence",
            "scalar_unknown_shape",
            "alias",
            "injection_as_text",
            "unsafe_links_not_activated",
            "noninteger_target_rate",
            "graph_pagination",
            "cross_page_control",
            "nested_edge_tensors",
        ]
    # Drawer is a responsive presentation of the same detail, with keyboard close and focus return.
    page.set_viewport_size({"width": 680, "height": 900})
    page.keyboard.press("Escape")
    page.locator("#show-details").click()
    assert page.locator("#close-details").evaluate("node => document.activeElement === node")
    page.keyboard.press("Escape")
    assert not page.locator("#detail-panel").is_visible()
    page.locator("#show-details").click()
    assert page.locator("#detail-panel").is_visible()
    if screenshot_dir:
        page.screenshot(path=str(screenshot_dir / f"{browser_name}-narrow.png"))
    page.keyboard.press("Escape")
    page.set_viewport_size({"width": 1600, "height": 1000})
    page.locator("#report-info").click()
    assert "输入 SHA-256" in page.locator("#detail-content").inner_text()
    assert "export_manifest.json" in page.locator("#detail-content").inner_text()
    result["functional_checks"] = [
        "keyboard_selection",
        "descend",
        "layer_jump",
        "tree",
        "breadcrumbs",
        "zoom",
        "fit_and_reset",
        "history",
        "filter_preserves_metrics",
        "search_and_paging",
        "tensor_storage_links",
        "orphan_storage",
        "classified_details",
        "edge_relations",
        "responsive_drawer",
        "report_info",
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", type=Path)
    parser.add_argument("--browser", required=True, choices=["chromium", "firefox"])
    parser.add_argument("--url", help="optional loopback report URL; default copies HTML offline")
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    artifact = json.loads((args.report_dir / "analysis.json").read_text())
    if args.url and urlsplit(args.url).hostname not in ("127.0.0.1", "localhost"):
        parser.error("only loopback HTTP URLs are accepted")
    with tempfile.TemporaryDirectory(prefix="m3b-browser-") as temporary, sync_playwright() as p:
        copied = Path(temporary) / "report.html"
        shutil.copyfile(args.report_dir / "report.html", copied)
        options = {"headless": True, "downloads_path": str(Path(temporary) / "downloads")}
        if args.browser == "chromium":
            options["channel"] = "chromium"
        browser = getattr(p, args.browser).launch(**options)
        context = browser.new_context(
            offline=not args.url, viewport={"width": 1600, "height": 1000}
        )
        page = context.new_page()
        errors, external = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "console",
            lambda message: errors.append(message.text) if message.type == "error" else None,
        )
        origin = urlsplit(args.url).netloc if args.url else None
        page.on(
            "request",
            lambda request: external.append(request.url)
            if request.url.startswith(("http:", "https:"))
            and urlsplit(request.url).netloc != origin
            else None,
        )
        start = time.perf_counter()
        page.goto(args.url or copied.as_uri(), timeout=120000)
        page.wait_for_function(
            "() => document.getElementById('status').textContent.includes('M3 B 已加载')",
            timeout=120000,
        )
        if page.locator("#mode-engineer").is_visible():
            page.locator("#mode-engineer").click()
            page.wait_for_selector("#workspace", state="visible")
        result = {
            "browser": args.browser,
            "browser_version": browser.version,
            "html_sha256": digest(args.report_dir / "report.html"),
            "mode": "http" if args.url else "file",
            "startup_seconds": round(time.perf_counter() - start, 4),
            "visual_acceptance": "requires_human_review",
        }
        try:
            result.update(exercise(page, artifact, args.screenshots, args.browser))
        except Exception:
            print(
                json.dumps(
                    {
                        "url": page.url,
                        "status": page.locator("#status").text_content(),
                        "search": page.locator("#search-progress").text_content(),
                        "errors": errors,
                        "external": external,
                    },
                    ensure_ascii=False,
                )
            )
            raise
        assert not errors, errors
        assert not external, external
        result.update(status="interaction_checks_passed", errors=errors, external_requests=external)
        browser.close()
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with args.result_json.open("x", encoding="utf-8") as stream:
        stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
