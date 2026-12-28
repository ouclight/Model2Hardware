# M3-D10 教学报告综合验收

2026-12-28　技术验收通过。人工图审和新手试用待完成，M3 尚未关闭。

## 给审阅人

本轮沿用 D09 定稿，未修改报告。下载 [融合案离线报告](https://github.com/ouclight/zeus3_sim_analysis/blob/master/model2hardware/M3-D09-kimi3-v20-fused-d054e1f1.html) 后在浏览器中打开。在开发仓库中对应 `outputs/m3d09/final/fused/report.html`。

| 检查路径 | 请判断 |
|---|---|
| 首页五步 → 查看 93 层结构 | 能否区分一次生成与经过一层，能否找到第 92 和 93 层 |
| 第 2 层 → 看 Q 投影怎么算 | 能否从手算理解真实投影，区分逻辑形状、存储形状和未知计算精度 |
| 第 1、2、13 层 → AttnRes | 能否区分首次跳过打分、普通累加、保存跨层块后重置 |
| 第 2、4 层 → 看本层数据 | 能否区分权重视图、跨层块、跨步状态和本步激活 |
| 第 2 层 → 播放本层 → 第 5 步 | 共享与路由分支是否清晰，暂停和回看是否自然 |
| 首页 → 对比上下文长度 | 能否区分有效容量和逻辑访问，辨认已知小计、未知总量和样本范围 |
| 工程跳转、返回和窄屏 | 标签、箭头和文字是否遮挡，选中层是否易找，抽屉是否容易关闭 |

D01、D03、D04 已有通过记录。[D02 绑定文档](https://github.com/ouclight/zeus3_sim_analysis/blob/master/model2hardware/M3-D02-learning-bindings-a30f12d2.md)（a30f12d2）与 D05～D09 报告仍待确认。若要整组签核，请明确覆盖的报告版本。当前 D09 的技术核验不替代旧版本目检。

| 待审版本 | 融合案 HTML 的 SHA-256 前缀 |
|---|---|
| D05 算子详情 | 027a1c3d |
| D06 模块讲解 | 4a577e55 |
| D07 数据分类 | c4d9146b |
| D08 播放 | f9990d07 |
| D09 上下文对比 | d054e1f1 |

## 给试用主持人

1. 选一位未参与开发、学过基础矩阵乘法的应届毕业生。只提供 D09 融合报告，不提前展示本清单、评分表或答案。
2. 请对方独立探索 30 分钟，记录卡住的位置和必要提示。关闭报告后再逐题口述。
3. 主持人打开随附的 D10 试用记录 HTML，按 D01 的十题逐项评分，等义表述可得分。记录原始回答要点，区分独立回答与提示后回答。建议达到 8/10。若未达到，按失分问题定位需要改进的页面，修改后用新版本复验。
4. 完成后勾选试用确认并下载 JSON。请保留匿名记录，不需要姓名、单位或联系方式。将分数、困惑位置及提示情况反馈给开发者。评分表未收集真实试用数据，模拟输入仅检查表单逻辑。

## 技术验收范围

| 项目 | 结果 |
|---|---|
| 两案重建 | 分别从 7 份固定输入重建，HTML、分析 JSON、节点 CSV、导出清单、对比 JSON 共 10 个文件与 D09 定稿逐字节一致 |
| D02 绑定与工程数据 | 每案 233 个章节、98422 条指标。分析 JSON、CSV 同时与 v20 基准一致 |
| D03～D05 | 五步首页、93 层、69 个 KDA 查询投影入口。代表层详情、计算示例及精度原因交互抽查通过 |
| D06～D08 | 每案 3827 处专项引用、18954 条张量分类、373 条播放路径与 4401 处算子引用 |
| D09 | 每案 63 项指标对账，7 个历史长度，下载字节一致 |
| 离线回归 | Chromium 141.0.7390.37 与 Firefox 142.0.1 各覆盖两案和 9 组测试，共 36 组。每个浏览器与方案组合各核对 301 项工程边界 |
| 新手试用 | 待真人完成。技术回归不能判断易学性 |

两案均保留 partial 和 not_verified。数值验证对应现有分析口径。播放间隔不代表硬件时延。单独物化案只做技术核验。

| 报告 | HTML SHA-256 |
|---|---|
| 融合 | d054e1f17e6082a08a663377792e3dbcaa7bce0c9e9ca6b11e2c6d296c44e1d7 |
| 单独物化 | bfd82895cd20edd08940a33b707076cd8eff75a301774c0a30aec4e6dc409909 |

## 开发复验

在项目根目录执行。用新的输出目录，保留 D09 和历史回执。将 B 设置为已安装 Chromium、Firefox 对应的隔离 Playwright 环境的 Python 路径。若使用自定义浏览器目录，请同时设置 PLAYWRIGHT_BROWSERS_PATH。

```bash
set -e
R=outputs/m2f09/v20
D=outputs/m3d09/final
T=outputs/m3d10/replay
P=.venv/bin/python
mkdir -p "$T/audits" "$T/rebuild"
for m in fused materialized; do
  "$P" evals/m3/export_history.py "$R" "$m" "$T/rebuild"
  "$P" evals/m3/audit_delivery.py "$T/rebuild/$m" --output "$T/rebuild/$m-delivery.json"
  "$P" evals/m3/audit_lessons.py "$D/$m/analysis.json" > "$T/audits/lessons-$m.json"
  for s in modules data playback; do
    "$P" "evals/m3/audit_$s.py" "$D/$m" > "$T/audits/$s-$m.json"
  done
  "$P" evals/m3/audit_history.py "$R" "$D/$m" > "$T/audits/history-$m.json"
done
"$B" evals/m3/browser_d10.py "$D" "$T/browser" outputs/m0/kimi3-c7945ea0/layers.csv
"$B" evals/m3/browser_trial.py
PYTHONPATH=evals/m2 "$P" -m evals.m3.accept_d10 "$R" "$D" "$T" > "$T/acceptance.json"
```

本次技术回执在 `outputs/m3d10/acceptance.json`。校验脚本固定 D09 定稿摘要，仅汇总技术结论。人工审阅和试用结果须独立登记。
