# UI 优化分支交接

日期：2026-12-08（以仓库最新提交时间线为准）。状态：**已合并到 `main`（PR #1，`fe59aed`）；P0 + P1（竖向、模块边、圆角弯折箭头、复杂绕障、边聚合、层类型、窄屏、可调三栏、分组概览/折叠、详情折叠、选中浅底）+ 选中框修复已导出并通过工程/数据审计；人工图审仍待 Reviewer，`previews/` 未更新。**

本文件记录 UI 优化工作的范围、实现与合并结果，便于在 `main` 上继续做 M2 的同事理解边界、避免冲突；UI 合并不等于模型数值验收。

## 分支与基线

| 项目 | 值 |
| --- | --- |
| 分支 | `feat/m3-ui-optimization`（已合并，可删除） |
| 创建基线 | 本地 `main` = `8f37b12b4f20f3a8623aa34fe75c746df6532a55` |
| 远端同步 | 2026-12-07 通过 `gnp` 推送分支；2026-12-08 `gnp fetch` 取得 `origin/main` = `52642e1`（M2 C7/8/9/10）并合入分支 |
| 合并结果 | PR #1 → `main` = `fe59aed`「Merge pull request #1 from ouclight/feat/m3-ui-optimization」；合并后 `main` 与分支树完全相同 |
| `main` 状态 | UI 改动已进入 `main`；后续改动按普通分支 + PR 流程 |
| 预览 | `previews/kimi3-decode.html` 仍是旧 M3（`887352aa…`），未自动替换 |

## 目标与非目标

目标（来自用户反馈）：

- **A：图太乱、密集边不可读**；
- **B：视觉风格土、信息层级弱**。

参考页面：`https://pro.byhand.ai/d/qwen4-35b-a3b?code=pytorch&einsum=no&fit=open`。已实际分析其 `DiagramView`、CSS 设计令牌与图/视口数据模型，可借鉴：

- 分组/块优先，可折叠（`block` / `group` / `collapse`）；
- 节点类型 `tensor/op/call/loop`、边类型 `slice/stack/carry/last` 的显式区分；
- 焦点/追踪模式（`hot` / `lit` / `tracing` / `following`）；
- 浮动缩放 pill（`− 100% +`、`+/-/0`、Ctrl+wheel、pinch）；
- 全屏图模式（`diagram-alone`）；
- 论文方向切换（bottom-up）；
- 设计令牌（颜色/字号/圆角/间距）、模块族颜色、IBM Plex 风格字体、light/dark；
- 显式错误/草稿状态（`bh-failed` / `draft` / `problem`）。

不直接照搬：黄色主色、代码/图 split、稀疏图密度、把分组汇总成数值、外部字体/框架。

非目标：

- 不重算资源、不修改 Artifact/JSON/CSV/指标；
- 不合并 C4 审计值、不隐藏 unknown/unsupported/incomplete；
- 不修改产品 schema/CLI/依赖/锁文件/CI；
- 不自动更新 `previews/`；
- 不引入 React/D3/CDN/远程字体；
- 不做 Prefill、Profiling、硬件选型或时延预测。

## 文件所有权

**可以改：**

- `src/model2hardware/_report_ui.py`
- `src/model2hardware/_report_assets.py`
- `src/model2hardware/presentation.py`（仅展示索引/布局，需在提交说明中单独标注）
- `tests/test_report_ui.py`、`tests/test_presentation.py`、`tests/test_report_bundle.py`
- `evals/m3/browser_interaction.py`
- `docs/M3B_INTERACTION_SPEC.md`、`docs/M3C_ACCEPTANCE.md`、`docs/M3C_REVIEW_GUIDE.md`
- 本文件与 `AI_WORKLOG.md`

**不要改：**

- `contracts.py`、`kimi3.py`、`kimi3_ops.py`
- `resource_analysis.py`、`resource_rules.py`
- `runtime_*.py`、`weight_binding.py`、`scenarios.py`、`snapshots.py`
- `cli.py`（UI 优化不需要改产品 CLI）
- `pyproject.toml`、`Makefile`、CI、`previews/`

数据不变承诺：旧 C3/C4/M3 JSON/CSV/HTML 与 M1 Schema 必须保持字节兼容；UI 只改变展示与交互，不改变分析数值。

## 设计方向（已确认：浅色专业仪表盘）

用户于 2026-12-07 采纳建议，选择**浅色专业仪表盘 + 分层图 + 焦点模式**。

- 背景 `#F6F8FB`、白色面板、深色文字、细线、轻阴影；
- 主色蓝/青，琥珀仅用于选中/警告；
- 状态色 known / incomplete / unknown / unsupported；
- 模块族色：KDA / MLA / MoE / AttnRes / Norm / 输出；
- 12px 卡片、pill 控件、8px 间距网格；
- 系统字体 + 等宽数字/ID，不引入外部字体；
- 顶部轻量摘要条，不做大面积深色 header。

备选（深色技术风、高密度紧凑风、保持现有配色只改布局）保留，但当前不实施；P0 已按浅色方向开始。

## 工作包

### P0（先做，低风险）

- 设计令牌与状态/族色；
- 顶部摘要卡（节点/Tensor/storage/unsupported/根小计）；
- 节点卡片：kind/族色、状态徽章、指标迷你条；
- 浮动缩放 pill、快捷键、全屏图；
- 详情摘要 + 折叠；
- 边图例/过滤 chips。

### P1（第二批）

- 分组概览 + 折叠（层类型/模块组，仅导航，不合成指标）；
- 焦点/追踪模式；
- 边聚合 + 完整依赖列表；
- 论文方向切换；
- 小地图；
- 分层布局 + 正交边路由（单独评审、单独图审）。

## P0 第一批实现（2026-12-07）

已修改 `src/model2hardware/_report_ui.py`：

- 浅色专业设计令牌（背景/表面/文字/线/强调/状态/模块族色）；
- 顶部白底摘要条 + `#summary-cards`：节点、Tensor、Storage、指标、unsupported、根 FLOPs/驻留/读/写；
- 节点卡片：`node-card` / `node-stripe` / `node-status`，按 kind/模块族色/支持状态区分；
- 浮动缩放 pill（`− 适应 100% +`），键盘 `+/-/0`；
- 专注图模式（`body.focus-mode`，Esc 退出）；
- 详情摘要卡（`detail-summary` + `metric-grid`）。

未修改 Artifact/JSON/CSV/指标/schema/CLI/依赖/`previews/`。尚未导出 candidate 或运行浏览器；本机无 `.venv`/`outputs/`。

当前静态检查：Python AST 解析通过，`node --check` 通过；`make check` 未运行。

## 环境恢复与 Candidate 导出（2026-12-07）

- `.venv` 已按 `repro/requirements-dev-py312.txt` 创建，`pip check` 通过；
- `scripts/source_bundle.py restore` 恢复 313 个来源文件（137 MB）；
- `build-kimi3 --runtime-profile evals/m2/kimi3_runtime_baseline.json` 生成 C5 candidate：18,392 节点、511 个 unsupported；
- `scripts/export_m3.py` 导出到 `outputs/ui-comparison/candidate/`；
- `make check`：599 passed，Ruff/格式/mypy 通过；
- `make preflight`：599 passed，311 个来源哈希、695/695 M0 审计通过；
- `audit_delivery.py`：`delivery_data_verified`，全字段/展示记录/内嵌下载一致；
- candidate HTML：19,426,043 B，SHA-256 `e1b1c87d…`；
- candidate `analysis.json` / `nodes.csv` 与 C5 输入相同，UI 未改数据；
- 未运行浏览器交互、未读取截图、未做人工图审；`previews/` 未更新。

比对说明与文件哈希见 `outputs/ui-comparison/README.md`（本地，不入 Git）。

## P1 第一批：竖向布局与可读性（2026-12-07）

- `presentation._layout` 改为**竖向分层**：依赖 rank 从上到下；同一 rank 最多 6 列后换行；投影成环仍用网格回退。
- 新增 `edge-filter`：全部 / 数据 / 控制；只影响绘制，不删除完整依赖列表。
- 选中节点后高亮上下游边与邻接节点，无关边淡化；不是执行时间线或 HBM 流量。
- 新增竖向布局回归测试：`tests/test_presentation.py`。
- `make check`：602 passed；Ruff/格式/mypy 通过。
- P1 candidate：`outputs/ui-comparison/candidate-p1.html`，19,428,959 B，SHA-256 `3d6c4ede…`；`audit_delivery.py` 通过。
- 尚未做：分组概览/折叠、小地图、正交边路由/绕障、窄屏专门优化。这些仍属 P1 后续，不阻塞本轮竖向效果审阅。

## 选中框修复（2026-12-07）

用户反馈：选中模块时出现较长框，与右侧模块框重叠。Chrome 实测定位：

- 默认 SVG 焦点框（`outline: auto`）围绕整个 `<g>`；
- 长指标文本超出 250px 卡片，导致 `<g>` 的边界变宽（约 280–360px），焦点框因此伸入右侧卡片。

修复：

- `svg g[data-node-id]` 及 focus/focus-visible 设置 `outline: none !important`；
- 每个节点加 `clipPath`，标题/元信息/指标文本裁切在卡片内；
- 文本截断长度收紧；
- Chrome 实测 Layer 0 与 Module 选中时 `outline-style=none`，选中态仅保留卡片 250px 描边。

修复版 candidate：`outputs/ui-comparison/candidate-p1-fix.html`，19,429,585 B，SHA-256 `de0340cc…`；`make check` 602 passed；`audit_delivery.py` 通过。

## P1 第二批：层类型、小地图与窄屏（2026-12-07）

- 新增 `layer-type`：KDA + dense / KDA + MoE / MLA + MoE 快速跳转；只是导航，不合成指标。
- 新增小地图：初版实现后用户反馈“没有作用”，**已移除**；当前默认界面不再显示小地图。
- 窄屏优化：680px 单列、摘要卡两列、详情全宽。
- 边线默认改为**模块边**：保留全部模块前后依赖（Chrome 实测 600 条）；选中节点高亮相关边、淡化其他边。
- “焦点边”保留为可选降噪模式：最多 24 条；全部/数据/控制仍可切换。
- 新增**正交边路径**：上下端口 + 侧向绕行，减少直线交叉；仍是逻辑依赖，不是执行时间线。
- Chrome 实测：模块边 600 条；焦点边 24 条；层类型跳转 Layer 1；无控制台错误。
- `make check` / `make preflight`：607 passed；311 来源、695/695 M0。
- 最终 P1 candidate：`outputs/ui-comparison/candidate-p1-4.html`，19,435,205 B，SHA-256 `7d3dc2d9…`；`audit_delivery.py` 通过。
- 仍属后续：分组概览/折叠、复杂绕障、完整人工图审。

## 三栏可调宽度（2026-12-07）

- 新增 `split-left` / `split-right` 分隔条：拖动调整导航/详情宽度，中间栏自动伸缩。
- 键盘：分隔条聚焦后 `←/→` 每次 10px；双击重置 240/380。
- 宽度写入 `localStorage`，同一浏览器下次打开恢复；文件协议禁用存储时仍可拖拽。
- 窄屏：≤1180px 隐藏右分隔条（详情为抽屉）；≤700px 隐藏全部分隔条并单列。
- Chrome 实测：导航 240→320、详情 380→460；键盘 320→310；双击重置 240/380；窄屏 handles 均为 `none`；控制台错误 0。
- 最终 candidate：`outputs/ui-comparison/candidate-p1-5.html`，19,442,439 B，SHA-256 `8547bd18…`；`audit_delivery.py` 通过。
- `make check` / `make preflight`：607 passed；311 来源、695/695 M0。

## 分组概览/折叠（2026-12-07）

- 新增 `overview-toggle`：按层类型显示概览卡（KDA+dense / KDA+MoE / MLA+MoE / 其他模块），计数仅导航，不合成指标。
- 点击概览卡展开为对应层类型过滤；新增 `layer-filter` 可直接选择“全部层/类型/其他模块”。
- 概览模式不绘制依赖边；展开后恢复模块前后依赖与正交路径。
- 修复画布拖拽拦截概览卡点击：`pointerdown` 现在忽略 `g[data-overview-type]` 与 `path.edge`。
- Chrome 实测：4 个概览组；点击 KDA+MoE 后过滤为 75 个节点（68 层 + 7 模块）；无控制台错误。
- `make check` / `make preflight`：607 passed；311 来源、695/695 M0。
- 最终 candidate：`outputs/ui-comparison/candidate-p1-6b.html`，19,447,543 B，SHA-256 `754abef7…`；`audit_delivery.py` 通过。
- 仍属后续：复杂绕障、完整人工图审。

## 边聚合（2026-12-07）

- 新增 `edge-filter=bundle`：按源/目标层类型合并模块边，绘制聚合正交路径并显示条数。
- 点击聚合边显示该组覆盖的具体模块边；可继续点开原始关系。
- Chrome 实测：13 组，覆盖 591 条模块边；完整列表 782 条；控制台错误 0。
- 聚合只改变展示，不改变数据、指标或依赖；精确依赖切回“模块边”。
- 最终 candidate：`outputs/ui-comparison/candidate-p1-7b.html`，19,452,438 B，SHA-256 `a1b5b2cd…`；`audit_delivery.py` 通过。
- `make check` / `make preflight`：607 passed；311 来源、695/695 M0。

## 复杂绕障（2026-12-07）

- `routedEdge` 基于节点矩形障碍、竖向 lane 和上下水平通道选择路径；边界边沿外侧 lane 绕行。
- 竖向 lane 检查是否穿过任何卡片；水平通道位于行间空隙；无可用 lane 时退回图外侧。
- Chrome 实测：600 条模块边、10,800 个采样点，落入卡片 0 次；控制台错误 0。
- 最终 candidate：`outputs/ui-comparison/candidate-p1-8b.html`，19,453,824 B，SHA-256 `bc43d1fc…`；`audit_delivery.py` 通过。
- `make check` / `make preflight`：607 passed；311 来源、695/695 M0。
- 仍属后续：完整人工图审。

## 详情折叠（2026-12-07）

- 详情 section 改为原生 `<details>`：默认展开核心区（身份/计算/访存），折叠输入输出、需求预算、运行时、器件建议、依据限制。
- 详情工具栏新增“全部展开/折叠”，一次切换全部 section。
- Chrome 实测：14 个 section，默认 9 个展开；点击后 14 个全开，再点全关；控制台错误 0。
- 最终 candidate：`outputs/ui-comparison/candidate-p1-9.html`，19,455,091 B，SHA-256 `c75c744d…`；`audit_delivery.py` 通过。
- `make check` / `make preflight`：607 passed；311 来源、695/695 M0。

## 圆角弯折箭头（2026-12-07）

- 新增 `roundedPath`：正交折线在拐点用二次曲线圆角（半径 10），保留箭头 marker-end。
- 末端引入段 `exitTail=34`、起点 `entryTail=12`；圆角后末端直线 ≥24px，箭头不再贴拐点。
- 路径仍遵守节点障碍与外侧 lane；圆角只改变几何，不改变依赖/数据。
- Chrome 实测：600 条路径、10,200 采样点 0 次落入卡片；末端直线最短 24px，0 条短于 24px；控制台错误 0。
- 最终 candidate：`outputs/ui-comparison/candidate-p1-11.html`，19,456,685 B，SHA-256 `1d360e5b…`；`audit_delivery.py` 通过。
- `make check` / `make preflight`：608 passed；311 来源、695/695 M0。

## 选中样式：浅底 + 细描边（2026-12-08）

- 删除旧 `svg g.selected rect` / `svg g:focus rect`，避免左侧族色条被误加橙色描边。
- 普通节点选中：卡片背景 `--accent-soft`，描边 `--accent` 2px。
- `unsupported` 节点选中：保留 `--unsupported-soft` 红底与红色描边，不丢失状态编码。
- 左侧 `node-stripe` 不随选中变化；文字显式 `text-shadow:none; stroke:none; paint-order:normal`。
- Chrome 实测：卡片 fill `rgb(219,234,254)`、stroke 2px；stripe stroke `none`、族色 fill 保持；text 无 shadow/stroke。
- 最终 candidate：`outputs/ui-comparison/candidate-p1-12.html`，19,457,091 B，SHA-256 `fc4c45f9…`；`audit_delivery.py` 通过。
- `make check` / `make preflight`：608 passed；311 来源、695/695 M0。

## 合并 main（M2 C6–C10）（2026-12-08）

同步与合并：

- `gnp fetch origin`（首次 TLS 失败，重试后成功）取得 `origin/main` = `52642e1`「M2 C7/8/9/10」；
- 同事改动 36 个非来源文件（新增 `activation_analysis` / `activation_sources` / `attnres_analysis` / `attnres_sources` / `kda_convolution` / `kda_producer_sources` / `mlp_analysis` / `mlp_sources` 及其测试与审计脚本、`evals/m2/*.json`、文档）+ 若干 `sources/` 公开文件；
- **唯一冲突：`AI_WORKLOG.md`**（双方都追加）。解决方式：以 `origin/main` 全文为底，追加本分支 17 条 UI 记录，并加一行说明顺序；校验对 `main` 与分支各 **0 行删除**，冲突标记 0；
- 合并提交 `58c328c`（`--no-ff`），未 squash、未 rebase、未 force push。

合并后验证：

- `build-kimi3 --runtime-profile evals/m2/kimi3_runtime_baseline.json` 输出与合并前 **逐字节相同**：JSON `01e43606…`、CSV `f7ae5583…`；18,392 节点、511 unsupported 不变 → 同事的 C6–C10 未改变产品 Artifact，UI 也未改数据；
- `export_m3.py` 导出 `outputs/ui-comparison/merged/report/`：`report.html` 19,457,091 B、SHA-256 `fc4c45f9…`，与合并前 `candidate-p1-12.html` **完全相同**；
- `audit_delivery.py`：`delivery_data_verified`，98,563 指标、138 个无引用 storage；
- `make check`：**756 passed**，Ruff/格式/mypy 通过（含同事新增 ~149 项测试）；
- `make preflight`：**756 passed**；311 个来源哈希；M0 695/695；
- Chrome（1440×1000）：Decode 视图 100 节点 / 600 条模块边 / 534 条含圆角 / 概览 4 组 / 聚合边 13 组 / 详情 14 个 section / 文字 `text-shadow: none` / 控制台错误 0；
- Chrome（680×900）：分隔条隐藏、单列 656px；
- 选中样式：卡片 fill `rgb(219,234,254)`、stroke `rgb(29,78,216)`、族色条 stroke `none`。

审阅入口（不入 Git）：`outputs/ui-comparison/merged/report/report.html`。

## 比对方案

产物放 `outputs/ui-comparison/`，不入 Git：

- `baseline-m3.html`：`previews/kimi3-decode.html`，`887352aa…`；
- `baseline-c5.html`：`outputs/m2c5/fused_access/report/report.html`，`74bf0ee0…`（生成端；本机当前无 `outputs/`）；
- `candidate.html`：新 UI 导出；
- `manifest.json`：输入/HTML 哈希、模板版本；
- `screenshots/`：人工审阅截图，AI 不读取；
- `notes.md`：A/B 逐项结果与待修项。

浏览器：Chromium / Firefox；1440×1000 与 680×900；仅复制 HTML、断网；无外部请求/控制台错误；键盘、分组、焦点、边过滤、全屏、下载。

## 验证与合并门槛

- `make check` 通过；恢复环境后 `make preflight` 通过；
- 旧 C3/C4/M3/Schema 字节兼容；
- 浏览器回归与人工图审通过；
- 不新增依赖、不 CDN、不隐藏未知状态；
- `previews/` 只在人工批准后单独更新；
- 合并前 `git fetch` 并 `git merge origin/main`，保留 M2 改动。

## 与 M2 同事协作

- M2 的模型分析改动优先保留；UI 分支只解决展示层冲突；
- 若 `main` 也改了 `presentation.py` 或 M3 文档，先同步再改；
- 不为了让 UI 通过而改 M2 数值/契约；
- 分支定期 `git merge origin/main`，不 force push 共享历史；
- 交接摘要：本分支只改 UI 文件，不改 `contracts/kimi3/resource_*/runtime_*/CLI/schema`；旧产物字节兼容。

## 当前状态与下一步

- [x] 创建 `feat/m3-ui-optimization`；
- [x] 新增本交接文档；
- [x] 推送 `origin/feat/m3-ui-optimization`；
- [x] 恢复 `.venv` / `outputs`；`.venv`、313 个来源文件和 candidate 已就绪；
- [x] 确认视觉方向（浅色专业仪表盘）；
- [x] P0 第一批：设计令牌 + 顶栏摘要 + 节点卡片 + 缩放 pill/专注图 + 详情摘要；边图例/过滤待做；
- [x] 导出 candidate 到 `outputs/ui-comparison/`；
- [x] P1 第一批：竖向布局 + 边过滤 + 上下游高亮；
- [x] 选中框修复：禁用默认 SVG 焦点框 + 文本 clip-path；
- [x] P1 第二批：层类型跳转 + 窄屏 + 模块边默认保留（焦点边可选，小地图已移除）；
- [x] 基础正交边路径（上下端口 + 侧向绕行）；
- [x] 三栏可调宽度（拖动/键盘/双击重置/本地记忆）；
- [x] 分组概览/折叠 + 层类型过滤；
- [x] 边聚合（按层类型合并，点击查看明细）；
- [x] 复杂绕障（600 路径 / 10800 采样 / 0 次落入卡片）；
- [x] 详情折叠 + 全部展开/折叠；
- [x] 圆角弯折箭头 + 末端直线 ≥24px（0 穿卡，0 条箭头贴拐点）；
- [x] 选中样式：浅底 + 2px 描边，族色条不变，文字无阴影；
- [x] 合并 `origin/main`（`52642e1`，M2 C6–C10）；仅 `AI_WORKLOG.md` 冲突，双方零删除；
- [x] 合并后重新构建：Artifact 与合并前逐字节相同；`report.html` 与 `candidate-p1-12.html` 相同；`audit_delivery.py` 通过；`make check`/`make preflight` 756 passed；
- [x] 开 PR #1 并由人工合并到 `main`（`fe59aed`）；合并后 `main` 复跑 `make check` 756 passed；
- [ ] 人工图审（审阅入口 `outputs/ui-comparison/merged/report/report.html`）；
- [ ] 合并后单独更新 `previews/`（当前预览仍是旧 M3/C3 数据，新报告是 C5 数据 + 新 UI，需人工批准）。

> 本分支的 UI 结论不等于模型数值验收；M0/M2/M4/M5 状态不变。
