# M3 C 人工审阅指南

日期：2026-12-04。**人工图审状态：待确认**。请审阅离线图的层次、方向、详情可读性和操作体验，并记录结论。自动化结果见 [M3 C 验收对照](M3C_ACCEPTANCE.md)，本页数值只用于核对界面与 C3 原始数据一致，不为模型正确性背书。

## 打开同一份报告

服务器 A 拉取用户提交并推送的版本后，在仓库根目录运行：

```bash
sha256sum -c previews/SHA256SUMS
```

通过后直接用浏览器打开 [previews/kimi3-decode.html](../previews/kimi3-decode.html)。没有桌面时，将该文件下载到有浏览器的机器；无需启动服务、安装 Python 或重建分析。当前报告 SHA-256 为 `887352aaeb3d2f656067b94dd3dd25219f2c3f7a852526dd736c0e28bb452179`，17414994 B。断网也应能操作和下载完整 HTML/JSON/CSV，外部证据链接需联网才能打开。

建议先用宽窗口，再缩窄到约 680 px。检索可使用完整 ID；精确查看可使用“高级”记录入口，选择 node/tensor/storage 并输入 ID。选择节点后进入其子图；叶节点只有详情。以下简称 `P` 表示完整前缀 **`kimi3.decode.baseline.decode`**，实际检索时请展开，不输入字母 P。

## 逐项审阅

| 审阅项 | 操作及关注点 |
| --- | --- |
| 场景与层级 | 从场景进入 Decode，确认部分分析/未核验提示常驻；按层号跳转 0、24、92，再进入嵌套模块并返回。Embedding、最终 Norm、LM head 等留在阶段下 |
| 四类模块 | 查看 `P.layer.000.attention`（KDA）、`P.layer.003.attention`（MLA）、`P.layer.001.ffn`（MoE）、`P.layer.000.pre_attention`（AttnRes）。检查逻辑算子层、卡片长名称、详情文字是否可读 |
| 连线方向与跨层数据 | 箭头应指向消费者；点击边查看完整原始关系。查看 Tensor `P.layer.000.block_write.copy.out`，应从第 0 层流向第 1、2 等层的 AttnRes sources，而非仅画相邻层顺序。密集处可缩放、平移或用完整依赖列表核查 |
| 状态与数值 | 对照下表，尤其是“总量未知；已知小计”与已知零的区别；筛选 unsupported 后父级数值不变，恢复筛选可找回节点 |
| Tensor 与 storage | 检查逻辑 shape、stored shape、三类 dtype、未知原因和端点跳转。卷积历史输入/输出为不同 Tensor，但引用同一 storage；不能解释为下一步回边 |
| 缺口与静态对照 | 查看 `P.metadata.addressing`，保留不支持原因；运行时框架来源不等于节点已绑定 kernel；需求待 M4、器件目录为空须有清楚说明 |
| 导航与窄屏 | 测试搜索分页、返回/前进、拖拽、缩放、适应图。窄屏详情抽屉可打开、关闭和用 Escape 返回；不能遮住操作后无法退出 |
| 离线与下载 | 断网重新打开 HTML，重复深层导航并下载 JSON/CSV；下载覆盖完整数据，不仅当前筛选/视图。CSV 请按文本/数据导入，不直接信任来源字符串为电子表格公式 |

## JSON 数值对照

在页面下载 `analysis.json`。下表指针从 JSON 根开始，数组从 0 计数，例如 `/analysis/metrics/1` 表示 `analysis.metrics[1]`。数值单位保留原值，不将小计改称总量；`known` 也只是当前公式记录的状态，不是实测。

| 节点 | 节点 JSON 指针 | FLOPs 指标指针 | 预期显示 |
| --- | --- | --- | --- |
| `kimi3.decode.baseline` | `/ir/nodes/0` | `/analysis/metrics/1` | 总量未知；已知小计 229826999403 FLOPs |
| `P.layer.000` | `/ir/nodes/9` | `/analysis/metrics/52` | known，2352375911 FLOPs |
| `P.layer.024` | `/ir/nodes/4696` | `/analysis/metrics/25168` | 总量未知；已知小计 2336402982 FLOPs |
| `P.layer.092` | `/ir/nodes/18172` | `/analysis/metrics/97382` | 总量未知；已知小计 2760194825 FLOPs |
| KDA `P.layer.000.attention` | `/ir/nodes/23` | `/analysis/metrics/129` | known，898674784 FLOPs |
| MLA `P.layer.003.attention` | `/ir/nodes/583` | `/analysis/metrics/3130` | 总量未知；已知小计 1321828642 FLOPs |
| MoE `P.layer.001.ffn` | `/ir/nodes/280` | `/analysis/metrics/1502` | 总量未知；已知小计 1437276593 FLOPs |
| AttnRes `P.layer.000.pre_attention` | `/ir/nodes/10` | `/analysis/metrics/58` | known，28673 FLOPs |
| `P.metadata.addressing` | `/ir/nodes/6` | `/analysis/metrics/35` | 节点 unsupported；该 FLOPs 指标 unknown，无数值 |

根节点驻留容量 `/analysis/metrics/3` 为 incomplete，已知小计 **44445568 B**；逻辑读取 `/analysis/metrics/4` 已知小计 **44115840 B**；逻辑写入 `/analysis/metrics/5` 已知小计 **0 B**，三者总值均为 null。它们不是完整硬件内存、HBM 带宽或“没有写入”。

| 数据记录 | JSON 指针 | 预期值与限制 |
| --- | --- | --- |
| `P.layer.000.block_write.copy.out` | `/ir/tensors/17` | 逻辑 shape `[1,1,7168]`，producer 为同层 `block_write.copy`，consumers 含第 1、2 层 sources |
| `P.layer.000.attention.conv_history.before` | `/ir/tensors/18` | state_input，逻辑 shape `[1,3,96,128,3]`，stored shape/运行精度未知 |
| `P.layer.000.attention.conv_history_write.out` | `/ir/tensors/34` | state_output，同逻辑 shape，与前者共用 `P.layer.000.attention.conv_history.storage` |
| `P.embedding.weight` | `/ir/tensors/5` | 逻辑 shape `[163840,7168]`；checkpoint 已核验不等于运行格式已知 |
| `P.layer.000.attention.convolution.runtime.decode_weight` | `/ir/storages/18004` | 无 Tensor 引用的条件副本；容量 unknown，原因是 Decode/spec backend 未指定，不能默认删除或分配 |

完整审阅摘录保存在 `outputs/m3c/validation/data_audit.json` 的 `review_items`。该文件不随 Git 同步；A 可直接使用 HTML 下载的 JSON 和上述指针核对，无需为了审阅运行分析器。

## 截图索引

本机已生成两种浏览器的离线截图，仅供人工查看；AI 未读取图片。`{browser}` 为 `chromium` 或 `firefox`，截图与 JSON 检查记录中的报告哈希一致。

| 路径前缀 | 文件 | 对应内容 |
| --- | --- | --- |
| `outputs/m3c/review-smoke/` | `{browser}-00.png`、`-01.png` | 场景与 Decode 总览；阶段图含跨层投影边 |
| `outputs/m3c/review-final-kimi3/` | `{browser}-00-node.png`～`-06-node.png` | 顺序为层 0、24、92、KDA、MLA、MoE、AttnRes；选中节点详情 |
| 同上 | `{browser}-00-edge.png`～`-06-edge.png` | 相同视图中选中第一条绘制边，详情显示完整原始关系；具体 relation_ids 在对应 interaction JSON 的 visits 中 |
| 同上 | `{browser}-detail-00.png`～`-detail-04.png` | addressing 未支持节点、卷积历史输入、历史输出、Embedding 权重、孤立条件副本 storage |
| 同上 | `{browser}-narrow.png` | 同一报告的窄屏详情抽屉 |
| `outputs/m3c/review-boundaries/` | `{browser}-00-node.png`、`-01-node.png` 及相应 `-edge.png`、`-narrow.png` | 隔离合成夹具，不是 KIMI 分析或实测数据 |

截图不进入 Git，也不放开 `previews/` 白名单。提交含图 PR 时由提交者按仓库读者范围附上选定截图及本页数值对照；服务器 A 可以直接查看同哈希 HTML，必要时自行截图。自动生成截图不等于截图内容已被人确认可读。

## Reviewer 签核

请将以下信息填写到本节或对应 issue/PR；如发现问题，优先提供视图/节点 ID、浏览器版本及重现步骤。

- Reviewer：待填写
- 日期、机器、浏览器版本：待填写
- HTML SHA-256：`887352aaeb3d2f656067b94dd3dd25219f2c3f7a852526dd736c0e28bb452179`
- 层次与导航：待确认
- 箭头、跨层边与密集图可读性：待确认
- 数值、未知状态与详情：待确认
- 窄屏与离线使用：待确认
- 结论：待确认（通过 / 需修改）
- 问题及截图附件：待填写

签核只覆盖该哈希报告的 M3 离线图形交付；不自动关闭 HTTP 服务、M0/M2 模型缺口、M4 需求整合或 M5 首版验收。
