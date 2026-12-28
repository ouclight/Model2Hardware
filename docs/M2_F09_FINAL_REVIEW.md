# F09-Q · M2 最终集成验收与关闭评审

2026-12-28，开发基线 `47aacdb`，产品代码版本 `893db58`。**技术验收通过，等待人工签核。M2 当前开放。**

建议按 KIMI 3 固定快照、单请求单步文本 Decode 的显式 v20 条件关闭 M2 模型分析开发。可交付范围包括逐层语义图、计算量、常驻和逻辑访问已知小计，以及独立的临时容量与精度分析。模型全量数值、GPU 实际执行和物理流量仍未验证。即使开发阶段获准关闭，产物仍保留 `partial` 和 `not_verified`。

## 1. 本轮需要确认的内容

以下文件链接固定到审阅仓库提交 `5280d57`，已核对副本摘要。HTML 请下载到本地打开。若有异议，请指出对应编号、节点或假设。之前 v19 及更早的签核只适用于当时的文件。

| 编号 | 文件 | 请核对 |
|---|---|---|
| Q1 | [v20 融合基准 HTML，b07b61ea](https://github.com/ouclight/zeus3_sim_analysis/blob/5280d57c8ffd189a11d2becfa08accf85d8797b6/model2hardware/F09-M-kimi3-decode-fused-b07b61ea.html) | 第 12 层 pre_attention.cast_back 的返回值 14336 B 和读写各 43008 B 分开。检查 pre_ffn 的引用替换、末层衔接及第 0、12、92 层三类 SiTU 的复用说明 |
| Q2 | [F09-N 生命周期，35460679](https://github.com/ouclight/zeus3_sim_analysis/blob/5280d57c8ffd189a11d2becfa08accf85d8797b6/model2hardware/F09-N-lifetime-review-35460679.md) | 接受最后必要使用、共享工作区与辅助流时序假设。已列临时对象只给出条件峰值 |
| Q3 | [F09-O 精度，9eeb9370](https://github.com/ouclight/zeus3_sim_analysis/blob/5280d57c8ffd189a11d2becfa08accf85d8797b6/model2hardware/F09-O-precision-review-9eeb9370.md) | 区分操作数、库请求、外层变量和指令精度。保留未确定的计算与累加精度 |
| Q4 | [F09-P 资源总表，1e734645](https://github.com/ouclight/zeus3_sim_analysis/blob/5280d57c8ffd189a11d2becfa08accf85d8797b6/model2hardware/F09-P-resource-review-1e734645.md) | 权重读取已含在总读中，有效状态已含在请求块中。接受常驻、读写以已知小计交付 |
| Q5 | 本文的关闭范围 | 评审上述限制对首版架构分析的影响，决定能否按本范围关闭 M2。任何必须补齐的主路径缺口均应继续跟踪 |

## 2. 验收对象与结果

KIMI 3 `c7945ea0`，vLLM v0.34.0 `62d4bc3c`，公式 `m2-resource-32-fusion`。沿用普通单行 eager、无分片、Marlin W4A16、TRITON_MLA 等既定条件。显式配置为 evals/m2 下的 kimi3_runtime_fusion_fused.json 和 kimi3_runtime_fusion_materialized.json。两案仅改变 MLA 门控 sigmoid 物化条件，不代表实际设备已选定这些实现。

| 关闭标准 | F09-Q 核验结果 |
|---|---|
| F01～F04 主路径与语义 | 重新核对 F01 的 92 层条件链和 187 次 AttnRes 类型衔接，F02～F04 的 KDA、MLA、路由及输出报告摘要与 F09-A 留存证据一致。覆盖 69 层 KDA、24 层 MLA 和 93 层 FFN |
| F05～F07 存储与访问 | 核对旧版报告、2,507 个持久对象和 327 个隐式归属。按存储 ID 并集计算容量，按计费叶核对读写。额外副本、寻址驻留、内部重读和全池预留仍可能增加需求 |
| F08、F09-A～M 算子与汇总 | 核对 v8～v20 各版融合基准身份。v20 每图 18,392 个节点、16,195 个算子，未支持叶为 0。父级特殊操作按叶分类查看。全部已入图算子有表征，外部实现的完整语义覆盖仍未验证 |
| F09-N～P 独立结果 | 重新运行三批审计。120 条时序、32 族共 1,738 个收缩输出、16 个场景共 1,574,704 行指标。11 份数据均与原件逐字节一致 |
| 场景与历史兼容 | 两案各覆盖 S=0、4096、5758～5761、8192 的 20 token/s 和 S=4096 的 40 token/s。核对留存的 33 组历史兼容副本与原场景、JSON、CSV 字节，未重新执行所有历史构建 |
| 重建与导出 | 本轮重新构建两案 S=4096、20 token/s 基准。独立场景、JSON、CSV 与原件一致，JSON 校验往返一致。重新导出的四文件及数据回执一致。CSV 做逐行对账和字节比较，未做 CSV 反向导入 |
| 离线报告 | 复核六份原报告及双浏览器回执。本轮对两案基准原件另跑 Chromium 141.0.7390.37、Firefox 142.0.1。每案每浏览器核对 301 个详情样例、离线下载和异常输入处理，未发现外部请求或控制台错误。只提交融合基准人工图审 |

### S=4096 融合基准的决策边界

每步 114,661,310,464 MAC、278,447,371,371 FLOPs。常驻小计 1,560,602,590,336 B，逻辑读写小计 137,650,994,132 / 532,963,332 B。门控独立物化时每步读写各增加 589,824 B。S=0 仅用于边界测试。

- 临时对象的条件峰值为 1,952,960～1,977,536 B。异步执行、分配器保留和库内部工作区未完整覆盖，无法给出设备最低总容量。
- 收缩输出存储、计算、累加精度未知数分别为 254、1324、1462。后两项分别涉及 57.41% 和 57.60% 的 MAC，集合相交。按精度估算硬件吞吐时须单列条件，不能把这部分自动归为 BF16 或 FP32。
- 逻辑访问不能直接作为 HBM 实测流量。后续 M4 需区分已计载荷、假设和未知项，继续处理 Token/s 换算、局部预算、运行时静态对照及空器件目录。Prefill、排队时延、Profiling、具体器件选型均不在本轮验收范围。

## 3. 可复核记录

工程预检按 Makefile 的检查项分步执行。pytest 共收集 2587 项，按文件分 14 组全部通过，其中新增 16 项。Ruff、格式、mypy 和 Git 空白检查通过。311 份来源哈希离线核验通过，695 项元数据检查通过。69 项存储与逻辑形状差异单列，未发现元数据不匹配。没有把结构校验当作实际运行证明。

| 文件 | SHA-256 |
|---|---|
| 融合基准 analysis.json | 4a313e811bb98c7ba6660d9b641caa2add535278eacbd13b3399871c3cf6959b |
| 融合基准 nodes.csv | 44dc6be297b22193837f9d78d22bb8047d09c304ebe3760f132dc8194241c401 |
| 融合基准 report.html | b07b61ea0eee4514e303df745fd3b4ecdfb24cf080105525ba7e32e955f04103 |
| 单独物化基准 report.html，仅技术核验 | 10dcf1a2f27c8070c8556a8f188faa31bef119d96fa1f0b0f1998f54fe884ca4 |
| 本轮 acceptance.json | 3592277b2dfb4a3913d39b236b7896a5a1dcec2e752c4c902316e90c90beb21b |

本轮目录为 outputs/m2f09/final/。技术回执两次生成一致，包含当时规格和代码的摘要。历史资料、原始报告与浏览器回执未随 Git 分发。以下命令在已保留本轮目录及 F01～F09 历史原件的环境中复核，不覆盖旧文件。后续规格或代码变化时须区分版本差异。

```bash
set -euo pipefail
D=outputs/m2f09
Q=$D/final
.venv/bin/python evals/m2/audit_f09_delivery.py "$D" --version v20 | cmp - "$Q/delivery.json"
.venv/bin/python evals/m2/audit_f09_final.py "$D" "$Q" | cmp - "$Q/acceptance.json"
.venv/bin/python -m pytest -q tests/test_f09_final.py
```

验收回执仅记录技术复核时点。人工签核应另行登记具体文件、范围与限制，不回写历史回执。
