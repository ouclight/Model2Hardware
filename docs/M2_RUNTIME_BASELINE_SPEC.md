# KIMI 3 运行时基线配置与 KDA 核验规格

日期：2026-12-02。用户已确认采纳 [基线表](M2_RUNTIME_BASELINE_PROPOSAL.md) 的 R01～R13。当前实施范围为 **M2 C 第四批的配置与独立核验报告**；Q01～Q05 继续作为技术核验项，不重复要求用户选择已经确认的值。

本 C4 批次不修改产品 `Scenario`、`Artifact`、schema、CLI 或既有指标。配置和报告不是可启动 vLLM 的完整部署配置。`build-kimi3` 未显式选择 profile 时仍生成 C3 条件未指定的产品结果；后续产品接入状态见下节。不能把本报告的数值与 C3 小计相加作为新的全模型结果。

## 已实施的配置表达

配置文件：[evals/m2/kimi3_runtime_baseline.json](../evals/m2/kimi3_runtime_baseline.json)。身份为 `kimi3.decode.unsharded.bf16_kda_fp32.v1`，固定模型和 vLLM commit；输入内容 SHA-256 写入每次报告。配置版本与产品 `schema_version=0.1.0-draft.1` 分开。

内部加载器要求完整显式输入，拒绝缺失/额外字段、重复 JSON 键、错误类型、其他版本和与已采纳值不同的设置；不接受 `true` 代替整数 1，不把 `auto` 自动解析为新的后端。输入上限 16 KiB。当前只支持这一组已采纳条件，不开放任意混搭精度/后端的参数搜索。

| 配置组 | 表达与约束 |
| --- | --- |
| R01/R02 | TP/PP/DP/DCP/PCP 均为整数 1；EP/SP 为 false；顶层 decode_backend=auto 按固定入口表示普通路径 |
| R03/R04/R09 | model_dtype=bfloat16；专家保留 compressed-tensors/MXFP4 的 4 bit、32/group、8 bit scale 条件；特殊参数、计算及累加采用逐算子证据策略，不进行全局 BF16 回填 |
| R05/R06 | 普通 Decode=triton，spec=native，prefill=triton；speculative_config=null、num_spec=0，后两类后端只约束初始化 |
| R07/R08 | mamba_cache_dtype=bfloat16、mamba_ssm_cache_dtype=float32、conv layout=SD；MLA cache=bfloat16。两类 KDA 状态分开，不使用一个复合 dtype 字符串 |
| R10/R11 | 关闭 prefix caching、RecoverSSM/ReplaySSM；cache mode=none；一份未分片文本权重、全部专家驻留，无 offload |
| R12/R13 | 仅活动请求有效状态 payload；按已核验融合区域的边界计逻辑访问，不计 kernel 分块重复加载 |
| 未核验值 | MLA/MoE backend、cache block size、state pool slots、state index dtype 均显式 null；null 不是零开销 |

配置在内部不可变；序列化时输出副本。旧 Scenario 仍按原构建器校验，格式覆盖仍被拒绝。报告分别保存未修改的输入 Scenario 与已选择的独立 profile，防止把新条件追溯性地赋给旧产物。

## 来源与输入核验

先核验原 M0 收据、配置/实现、权重索引和头部，再要求输入 Artifact 的模型用途和快照清单与当前 C3 固定资料一致。重验单请求 Decode 场景及模型上限；逐层交叉核对 KDA 状态 shape、步前/步后的 storage 别名和持久存储分类，不解析展示标签。

额外使用同一收据中的 `vllm/config/cache.py`、specialized Decode 入口和 MLA cache insert 实现；经白名单、字节数、哈希及路径校验后写入开发报告的 `runtime_source_files`。旧产品快照的 8 个运行时文件不变，新报告记录 11 个。上游 Python 仅作静态证据，不导入或运行。

A_log、dt_bias 的必要读取重新核验对应 checkpoint 头部：允许 A_log 源头数大于逻辑头数，dt_bias 必须匹配 H×D，二者为 F32。缺失头部时读取量保持未知；形状/格式冲突拒绝。报告不信任输入 Artifact 可编辑的容量值，也不将 checkpoint 容量直接当作运行时容量。

## 核算口径

沿用 M1 的 F-STORAGE-1、F-TRAFFIC-1 及 M2 C3 的融合边界口径，不新增产品指标。

| 对象 | 本批可核验量 | 边界 |
| --- | --- | --- |
| 卷积状态 | 每活动 slot 的 SD shape=`[W-1,3HD]`，BF16 payload=`3HD(W-1)×2 B` | 逻辑 shape 仍为 `[1,3,H,D,W-1]`；步前/步后共享 storage，不重复计容量 |
| 递推状态 | 每活动 slot 的 shape=`[H,D,D]`，FP32 payload=`HD²×4 B` | slot 内连续布局；不是整个预分配状态池 |
| 两类可选副本 | `decode != triton OR spec == flashinfer` 为 false，两份指定副本不分配、payload=0 | 原卷积/norm 权重不删除；其他 workspace 不归零；旧 C3 的未知 storage 不改写 |
| packed recurrence | 有效正 state slot 下 state 读一次、原地写一次；A_log/dt_bias 各读一份 | 按区域 payload，不按 Triton V tile 的重复加载次数；内部 L2/gate/outer/update 不独立物化收费 |

recurrence 区域已经包含 A_log/dt_bias，不能再加 C3 同一参数的必要读取。区域外的卷积、projection、输出搬运和 output norm 不属于该边界。相同 state 的“驻留一份”与“读一次、写一次”是不同统计，不能相互替代。

**本批不把通用 model_dtype 当作全部边界激活的存储证据。** packed QKV、raw gate/beta、输出及普通 Decode slot index 宽度仍显式未知。输入 dtype、卷积转换、投影量化与输出格式需追溯生产端；`.to(float32/int64)` 不能说明载入前的存储 dtype。相应总读/写为 null，只报告明确的已知小计。MLA payload、全部状态池、临时峰值与完整模型需求不在本批数值范围。

`selected=true` 仅表示报告选择了该 recurrence 路径，配套 `selection_scope=developer_audit_only`、`applied_to_product_metrics=false`；不向旧 IR 注册新计划，也不补写 `runtime_bindings`。完整 kernel/collective 对照仍在 M4。

## 产品接入设计已采纳、KDA 首批技术接入完成

2026-12-06：用户整组采纳 RI-D01～D06 并依次要求执行配置兼容层、“状态与副本”及下一步。至 2026-12-07，显式 profile 新计划已接入两类状态的活动 slot 布局和有效容量小计、指定条件零副本及 packed recurrence 融合边界访问；完整池和激活/index 宽度仍未知。具体计划身份、条件编码、计费归属和验证/人工审阅状态见[产品接入规格](M2_RUNTIME_INTEGRATION_SPEC.md)，不再重复确认这六项。C4 只读审计仍仅接受旧 C3，不自动接受新计划 Artifact；共用加载器位于 `runtime_profile.py`，原导入入口与输出字节保持兼容。

以下为已采纳并实施的接入规则摘要；RI-A01～A11 技术核验完成，用户于 2026-12-07 确认 RI-A12 人工审阅通过。首批 KDA 接入验收完成，审阅对象与哈希见[人工审阅结论](M2_RUNTIME_INTEGRATION_SPEC.md#ri-a12-人工审阅结论)：

1. 保留旧 analysis_plan 与默认行为；新增独立 plan 身份，不静默升级旧 JSON。显式选择新 profile 时才使用已确认条件。
2. 优先沿用 `formats_and_conditions` 的已有扩展容器，至少分别表达 `runtime_profile`、`model_dtype`、`kda_conv_state_dtype`、`kda_recurrent_state_dtype`、`kda_conv_state_layout` 以及后端/并行/缓存条件。旧 `kda_state_dtype` 不用任一单精度填满；新 plan 对其保留 null 并说明异构状态。
3. 键集合、KnownText 的规范化值、显式未知值、组合约束及旧输入拒绝规则按已采纳的接入规格执行。本规格范围内新增 plan/条件的行为接口变更已获确认，JSON Schema 结构仍不变；额外契约变更须另行评审。
4. 产品 `resident_capacity` 不能把“有效请求 payload”悄悄换成“完整预分配池”。状态容量用 incomplete 与已知小计表达有效数据，完整池容量仍未知；融合区域的访问唯一归属到叶节点，替换而非叠加旧参数计划。

设计采纳不替代实现和验收；Q01～Q05 的来源与小尺寸数值核验继续保留，也不需要重新确认 R01～R13。

## 运行与验收

```bash
.venv/bin/python scripts/audit_kimi3_baseline.py outputs/m2c3/kimi3_decode.json --profile evals/m2/kimi3_runtime_baseline.json --output outputs/m2c4/runtime_baseline_audit.json --csv outputs/m2c4/runtime_baseline_audit.csv
```

JSON 保存条件、来源、状态/copy/访问明细及未知项；CSV 保存全部三类明细，附 profile 身份和哈希，可以逐行还原对应 JSON 记录。输出沿用拒绝覆盖不同内容的规则。保留旧产物，不下载权重或安装 GPU 运行时。

验收包含配置严格校验、新证据缺失/篡改拒绝、独立小尺寸字节公式、状态别名、两类副本条件、缺失头部未知传播、融合边界不重复计数、审计不修改输入、确定性 JSON/CSV、旧产品 schema 与行为回归。合成夹具只验证规则，真实固定快照另行核验；不宣称模型逐位等价或 M2 全量完成。

2026-12-02 验证结果：完整 `make preflight` 共 357 项测试通过（新增 43 项），ruff/mypy、311 个来源哈希、695 项 M0 审计通过。新报告记录 69 层 KDA、138 个状态 storage，活动状态 payload 为 449372160 B；两类可选副本共 138 份，在本配置下不分配。recurrence 逻辑读取已知小计为 437528448 B，写入已知小计为 434110464 B；完整读写、池容量和临时峰值仍为 null。

报告 JSON 为 584079 B，CSV 为 564532 B，345 行明细逐行核对一致；重复导出接受相同字节。各层字节量与固定配置的独立整数公式核对，11 个报告来源文件哈希复核通过。旧产品重建到 `outputs/m2c4/legacy_rebuild.*`，JSON/CSV 与 C3 逐字节一致；导出 schema 与 M1 逐字节一致。
