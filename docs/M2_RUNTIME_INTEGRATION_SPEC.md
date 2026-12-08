# KIMI 3 运行时基线产品接入规格

更新：2026-12-07。状态：**RI-D01～D06 已采纳；RI-A01～A11 技术核验完成，用户确认 RI-A12 人工审阅通过，首批 KDA 接入验收完成**。

本规格面向分析器、导出和测试开发者，将 C4 已核验的 KDA 状态数据、可选副本条件和部分递推访问量接入正式 Artifact，使 JSON、CSV 和离线 HTML 使用同一份结果。采用显式选择的新分析计划，保持原 C3 默认行为和历史结果不变。

用户于 2026-12-06 确认接受本规格 RI-D01～D06，以下入口、条件编码及核算接入规则作为首批执行基线，不再就这六项重复征求确认。[运行时基线表](M2_RUNTIME_BASELINE_PROPOSAL.md)的 R01～R13 继续有效，不重新选值。设计采纳不代表代码已实现或技术验收通过；超出本规格的契约变更仍须另行评审。C4 独立审计继续遵循[原核验规格](M2_RUNTIME_BASELINE_SPEC.md)。

## 第一批范围

本批接入 69 层 KDA 的两类状态存储格式和有效数据字节、138 个指定可选权重副本的条件零容量，以及 Triton packed recurrence 的边界逻辑读写。保持原语义层级、Tensor 逻辑 shape、算术计数与未支持节点；不在图中增加 kernel 层。

接入完成仍为部分分析：MLA/MoE backend、分页与状态池、激活和索引格式、Norm/路由/输出及临时峰值缺口按 Q01～Q05 继续追踪。R03 的通用 BF16 条件不能用于全图 dtype 回填。Token/s 需求换算、预算分配和完整 kernel/collective 对照仍归 M4；HTTP 服务、Prefill、Profiling、硬件选型和时延预测不在本批。

“运行时基线”在这里是静态分析条件，不是已验证可启动模型的服务器部署配置，也不表示未分片模型能装入单张卡。

## 已采纳的接入决策

| ID | 已采纳方案 | 影响 |
| --- | --- | --- |
| RI-D01 | 新增显式 KDA 基线分析计划，保留旧计划；沿用 `0.1.0-draft.1` 的字段结构 | 本规格范围内新增 plan/条件的行为接口变更已获确认；不升级稳定版本 |
| RI-D02 | `scenario` 和 `build-kimi3` 增加可选 `--runtime-profile PATH`，未传时完全沿用旧路径 | 首批只接受现有 R01～R13 profile，不开放任意配置组合 |
| RI-D03 | 状态 `Storage.capacity` 用 `incomplete + known_subtotal` 表达有效数据，完整池容量保持未知 | 不新增容量指标，不将有效 payload 冒充完整分配量 |
| RI-D04 | 内部增加经核验的融合区域访问计划，再唯一归属到既有逻辑叶节点 | 替换区域内旧计划；保持父级按子节点相加，不额外叠加区域总量 |
| RI-D05 | 第一批用现有 evidence 展示核算条件和来源，`runtime_bindings` 仍为空 | 不把计费归属伪装成 kernel 逐算子执行对照；完整映射留 M4 |
| RI-D06 | 分为配置接入、状态与副本、访问与导出回归三个实施步骤，使用 `outputs/m2c5/` | 不覆盖 C3/C4/M3 报告或自动更新精选预览 |

上述已采纳方案以不扩充序列化字段为前提。若实现发现现有字段无法无歧义表达容量或区域归属，应停止相关接入、补充契约方案并评审，不能用 `precision`、标签或伪造 Tensor 隐藏新的字段语义。

## 接入前基线与实现位置

| 现有实现 | 接入前行为 | 本批接入要求 |
| --- | --- | --- |
| [scenarios.py](../src/model2hardware/scenarios.py) | 生成一个固定 plan，cache/state 等条件未知 | 分别构造旧计划和显式 profile 计划 |
| [kimi3.py](../src/model2hardware/kimi3.py) 的 `_check_scenario` | 与旧基线逐字段及条件值比较 | 按 plan 分派严格校验；新条件不能绕过旧计划限制 |
| [runtime_baseline.py](../src/model2hardware/runtime_baseline.py) | profile 校验及只读 C4 报告；不改产品 | 复用校验和已核验规则，不读取审计报告数值当产品输入 |
| [runtime_layout.py](../src/model2hardware/runtime_layout.py) | 可选副本未知；recurrence 计划未选择 | 旧分支不变，新分支按条件登记已核验内容 |
| [resource_analysis.py](../src/model2hardware/resource_analysis.py) | 叶节点 AccessPlan、驻留 storage 并集、未知传播 | 保留普通计划的引用检查；另行严格校验区域及访问归属 |
| [contracts.py](../src/model2hardware/contracts.py) | Storage 无独立容量范围字段，Metric 支持 incomplete 小计 | 用已有条件、Metric 状态和 evidence 明确范围，不改 schema |
| [exports.py](../src/model2hardware/exports.py) 与 M3 展示 | 消费 Artifact，CSV 是节点指标投影 | 保持 CSV 列和显示层不重算数值；需要完整场景及 storage 时读取 JSON |

本批由固定来源重新构建新结果，不提供“给旧 C3 JSON 打补丁”的迁移命令。复用构图逻辑不等于可以篡改新场景的 plan，借旧校验器通过后再恢复；两条路径都必须验证实际输入条件。

## 计划身份与兼容性

| 对象 | 值或规则 |
| --- | --- |
| 旧分析计划 | `kimi3.decode.vllm_0_34_0.latent_mla`，保持原默认行为 |
| 新分析计划 | `kimi3.decode.vllm_0_34_0.latent_mla.kda_baseline_v1` |
| profile 身份 | `kimi3.decode.unsharded.bf16_kda_fp32.v1` |
| profile 文件 | [evals/m2/kimi3_runtime_baseline.json](../evals/m2/kimi3_runtime_baseline.json) |
| 模型 commit | `c7945ea0e737dcaddd22c68ddb7639b1407c081c` |
| vLLM commit | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，版本 v0.34.0 |
| Artifact 结构 | `schema_version=0.1.0-draft.1`、`contract_status=draft`；导出的 JSON Schema 保持一致 |
| 分析规则版本 | 旧路径保持 `m2-resource-1`；新路径在资源规则接入后采用 `m2-resource-2-kda-baseline`。第一步只接入配置，数值仍按 `m2-resource-1`，不提前宣称新计费规则已生效 |
| 完整性 | `semantic_coverage=not_verified`、`analysis.completeness=partial` |

沿用场景 ID `kimi3.decode.baseline` 及既有节点/Tensor/storage ID，便于比较同一语义位置。ID 只在单份 Artifact 内唯一；跨报告不能仅按节点 ID 合并指标，必须同时核对 plan、完整场景、profile 哈希及来源快照。

兼容性要求：

- 不传 profile 时，固定输入的 C3 JSON/CSV、来源列表、指标和导出 HTML 保持原字节；不得给旧结果附加新条件或证据。
- 新计划必须有显式且有效的 profile。未知 plan、旧 plan 配新条件、新 plan 缺 profile、格式覆盖冲突均拒绝，不回退到默认路径。
- 新程序继续读取旧 Artifact。旧程序即使因字段结构相同能通过 `validate`，也不代表支持新 plan 的分析语义；`validate` 仍只返回 `structure_only`。
- C4 审计入口继续接受原 C3 输入并保持只读行为，不自动扩为新 Artifact 的审计接口。新产品结果与 C4 的比对通过独立测试/开发审计进行。

## profile 输入与场景条件

### 输入校验和身份

复用 C4 的严格校验：profile 上限 16 KiB、拒绝重复键、缺失/额外字段、错误类型及未采纳的值。整数 `1`、浮点 `1.0`、布尔 `true`、字符串 `"1"` 在原 profile 中不可互换。模型与运行时 commit 必须匹配固定来源。

对实际读取的一份原始字节计算 SHA-256；同一次构建只解析该份内容，避免先校验文件后再次读取不同内容。原字节哈希不是语义规范化哈希：同值不同空白的合法 profile 可以接受，但来源哈希不同、报告字节也可以不同。相同字节的 profile、来源和场景必须产生确定结果。

不写入本机绝对路径、当前时间或设备探测结果。条件来自输入文件与固定证据，不从环境变量、已安装 vLLM、GPU 探测或上游默认值补齐。

### 条件键和规范化

新计划的 `formats_and_conditions` 键集合由下列规则精确定义；拒绝任何未列出的额外键。原 profile 保持其 JSON 类型，只有映射到 `KnownText` 时才使用字符串编码。

1. 保留原计划的七个键：`mla_cache_representation`、`mla_cache_dtype`、`kda_state_dtype`、`compute_dtype`、`accumulation_dtype`、`quantization_materialization`、`parallelism`。
2. 加入 profile 的全部 `settings` 键，但按下表重命名四项，原别名不重复保留。
3. 加入 `runtime_profile`、`runtime_profile_sha256`、`runtime_profile_model_commit`、`runtime_profile_runtime_commit` 和 `kda_state_slot_policy`。

| profile 字段 | 场景键 | 场景值 |
| --- | --- | --- |
| `mamba_cache_dtype` | `kda_conv_state_dtype` | `"bfloat16"` |
| `mamba_ssm_cache_dtype` | `kda_recurrent_state_dtype` | `"float32"` |
| `VLLM_SSM_CONV_STATE_LAYOUT` | `kda_conv_state_layout` | `"SD"` |
| `cache_dtype` | `mla_cache_dtype` | `"bfloat16"`，仅表示已选条件，不补算 MLA 缓存 |
| 其他非空 settings | 同名 | 字符串原值；整数用十进制字符串；布尔值用 `"true"` / `"false"` |
| `speculative_config=null` | `speculative_config` | `"disabled"`，表示已确认不启用，不能误标未知 |
| `mla_attention_backend`、`moe_backend`、`cache_block_size`、`state_pool_slots`、`state_index_dtype` 为 null | 同名 | `value=null`，分别说明 Q01/Q02/Q03 技术缺口 |

身份键依次记录 profile ID、原字节哈希、模型 commit、运行时 commit。`kda_state_slot_policy="valid_positive_active_slot"` 将 C4 已有的有效正 slot 假设显式化；不生成具体 slot 编号，不推断池槽数。

其余旧键在新计划中的定义：

- `mla_cache_representation="latent_kv"`。
- `kda_state_dtype=null`，原因明确为“卷积状态与递推状态采用不同格式，分别查看两个字段”，不是缺失配置。
- `compute_dtype`、`accumulation_dtype`、`quantization_materialization` 继续为 null，并保留逐算子/布局核验原因。
- `parallelism="TP=PP=DP=DCP=PCP=1;EP=SP=false"`，与 profile 的各并行键交叉校验，不能仅比较这条摘要。

KnownText 已知值的 reason 为 null；未知值必须有原因。新计划构造器生成统一原因文本，校验器对键和值作严格比对，对未知原因检查非空及适用性，不从自然语言解析配置。场景 evidence 记录 R01～R13、profile 哈希、适用范围及来源。

第一步实现中，外部传入的新计划 Scenario 先经严格结构和条件值校验，再由同一份已核验 profile 重建适用的原因与场景 evidence；不采信任意自由文本来判断配置，也不修改调用者的对象。旧计划保留原校验与序列化行为。

Tensor 的 `storage_dtype` 仍沿用已有 `BF16` / `FP32` 命名；映射为 `bfloat16→BF16`、`float32→FP32`。profile 精度条件不覆盖 Tensor 的 `compute_dtype` 或 `accumulation_dtype`。

## KDA 状态与容量范围

令 `H`、`D`、`W` 分别为固定配置的头数、头维和卷积宽度。每个 KDA 层仅表征一个活动请求的有效正 slot，步前/步后的两个 Tensor 继续引用同一个 storage。

| 对象 | 逻辑 shape 不变 | 活动 slot 的 stored_shape | 存储格式 | 已核验有效数据 |
| --- | --- | --- | --- | --- |
| conv_history | `[1,3,H,D,W-1]` | `[W-1,3HD]` | BF16 | `3HD(W-1)×2 B` |
| recurrent | `[1,H,D,D]` | `[H,D,D]`，轴为 H/V/K | FP32 | `HD²×4 B` |

stored_shape 描述 Tensor 对应的活动 slot 视图，不是 backing pool 的 shape；池槽数、保留 null slot、padding、分配粒度及额外副本仍未知。每个 Tensor 的 evidence 必须随 shape 一同说明这一范围，不能仅在文档中限定。

每个状态 `Storage.capacity` 使用：

```json
{
  "value": null,
  "unit": "B",
  "status": "incomplete",
  "reason": "仅核验一个活动请求的有效状态数据；完整池槽数、保留槽和分配开销尚未核验。",
  "known_subtotal": 6291456,
  "formula_ref": "docs/M2_RUNTIME_INTEGRATION_SPEC.md#kda-状态与容量范围",
  "evidence": {
    "status": "conditional",
    "reference": "docs/M2_RUNTIME_BASELINE_SPEC.md#核算口径",
    "explanation": "FP32 递推状态有效 payload 为 96×128×128×4 B；不是完整状态池容量。",
    "assumptions": ["新计划显式选择固定 profile；B=1、TP=1、有效正状态槽。"]
  }
}
```

例中的数值仅对应真实配置的单层递推状态。实际输出还须在 Tensor/节点证据中携带固定运行时文件及哈希清单，不能只留下本规格的引用。

沿用 F-STORAGE-1 和 F-C-RESIDENT-1：父级对 storage ID 做集合并集，容量小计仅计一次有效数据，不按 state_input/state_output 双计。不额外创建一个包含同样 payload 的“完整池”storage；完整池的不确定性保留在同一容量 Metric 中。`resident_capacity` 仍表示已有范围内的驻留容量，并持续为 incomplete，不改名为有效状态总量或硬件最低容量。

新计划中涉及这些状态的父级容量 Metric 也须说明“小计含活动状态有效数据，完整池仍未知”，不能只依赖叶级说明；旧计划的汇总说明不变。状态位于有效正槽是分析假设，不是对服务器池分配或初始化过程的实测确认。

容量小计与访问字节分别计算。状态池容量未知并不阻止在已核验活动 slot 上按 `HD²×4` 计算一次状态读取；不得从 `Storage.capacity.value=null` 推断该读取为零或必须未知，也不得把容量小计自动转成每步读写量。卷积状态容量接入不等于卷积访问计划已完成。

### 两类可选副本

条件 `kda_decode_backend != triton OR kda_spec_decode_backend == flashinfer` 在固定 profile 下为 false。保留原有两个 storage ID 和对应模块归属，将容量设为 `known/value=0`，证据说明“不分配该额外副本”。

这只涉及 `convolution.runtime.decode_weight` 和 `output_norm.runtime.decode_weight`，不能删除基础参数、将所有 workspace 设零或推断整个 output norm 已核验。副本没有 Tensor 引用时仍通过 `resident_extras` 归属模块；展示必须保留这些可检索的条件零记录。

## 融合区域的逻辑访问归属

### 区域和语义树不是同一边界

固定源码中的 `fused_recurrent_kda_packed_decode` / `fused_recurrent_kda_packed_decode_kernel` 包含状态更新及输出；逻辑图的 `attention.recurrent_write` 却是 `attention.recurrence` 的同级节点。因此区域成员必须是显式集合，不能仅选 recurrence 的后代。

内部增加 `VerifiedAccessRegion`，包含稳定 region ID、profile/来源身份、成员 operator ID、边界 buffer、方向、元素数/字节/未知原因、唯一计费 owner、语义 Tensor 对应关系及被替换的旧计划 ID。它不是 Artifact 的新增字段，也不是用户可提交的自由形式输入。

区域包含 recurrence 下全部逻辑叶节点和同层 `recurrent_write`；不含卷积、卷积历史写回、投影、gate_heads 视图、输出 Norm 或输出门。新计划必须交叉核对实际节点种类、输入输出关系和配置，不以中文标签或仅字符串前缀认定区域。源符号和访问范围以固定证据为准。

### 边界访问到叶节点的映射

以下 ID 均以同层 `attention.` 为前缀。每条逻辑边界访问只收费一次；给叶节点归属是一种确定性记账规则，不表示实际 kernel 分拆或每个算子具有独立的外存访问。

| 边界 buffer 与方向 | 唯一计费叶节点 | 语义对应 | 首批字节状态 |
| --- | --- | --- | --- |
| packed Q 的读取 | `recurrence.q_l2.cast` | `convolution.q.out` | `HD×a_qkv`，宽度未知 |
| packed K 的读取 | `recurrence.k_l2.cast` | `convolution.k.out` | `HD×a_qkv`，宽度未知 |
| packed V 的读取 | `recurrence.error` | `convolution.v.out` | `HD×a_qkv`，宽度未知 |
| raw_gate 读取 | `recurrence.gate_bias` | `gate_heads.out` | `HD×a_gate`，宽度未知 |
| raw_beta 读取 | `recurrence.beta_sigmoid` | `b_proj.out` | `H×a_beta`，宽度未知 |
| A_log 读取 | `recurrence.a_exp` | `recurrence.A_log` | 头部/绑定核验后 `H×4 B` |
| dt_bias 读取 | `recurrence.gate_bias` | `recurrence.dt_bias` | 头部/绑定核验后 `HD×4 B` |
| recurrent state 读取 | `recurrence.state_float` | `recurrent.before` | `HD²×4 B` |
| state_index 读取 | `recurrence.state_float` | 运行时 `state_indices`；逻辑寻址仍未展开 | 单个索引，存储宽度未知 |
| output 写入 | `recurrence.cast_back` | `recurrence.cast_back.out` | `HD×a_out`，宽度未知 |
| recurrent state 写入 | `recurrent_write` | `recurrent_write.out`，与 before 同 storage | `HD²×4 B` |

Q/K/V 是同一 packed 输入的三个不重叠通道范围，拆行仅用于归属，不能同时再收一份 `3HD` 的 packed 读取，也不因此创建三个物理缓冲区。gate、beta、输出精度分别未知，不强制与 QKV 共用字节宽度。已有 C4 辅助函数的统一 `activation_bytes` 测试参数不成为产品的精度约束。

state_index 尚无独立的语义 Tensor。内部区域记录须保留具名 runtime buffer、固定函数参数来源和未知原因，并在 owner 的 Metric 证据/原因中列明；不能假借 `metadata.addressing.out` 的逻辑 `[1]` shape 当作已核验索引，也不能虚构一个 int64 Tensor。普通 AccessPlan 仍要求 Tensor 与 owner 有真实关联；不能为这一例外放宽所有引用校验。

### 覆盖与替换规则

1. 先验证完整区域成员和全部边界项。每个 `(region_id, direction, buffer, range)` 访问项只能归属一个 owner；一个 owner 可以承担多个不同访问项。区域交叠、成员缺失、错误 shape/别名、同一访问重复计费或未知分支条件均不得激活。
2. 将区域访问分配到上述叶节点，保留各叶节点全部逻辑算术计数。删除被替换的 C3 `recurrence.a_exp`、`recurrence.gate_bias` 参数读取计划，再安装新计划；不能两个版本叠加。
3. 已核验的区域内部边不再逐 Tensor 读写收费。仅当区域成员覆盖检查完成，才可将未承担边界访问的方向记为条件 known 0，并附“融合边界口径下无独立物化/访问”的证据；零不等于没有计算或硬件内部数据传递。
4. `update` 到 `readout`、`recurrent_write` 的数据是区域内中间量，不另收一次完整 state 写入和读取。跨步持久写只归属 `recurrent_write` 一次。该 sibling 是区域的一部分，不能被漏掉或另按旧规则收费。
5. 含未知边界的 owner 使用 incomplete/null 和已知小计。纯未知访问不能变成已知零；实现继续沿用 Metric 的 unknown/incomplete 规则。剩余卷积、投影和输出 Norm 等非区域节点不受此零访问规则影响。
6. 父级逻辑读写仍只相加直接子节点，不再叠加“区域总量”。C4 recurrence 边界对账须聚合本表全部 owner，包含 sibling `recurrent_write`；仅取 recurrence 子树的写入值会漏掉状态写回。

这一实现需要内部区域校验器和普通 AccessPlan 分开处理，并明确移除/覆盖白名单；不能直接把整个区域 AccessPlan 挂到模块上，绕过当前“资源元数据必须引用算子”的检查。

所有参与区域计费的叶节点读写 Metric 必须保留 region ID、计费口径、所承担的 buffer/方向及未知原因；条件零值也附同样的区域依据。使用现有 evidence 字段及固定来源引用，不把这些说明作为前端重新计算或推断 runtime binding 的输入。

## 来源与产品证据

新计划在原产品的 8 个运行时文件之外，加入 C4 已使用的 3 个固定文件，合计 11 个：`cache.py`、specialized Decode 入口、MLA cache insert 实现。新增清单使用已有 `SourceSnapshot.files`，从原 M0 收据核验路径、大小、哈希及采集时间，不引入另一个 upstream commit。旧计划仍是原来的 8 个文件。

直接依据包括：

- [KDA 构图实现](../src/model2hardware/kimi3_ops.py)：状态 ID、别名、recurrence 与 sibling state_write 的关系。
- [运行时配置与状态布局实现](../src/model2hardware/runtime_baseline.py)：R01～R13、状态 payload、可选副本和参数头部校验。
- [固定 packed recurrence 源码](../sources/runtimes/vllm/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py)：有效正 index、packed Q/K/V、state 读写与内部融合范围。
- [来源加载器](../src/model2hardware/snapshots.py)及[M0 收据](../evals/m0/baselines/kimi3-c7945ea0/manifest.json)：完整快照身份及各文件摘要。

新结果必须重验配置与权重头部；不能信任可编辑 Artifact 中的已填容量或 C4 报告中的数值。缺失必要来源文件、哈希冲突、参数 shape/dtype 不符时失败；如果受支持的部分元数据输入中缺少某参数条目，则相应容量/读取保持未知，不能补造。A_log 的 checkpoint 填充尾部不计入已 narrow 的逻辑参数读取。

新路径只更新已解决条件的证据，避免既写“后端未选择”又写“已选择 Triton”。未闭合的激活/index、状态池、Norm/输出等原因仍保留。C4 的 `selected=true` 不复制成产品 kernel 绑定；产品 `runtime_bindings=[]`、器件 `unavailable` 状态保持，节点通过现有证据区说明核算依据。

## 入口与产物

以下入口已接入状态、指定条件零副本和 packed recurrence 融合边界访问。第三步使用新的 `fused_access/` 子目录，保留第一步 `configuration/` 和第二步 `state_copies/final/` 的原产物；本批仍不是全部 KDA 容量/流量分析：

```bash
.venv/bin/model2hardware scenario \
  --target-tokens-per-second 20 \
  --runtime-profile evals/m2/kimi3_runtime_baseline.json \
  --output outputs/m2c5/fused_access/kimi3_decode_scenario.json

.venv/bin/model2hardware build-kimi3 \
  --target-tokens-per-second 20 \
  --history-tokens 4096 \
  --runtime-profile evals/m2/kimi3_runtime_baseline.json \
  --output outputs/m2c5/fused_access/kimi3_decode.json \
  --nodes-csv outputs/m2c5/fused_access/kimi3_decode.nodes.csv

.venv/bin/python scripts/export_m3.py \
  outputs/m2c5/fused_access/kimi3_decode.json \
  --output-dir outputs/m2c5/fused_access/report
```

20 Token/s 仅为示例，仍无默认速度；不传 profile 时原命令不变。配置为空、文件不可读或内容非法不能等价于未传参数。

Python 的场景构造与 `build_kimi3_decode` 已增加可选 keyword-only `runtime_profile_path: Path | None = None`。CLI 读取并验证 profile 一次，再在内部把不可变配置传给构造/分析；外部直接调用构建器时仍重验场景与 profile 对应关系。共享加载器已拆至 `runtime_profile.py`，固定身份放在 `source_ids.py`，避免 runtime_baseline→kimi3→scenarios 的循环导入；保留 C4 原入口、加载器导入位置及输出。

沿用成功 0、输入/契约错误 2、文件错误 3，以及现有 stderr JSON 类别；不回显整个输入。Artifact 输入上限仍为 256 MiB。生成物不得超限后再交给导出器，禁止截断数据；沿用拒绝覆盖不同内容与符号链接的规则。

新 JSON/CSV 保存至 `outputs/m2c5/`；再用现有 `scripts/export_m3.py` 导出至新的子目录。旧报告和 `previews/` 不自动替换。JSON 保存完整 profile 条件、Tensor、storage 和证据；CSV 的既有列保持不变，包含新 plan、指标状态/小计/原因/来源，但不声称它能还原整个 Artifact。

离线 HTML 必须显示所选 plan/条件、状态池“总量未知；已知小计”、不分配副本及节点访问口径，完整 JSON 仍可下载。M3 只读取结果，不拼接 C4 数值、不按 dtype/shape 重算容量。若现有展示不能清楚呈现范围，补展示规格后再交付，不以隐藏限定文字换取数值完整感。

## 验收样例与退出条件

### 独立数值样例

下表来自固定配置和已审阅公式；第三步已用真实产物独立核对，见实施记录。真实层数及参数从配置读取，不硬编码在分析器中。

| 范围 | 手算或闭式期望 | 限制 |
| --- | --- | --- |
| 小图 H=2、D=4、W=4 | conv payload=144 B，state payload=128 B，合计 272 B | 两个状态各计一次，不乘步前/步后数量 |
| 小图参数头部齐备 | recurrence 读已知小计 `8+32+128=168 B`，写已知小计 128 B | 激活/index/output 未知，两个完整总值均 null |
| 小图独立显式测试宽度 | QKV/gate/beta/output 均 2 B、index 4 B 时，读 `48+16+4+8+32+128+4=240 B`，写 `16+128=144 B` | 仅隔离公式夹具，不把这些宽度回填真实 profile |
| 真实单层 H=96、D=128、W=4 | conv=221184 B，state=6291456 B | 仅活动 slot payload |
| 真实 69 层 | 138 个状态 storage 的 payload 合计 449372160 B | 每个状态容量仍 incomplete；全池 null |
| 真实可选副本 | 138 个指定副本，各 known 0 B | 不能把其他未知 storage 置零 |
| 真实 recurrence 区域集合 | 读已知小计 437528448 B，写已知小计 434110464 B | 包含全部 owner；读写完整总值仍 null，不是全模型流量 |

真实根节点的变化还须独立对账：在其他 C3 规则不变时，驻留已知小计增加 449372160 B；读取已知小计只增加 434110464 B 的 state 读取，因为 A_log/dt_bias 已在 C3 计过；写入已知小计增加 434110464 B。不能把整个 C4 recurrence 读取小计直接加到 C3。

### 验收清单

| ID | 必须通过的检查 |
| --- | --- |
| RI-A01 配置 | profile 全字段/类型/大小/重复键/commit/哈希、KnownText 映射、disabled 与未知的区分；不同字节同值输入的哈希行为 |
| RI-A02 计划隔离 | 旧默认不变；新计划必须显式选择；缺 profile、旧新混搭、未知 plan、篡改条件与不支持组合拒绝；validate 仍为结构检查 |
| RI-A03 状态 | 独立小尺寸公式、SD 轴顺序、BF16/FP32 分离、before/after 别名；格式已知而完整池容量未知；共享 storage 汇总只计一次 |
| RI-A04 副本 | 指定条件 false 得 known 0；基础权重不变；138 个副本仍可检索且有模块归属；其他 workspace 未知 |
| RI-A05 区域覆盖 | 成员集合包含 sibling recurrent_write；owner/Tensor 关系、buffer 范围完整；删除成员、增加未映射边界、重复归属和区域交叠均失败 |
| RI-A06 读写与去重 | 独立逐项边界和父级汇总；A_log/dt_bias 替换不叠加；state 读写各一次；packed 三段与完整 buffer 不双计；内部零不跨出区域 |
| RI-A07 未知与失败 | 参数条目缺失保持未知，已登记文件缺失/篡改与格式冲突失败；index 不默认 int64，激活不默认 BF16；未知父值不变成完整值 |
| RI-A08 旧路径回归 | 旧 C3 JSON/CSV、旧 M3 四文件与 C4 报告重复生成一致，JSON Schema 不变；不向旧来源清单追加新文件 |
| RI-A09 新产品回归 | 新 JSON/CSV 与规范化回读一致、重复构建确定；新快照列全 11 个运行时来源；不超过读取上限；R 改变不改每步量，合法 S 边界不改 KDA 状态 payload |
| RI-A10 图与数字一致 | 逻辑节点/Tensor/关系、MAC/FLOPs/special_operations 与旧图一致；状态和访问仅按本规格改变；HTML 原样显示未知/小计/范围，完整下载一致 |
| RI-A11 工程 | `make preflight`、受影响导出/浏览器回归通过；保留来源校验和独立 golden，不用被测函数生成全部期望值 |
| RI-A12 审阅 | 新报告使用新哈希与截图/数值对照，由 Reviewer 确认容量范围、零值、融合计费解释可读；旧 M3 图审结论不自动沿用 |

单元测试须覆盖“输入容量被篡改但不被采信”和“同一分析对象重复处理不重复加证据/副本/访问”。局部规则可以复用内部实现，但真实关键小计应按上表独立整数公式核对，不能只把新实现与共享同一函数的 C4 输出互相比对。

首批退出条件是：已评审的新计划可从固定来源产生 KDA 接入结果，状态/副本/融合访问通过上述检查，并能在现有导出链路中清楚呈现。通过不关闭 M0/M2 整体，不宣布 KDA 全部容量/流量或 M4 已完成。

## 实施顺序与后续关口

1. **配置与兼容层**：按已采纳的 RI-D01～D06，落实 profile 映射、新 plan 和入口、来源清单及旧行为回归。不单独将仅有新 plan 名称的产物交付为“KDA 接入完成”。
2. **状态与副本**：接入两类状态 dtype、stored_shape、容量小计和条件零副本，补独立字节/去重测试，池总量保持未知。
3. **区域访问与导出**：实现区域校验、叶节点归属和旧计划替换，核对 C3/C4 差额，再生成新 JSON/CSV/HTML 和审阅材料。

Q01～Q05 继续按原基线表处理；KDA 激活/index 的来源核验可以同步进行，但取得新证据后须审阅再扩大首批已知字段，不能借接入顺便填满未知值。完整 runtime binding、需求换算与预算留 M4。HTTP 服务是否恢复及入口另行授权，本规格不隐含恢复该功能。

## 第一步实施与验证记录

2026-12-06：用户要求执行下一步；中断后补齐导出核对和交接文档。当前完成配置层，不改变资源数值，不将第一步等同于本规格全部退出条件通过。

- `scenario` / `build-kimi3 --runtime-profile PATH` 及对应 Python 参数可用；旧默认不变，新旧 plan 混搭、缺 profile、条件篡改和来源冲突拒绝。同次构建只读一份 profile 原字节，原始哈希进入场景；不探测设备或读取环境默认值。
- 新计划保存 11 个固定运行时来源，旧计划仍为 8 个。场景及根节点 evidence 明示“仅配置接入”；已解决条件的说明同步更新，但 Tensor 布局/格式、容量、读写与算术数值不提前变化。`formula_version=m2-resource-1`，`runtime_bindings=[]`，`partial/not_verified` 保留。
- 新增 58 项配置、计划隔离、读一次、文件错误、大小边界、schema 与兼容测试；`make preflight` 共 525 项测试、Ruff/格式、mypy、311 个来源哈希及 695 项 M0 审计通过。
- 真实新旧图逐项对账：18392 节点的语义结构、18954 Tensor、18142 storage 的数值字段及 98563 条指标的数值字段不变；仅配置、来源及相关说明变化。新 Artifact 为 171471972 B，小于 256 MiB；SHA-256 为 `e1196fa3345ff3265f3102ff3bafb00715350ba6d15a13a00c0c8a9409762342`。重复构建 JSON/CSV 字节一致。
- 旧 C3 JSON/CSV、C4 审计 JSON/CSV 与 M1 Schema 均与历史文件逐字节相同；旧 M3 四文件与 `outputs/m3c/kimi3_decode_m3c/` 相同，HTML 与当前精选预览相同，不自动更新 `previews/`。
- 新离线 HTML 位于 `outputs/m2c5/configuration/report/report.html`，SHA-256 为 `5f198efa3e61a50e11c4543900d706268667224d7511aa9817e3e217ffc6903a`。现有交付审计核验全部原字段、展示记录、556 个数据块及 JSON/CSV 下载数据一致；本步未重跑浏览器、未生成新截图，也未进行人工图审。

机器可读证据保存在 `outputs/m2c5/validation/compatibility.json`、`legacy_export.json` 和 `data_audit.json`。`configuration/` 是第一步开发产物；后续数值接入须使用新的输出子目录，不能覆盖它或旧 C3/C4/M3 报告。

| 验收范围 | 当前状态 |
| --- | --- |
| RI-A01、RI-A02、RI-A08 | 配置、计划隔离及旧路径技术回归通过 |
| RI-A03～RI-A07 | 状态/副本/融合访问及其数值缺口留第二、三步；不能用旧测试代替接入验收 |
| RI-A09、RI-A10 | 第一步确定性、来源、结构和导出数据一致性通过；资源接入后的对账待完成 |
| RI-A11 | 工程及导出数据检查通过；新报告浏览器回归待资源接入后完成 |
| RI-A12 | 人工审阅未完成，仍需 Reviewer |

上表记录第一步完成时的范围；第二步的当前结果见下节，不能将历史配置层结果当作最新资源结果。

## 第二步实施与验证记录

2026-12-06：按用户授权接入“状态与副本”，实现位于 `runtime_state.py`。在构建器重验 profile、配置和来源，并完成 checkpoint 绑定与 C3 布局登记后应用；不提供给任意旧 Artifact 打补丁的入口，不读取 C4 数值作为输入。

- 两类状态的逻辑 shape、别名和算术计数不变；活动 slot 的 stored_shape / BF16 或 FP32 已接入。逐项校验角色、形状、共享关系、节点及副本归属后才修改，非法目标拒绝；重复处理不追加重复证据。已有容量不被采信，从固定配置重新核算。
- 状态容量仍为 `incomplete/value=null`，小计仅为一个有效正 slot 的 payload；Tensor、状态写回节点、Attention 及所有涉及这些 storage 的父级驻留指标带范围说明。保留未知池槽数、null slot、padding 和临时峰值；不创建重复的完整池 storage。
- 只将指定两个额外副本置为有条件 `known 0`，保留 ID 和模块归属、基础参数和其他工作区。源文件 URL/哈希与 profile 哈希进入证据，不把存储 dtype 写入 compute/accumulation dtype。
- 新计划资源版本为 `m2-resource-2-kda-baseline`，场景和根节点明确“第二步、融合访问尚未接入”；只表示状态/副本规则生效，不表示第三步已完成。旧路径保持 `m2-resource-1`。逻辑读写仍沿用 C3；容量小计不自动变为每步访问量。

本步产物及验证记录在 `outputs/m2c5/state_copies/`；最终 JSON/CSV/HTML 使用 `final/`，初次构建和旧路径重建另外保留。完整池容量和完整模型资源仍未知，`partial/not_verified`、`runtime_bindings=[]` 不变。下一步为第三步“区域访问与导出”：校验包含 sibling `recurrent_write` 的融合区域，再替换/去重既有参数访问计划；不能直接叠加 C4 小计。

第二步技术验证：

- 新增 30 项专项测试：独立 H=2/D=4/W=4 公式、SD 布局、异构精度、别名去重、父级范围、指定零副本与基础参数保留、重复处理、篡改容量重算、异常关系/布局/profile 拒绝、历史长度与速率不影响状态 payload。专项 30 项通过；最终 `make preflight` 共 555 项测试、Ruff/格式/mypy、311 个来源哈希及 695 项 M0 核验通过。
- 真实图逐项对账通过：18392 节点、18954 Tensor、18142 storage、98563 条指标；276 个 state Tensor 共享 138 个状态 storage，合计有效 payload 449372160 B。根节点驻留已知小计由 44445568 增至 493817728 B，完整值仍为 null；138 个指定副本为 known 0。所有非容量指标数值不变，根逻辑读取/写入小计增量均为 0。本步不能套用第三步预计的 state 读写增量。
- 旧默认 JSON/CSV、旧 M3 四文件、C4 审计 JSON/CSV 及 JSON Schema 与历史字节一致；新 JSON/CSV 重复构建一致。新 JSON 172334683 B，小于 256 MiB，SHA-256 `d3e85db7360c3bf237342eab4c3f4b096218cf4426a62c48dc1767b44e481209`。
- 新导出四文件重复生成一致；全字段交付审计通过，含 557 个数据块、23561 个关系、3313 条 evidence、2197 个 view、138 个无 Tensor 引用的条件零 storage，以及内嵌 JSON/CSV 下载一致性。HTML 为 17944158 B，SHA-256 `34f3981b6ec1afce0d54f2f5064f92a7d0476e7b1aad851806d7eec7eabca653`。没有修改展示模板或在显示层重算数值。
- 证据在本步 `validation/state_copy_audit.json`、`compatibility.json`、`repeated_export.json` 和 `data_audit.json`。当前精选预览仍为原 M3 哈希；未运行新浏览器测试、未读取图片或进行人工图审，不把数据审计称为视觉通过。

| 验收范围 | 第二步完成时状态（历史） |
| --- | --- |
| RI-A01～RI-A04、RI-A08 | 配置/隔离、状态/副本及旧路径技术回归通过 |
| RI-A05、RI-A06 | 融合区域覆盖、边界访问与替换去重留第三步 |
| RI-A07 | 本步格式/来源/未知传播检查通过；区域访问的缺失参数/index 等核验仍须第三步完成 |
| RI-A09、RI-A10 | 第二步数值、确定性、来源与导出数据对账通过；融合访问接入后须再核验 |
| RI-A11 | 本步完整预检和导出数据通过；新报告浏览器回归仍待第三步 |
| RI-A12 | 新报告人工审阅未完成，仍需 Reviewer |

## 第三步实施与验证记录

2026-12-07：中断后继续完成“区域访问与导出”。`kda_access.py` 根据固定配置、权重头部和 profile 构造明确的 33 个算子成员及边界表；`access_regions.py` 在全部覆盖检查通过后编译叶节点读写 Metric，再由原 `resource_analysis.py` 汇总。它们不是新增 Artifact 字段或可自由提交的产品接口。

- 区域包含 32 个 recurrence 后代算子及同级 `recurrent_write`，共 69 个区域；核对实际 operator、parent、输入/输出、shape、状态格式/别名、外部消费者、访问范围和替换白名单。缺成员、额外边界、重复或交叠区域、无关 Tensor、条件冲突均拒绝；失败不修改原 IR/计划，重复编译确定。
- 替换每层既有 `a_exp` / `gate_bias` 参数读取计划，不直接叠加 C4。packed Q/K/V 按不重叠范围计一次；持久 state 只读一次、写一次，写归属 sibling。已覆盖的内部方向记条件零，证据明确“融合边界口径下无独立物化/访问”，不表示没有计算或硬件内部传递。
- 参数读取重新核验头部与绑定，A_log 不含填充尾部；不采信可编辑容量。激活、gate/beta、output 与 `state_indices` 存储宽度保持未知；index 仅为具名运行时 buffer，不新增伪 Tensor，也不放宽普通 AccessPlan 的引用校验。每条计费证据包含 region、owner、buffer/方向、profile 哈希、固定源码符号/哈希及参数来源。
- 新计划继续使用 `m2-resource-2-kda-baseline`；场景/根节点范围说明同步更新，卷积及输出 Norm 等区域外访问不套用内部零规则。状态容量结果沿用第二步，计算精度、语义/关系、算术与其他叶节点访问数值不变；没有修改显示模板或在前端重算数据。

### 数值与兼容性核对

| 核对对象 | 第三步结果 |
| --- | --- |
| 语义结构 | 18392 节点、18954 Tensor、18142 storage、98563 条指标；未新增 kernel 层或 index Tensor |
| 状态与指定副本 | 与第二步 Tensor/storage 原字段相同；有效状态 payload 449372160 B，138 个额外副本条件零 |
| 69 个融合区域的读/写已知小计 | 437528448 / 434110464 B；包含 sibling 写回，不是全模型或 HBM 流量 |
| 根节点驻留已知小计 | 493817728 B；与第二步相同，完整容量 null |
| 根节点读/写已知小计 | 478226304 / 434110464 B；相对旧 C3 各增加 434110464 B，完整读/写 null |
| 逻辑算术 | MAC 小计 114661310464、FLOPs 小计 229826999403；各节点数学指标与旧图一致，不是完整模型总数 |

独立逐层整数对账及变化范围记录见 `outputs/m2c5/fused_access/validation/fused_access_audit.json`。节点含条件的标签可以更新，例如输入转换说明从未选择变为已选择 BF16、物化仍未知；这是说明变化，不是新增计算精度或语义结构。

- 新 JSON/CSV 两次构建、JSON 规范化回读、四文件重复导出字节一致；旧 C3 JSON/CSV、C4 审计 JSON/CSV、旧 M3 四文件与 M1 Schema 均与历史字节一致。旧 C4 仍只审计旧 C3，不接受新计划输入。
- 新增 44 项区域/访问测试：独立 168/128 B 未知边界样例、240/144 B 显式宽度样例及不同 gate/beta/output 宽度、缺失参数、容量篡改、成员/边界/别名/来源/profile 异常、幂等、父级去重和 R/S 不改 KDA 每步访问量。全部 `make preflight`：599 项测试通过，Ruff/格式/mypy、311 个来源哈希和 695 项 M0 核验通过。
- 现有全字段交付审计通过：584 个数据块、23561 个关系、7659 条 evidence、2197 个 view，以及全部节点/Tensor/storage/指标和内嵌 JSON/CSV 下载一致。记录在 `validation/data_audit.json`；它证明数据传递，不替代独立公式测试。

| 文件（`outputs/m2c5/fused_access/report/`） | 字节数 | SHA-256 |
| --- | ---: | --- |
| `analysis.json` | 178157860 | `01e43606919182ac6d70d0c56b34701536475204721e1fb9e027aa7e25cf06a0` |
| `nodes.csv` | 73927222 | `f7ae5583ebae4547ba573431d40b742f52b2f4036b6edd6bf26f5062c4e25d2d` |
| `report.html` | 19402942 | `74bf0ee0b5c55c490d3c5e306385c4e7ce3ffb9f651d64fc564fc01b053f2563` |
| `export_manifest.json` | 46904 | `25bbeb7f70ae32073ee25258f862633137f008442568080dde97586bf7ca0cdf` |

输入 JSON 小于 256 MiB。完整/重复/兼容产物分别位于本步根目录与 `report/`、`repeat/`、`compatibility/`，机器核验记录在 `validation/`。旧报告、来源、契约、依赖/锁文件、CI 及 `previews/` 未更新；精选预览仍是原 M3，不是本次新报告。

### 浏览器与待人工审阅项

复用已批准的隔离 Playwright 1.56.0、Chromium 141.0.7390.37 和 Firefox 142.0.1；不新增产品依赖。两种浏览器均只复制 HTML、断网打开，完成真实大图及合成小图 smoke/交互和边界夹具回归：下载字节一致，导航、搜索、箭头、历史、抽屉及损坏数据/解压失败用例通过，无控制台错误或外部请求。首次沙箱内浏览器因 socket 权限无法启动，改经批准在沙箱外运行隔离测试，不修改产品。

`evals/m3/browser_interaction.py` 新增仅对该新 plan 启用的六类 KDA 详情检查：活动状态池小计、条件零副本、含未知 index 的状态读取、sibling 写回、区域内部零和根节点小计；核对分类详情文字及原始指标。记录为 `validation/interaction-{chromium,firefox}.json`，其余分别为 `smoke-*`、`synthetic-*` 和 `boundaries-*`。截图保存在 `review/`，AI 未读取或进行像素验收。

Reviewer 请打开本次 `report/report.html`（核对上表哈希），通过高级定位或全局搜索逐项检查下列对象；前缀为 `kimi3.decode.baseline.decode.layer.000.attention`：

| 定位对象 | 应看见的含义 | 截图（两浏览器同序号） |
| --- | --- | --- |
| storage：`.recurrent.storage` | 完整池未知；有效 payload 小计 6291456 B | `review/*-kda-00.png` |
| storage：`.convolution.runtime.decode_weight` | 指定条件下不分配额外副本，known 0；不是基础权重为零 | `review/*-kda-01.png` |
| node：`.recurrence.state_float` | 读完整值未知、小计 6291456 B；含未知宽度 `state_indices` | `review/*-kda-02.png` |
| node：`.recurrent_write` | 唯一 state 写回 6291456 B；属于融合区域但在 recurrence 子树之外 | `review/*-kda-03.png` |
| node：`.recurrence.update` | 内部边界读写条件零，计算没有被删除；不是没有硬件数据传递 | `review/*-kda-04.png` |
| node：`kimi3.decode.baseline`（不加前缀） | 驻留/读/写仍为总量未知，明确小计和适用范围 | `review/*-kda-05.png` |

截图只是审阅材料；请在交互报告内展开证据，确认范围、零值、融合计费说明和长文本可读。旧 HTML 的人工结论不能沿用。发现问题请记录新 HTML 哈希、节点 ID、浏览器和现象。

### RI-A12 人工审阅结论

2026-12-07，本次对话用户反馈：“R1-A12审阅后没有问题”。消息中的 R1-A12 对应本文 RI-A12，登记为人工审阅通过，未提出修改项；审阅人记为本次对话用户，未提供姓名，不推断身份或具体审阅浏览器。

结论绑定上一轮交付的 `outputs/m2c5/fused_access/report/report.html`，SHA-256 为 `74bf0ee0b5c55c490d3c5e306385c4e7ce3ffb9f651d64fc564fc01b053f2563`；本轮复核原文件哈希一致，未重新生成或修改报告。上节保留交付时的定位清单供追溯，不再表示待审。

这是用户给出的人工结论，不是 AI 或自动化测试自行宣布图形通过。结合既有 RI-A01～A11 技术核验，本文规定的首批 KDA 接入退出条件已满足；仅限本报告版本及本批范围，不追认旧 M3 C 报告的独立人工签核，也不替代代码合并审阅。

| 验收范围 | 第三步后的当前状态 |
| --- | --- |
| RI-A01～RI-A10 | 配置、隔离、状态/副本、区域覆盖/去重、未知传播、确定性、兼容与数据对账技术检查通过 |
| RI-A11 | 完整预检、双浏览器大小图/边界回归通过 |
| RI-A12 | 用户于 2026-12-07 确认审阅后无问题，人工审阅通过；对象及哈希见上节 |

首批 KDA 接入的技术与人工验收已闭合。后续 Q01～Q05、全部状态池/激活/index、卷积物化、MLA/MoE 与临时峰值缺口继续按原规格推进。M4 需求换算/预算及完整运行时绑定、M5、HTTP 和 Profiling 均未在本批实施，M0/M2 整体不关闭；本次确认不授权自动开展新实现或更新精选预览。

## 评审记录

- RI-D01～D06：用户于 2026-12-06 整组确认接受，六项均按本文执行，不再重复征求确认。
- 确认依据：用户明确表示“文档中的 R1-D01～D06 六项接入建议，确认接受”；对应本文编号 RI-D01～D06。
- 实现状态：三个步骤及 RI-A01～A11 自动化技术核验完成；用户于 2026-12-07 确认 RI-A12 人工审阅通过，本规格首批退出条件已满足。
- 技术与图形验收：技术结果见上表，人工结论依据用户“R1-A12审阅后没有问题”的反馈，绑定上节报告哈希；不扩大为完整模型验收或代码合并批准。
- 设计修改要求：本次未提出；超出已采纳范围的契约调整仍须另行评审。
- 已确认的 R01～R13：继续有效，不因本次评审重新开放选值。
