# M2-F08-F · KIMI 3 Decode 算子计数与精度接入规格

2026-12-24 · **用户已整组采纳 F08-D01～D05，I04 已在两份显式 v8 配置接入 Top-K 条件比较并核验整图。** 第 7～9 节保留历史基线，第 10 节记录当前数值与验证。I05 离线数据、双浏览器及融合基准人工审阅通过，见第 11 节。F08 在显式 v8 范围内关闭，M2 保持开放。

## 1. 已采纳决策

保留产品当前的默认入口，新增两份显式 v8 配置。原运算图已呈现专家解码、投影计算与累加类型、MLA 同型透传。Top-K 条件比较仅写入对应叶的特殊操作指标。以 S=4096 为例，完成 I02 后，已知 FLOPs 小计由 229826999403 增至 278447371371，增量全部来自专家权重组缩放。MAC、已计逻辑流量和已计驻留字节均不变。

| 决策 | 已采纳方案 | 影响及限制 |
|---|---|---|
| F08-D01 | 通过现有 `--runtime-profile` 显式选择 v8，分别继承 v7 的融合和单独物化案例 | 默认、已有 profile、旧 JSON/CSV 和审阅结论保持原样。沿用现有 schema 和 UI |
| F08-D02 | 将 276 个专家格式叶表征为按组选中权重解码，每元素计一次逻辑组缩放乘法，另列一次解码请求。在 276 个专家投影出口登记 BF16 计算、FP32 累加的条件证据 | 每步增加 48620371968 FLOPs，另列同等数量的特殊操作请求。指数修正、加载期重排和重复解码不额外计入。保留无法确定的物化、实际传输与极值限制 |
| F08-D03 | 将 48 个 MLA 同型格式叶表征为无额外转换的逻辑边界。保留 24 个 cache_read 和 1 个 metadata.addressing 的未支持状态，补足原因和已计费用说明 | 未支持叶由 349 降至 25。保留部分分析，另列这 25 个叶的退出条件，不能据此宣称全算子支持 |
| F08-D04 | 仅在固定 CUDA 融合单组 896 选 16 路径，为 92 个 Top-K 叶写入每层 5584 次二元顺序比较等价数 | 只写该叶的 special_operations，明确含填充和归约折算。不加入 FLOPs，不与硬件指令、相等或控制判断混计 |
| F08-D05 | 分配置兼容、专家、MLA 与寻址、Top-K 与整图、离线验收五批实施 | 两案四场景均做数据对账。只提请人工审阅新融合基准 HTML。F09 单独判定 M2 完整性 |

D02 和 D04 的计数口径已确认。I02 起纳入逻辑反量化组缩放及解码请求，I04 起接入含填充的 Top-K 条件比较。I01 不提前改变这些计数。

## 2. 范围、入口和兼容性

限定文本单请求单步 Decode，B=1，目标为单请求 token/s。模型为 KIMI 3 固定提交 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，运行时为 vLLM v0.34.0 固定提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。继承 v7 的单设备 SM100 条件、无分片、普通 BF16 eager、无投机与额外量化覆盖、直接 MoE 归约、MLA 分投影、NoPE 和 Triton MLA。两案唯一的物化差异仍是 MLA 门控 sigmoid。仅作静态条件分析，不需要运行 GPU 或采集 Profiling。

| 配置项 | 融合基准 | 单独物化对照 |
|---|---|---|
| evals/m2 下配置 | kimi3_runtime_counts_fused.json | kimi3_runtime_counts_materialized.json |
| profile ID | kimi3.decode.unsharded.counts_fused.v8 | kimi3.decode.unsharded.counts_materialized.v8 |
| plan ID | kimi3.decode.vllm_0_34_0.latent_mla.counts_fused_v8 | kimi3.decode.vllm_0_34_0.latent_mla.counts_materialized_v8 |
| 上游 v7 配置 | kimi3_runtime_activation_fused.json | kimi3_runtime_activation_materialized.json |

- 新增固定条件清单 `evals/m2/kimi3_counts_conditions.json`，绑定前序完整条件、两份 v7 配置及来源收据、两份新配置、版本及案例。v8 继承对应 v7 的 settings，新增唯一固定项 `operator_count_case=k3_decode_counts_v1`，禁止混搭。I01 固定各文件原始 SHA-256。缺失、未知字段、类型不符、来源摘要冲突或案例不匹配时明确报错，不输出半成品，不降级。
- I01 仅接通配置，沿用 `m2-resource-17-activation-attention`。I02、I03、I04 分别使用 `m2-resource-18-expert-format`、`m2-resource-19-mla-format`、`m2-resource-20-decode-counts`。I05 复用 I04。每批保留独立输出目录。旧 v7 仅走 17，避免在选择公式时先命中通用 activation 分支。
- 保留 scenario、build-kimi3、validate、离线导出、256 MiB 输入上限和 `0.1.0-draft.1`。不修改 UI、presentation、CSV 列、schema、runtime_bindings 或 previews。不增加自动选择、设备推荐、时延或峰值接口。
- F08-A～E 的固定摘要仅作为八组 v7 回归输入。v8 接受原场景契约允许的历史长度与正目标速度，不将四场景做成产品白名单。产品只依赖受核验来源和条件，禁止读取 outputs、示例 HTML 或审计 CSV 作为公式输入。

## 3. 节点级变化

### 3.1 专家格式、精度与费用

依据 F08 覆盖规格第 5 节及 expert_compute_sources.json、expert_layout_sources.json、marlin_native_sources.json 和 F07 激活证据。只适用于经核验的 Marlin W4A16、E2M1、每 32 个 K 元素一个 E8M0 scale、BF16 输入、无零点、无 hook、无输入端路由加权、非原子且启用 FP32 归约的条件组合。

1. 对每层 gate、up、down 分别验证 router.topk、bank、gather、format、proj、激活输入和消费者关系，以及选中 16/896、无填充和权重头部。保留 ID、拓扑与 shape，将三种 unexpanded.*_format 改为 `mxfp4_group_decode`，support 设 represented，清空过期 unsupported_reason 并替换对应旧证据。gate/up 共用 w13 的互斥部分，down 使用 w2。
2. 令 T=16×3584×3072=176160768。每个格式叶按逻辑式 w=decode(E2M1)×scale 计 MAC=0、FLOPs=T。每元素的逻辑格式解码请求单列为 T 次 special_operations，按一个带组 scale 的编码权重恢复一个操作数定义。该请求计数只描述转换元素数，不再折算浮点工作量。scale 的位提取及指令数不另作推算。模板以 BF16 乘法修正指数是编码实现细节，不在数学定义外再收 T 次 FLOPs。一次性 INT32 重排、scale 置换和加载转换不按 token 计费。
3. 276 个格式输出的 compute_dtype 记为条件 BF16，accumulation_dtype 保持无累加说明。276 个投影输出的 compute_dtype、accumulation_dtype 分别为 BF16、FP32，均补 evidence。明确 BF16 指 MMA 输入，FP32 指累加，输出缓冲为 BF16。gate/up 使用合并缓冲，down 还要区分投影值与路由加权后的写回。只对已逐一证明对应独立存储的 Tensor 填 storage_dtype 和 stored_shape。其余保留未知及原因，不给寄存器片段分配全尺寸存储，不将 INT32 容器或 U8 头部当作计算精度。NodeMetric.precision 不把混合精度压成单一类型。
4. 原投影每叶 176160768 MAC、352321536 FLOPs 不变。每个 gather 的 88080384 B packed 与 5505024 B scale 只读一次，原合计 25829572608 B/步。368 份独立专家存储分量合计 1446456066048 B 不变。格式叶原本未知的独立读写继续未知，不补零，不再叠加 gather。down 的路由乘法沿用原有归属。
5. 保留 E8M0 码 0 位移后为零、255 不在有限值证明内、实际分布未读取等限制。禁止据此宣称全部数值等价、编译器行为或实际后端已验证。

### 3.2 MLA 与寻址

依据 F08 覆盖规格第 6、7 节，继承 F03 的缓存和 F06 的混合分组、寻址条件。

- 24 个 query_format 与 24 个 cache_format 改为已表征的同型透传，沿用 `identity` 和 F-C-MOVE-1，逐项验证同 shape、唯一来源与消费者、普通 BF16、无 FP8 和旋转。已确认没有独立转换，MAC/FLOPs 为 0，不生成特殊操作行，已知逻辑读写仍各 0 B。不得删除负责拼接、查询读取或状态写入的费用。
- 24 个 cache_read 继续保留 unexpanded.cache_read、unsupported 和三项算术未知。令 N=S+1，H=ceil(N/5760)，每层读小计 1152N+4H+4 B，写 0 B。补充已含当前行、复用 V、页号与长度，保留 scale 加载是否消除、额外访问和寻址计数未知。
- metadata.addressing 保留原占位与算术未知。生产端读写小计为 96+4H 和 56+4H B。消费端 744+24×(4H+4) B 已分布在 KDA 和 MLA 节点，不能再次加到生产端。保留 length 已计整数加法、93 条控制边和 224 条有效字段记录。持久表更新、额外填充、暂存及静态描述符沿 F08-D 单列，不加回产品。
- 25 个占位的退出条件为逐节点明确有效位置、页号、槽位、掩码和索引扩展的逻辑步骤，确定整数及特殊操作口径，补跨页、无效槽位、重复访问和未用行的独立样例，逐项与既有费用对账。物理编译或调度未知可继续标记，但不得凭零浮点转换判定整个节点已展开。该项列入 F09 前的缺口清单，不能靠忽略节点满足验收。

### 3.3 Top-K

仅命中可核验的 CUDA 融合、单组、896 选 16、FP32 校正分数和 INT32 输出时，在 92 个 topk_indices 叶按 `F-C-COMPARE-2` 记录 5584 次 special_operations。说明使用分数与索引组合键、有限同分选较小索引。4 个工作 warp、1 个归并 warp，含 128 个填充位置。

| 项目 | 每层 | 计入顺序比较 |
|---|---:|---|
| 局部排序 | 3072 | 是 |
| 归并排序 | 32 | 是 |
| 80 次 32 路最大值 | 2480 | 每次折算 31 次二元比较 |
| 旧最大值相等判断 | 2400 | 否 |
| SM100 条件下高字相等判断与双字归约 | 2560 个 lane 判断、160 个 warp 调用 | 否，属于同一归约的实现 |

每层 0 MAC、0 FLOPs，输出 64 B 已计。92 层合计 513728 次仅用于同类叶核验。父级 special_operations 维持未知，不能将比较、解码请求、整数加法和超越函数相加。其他配置仍用原规则，禁止泛化到其他 k、回退路径或未核验路由。

## 4. 实施批次与防回归要求

| 批次 | 交付 | 退出要求 |
|---|---|---|
| I01 | 两份显式 v8 配置、条件收据、兼容与否定测试 | 除身份和来源之外与对应 v7 一致。验证配置交叉、篡改、缺项及默认路径 |
| I02 | 专家格式与投影条件精度 | 276 对唯一配对，无重复费用，未支持叶 349→73。专家小例独立复算 |
| I03 | MLA 同型格式与剩余寻址说明 | 48 叶改为透传，未支持叶 73→25。保留两类未决节点及既有字节归属 |
| I04 | Top-K、整图汇总与 v8 覆盖台账 | 92 叶条件比较可追溯，特殊操作未知叶 117→25。八组逐字段差分、旧版本兼容与独立计数核验 |
| I05 | JSON/CSV、单文件 HTML 及人工审阅 | 重复导出、双浏览器离线验证、融合基准人工审阅。登记对应 HTML 完整 SHA-256 |

**实施顺序有约束。** 当前 expert_parameters.check_selection_ir、mla_cache 的规则与校验、addressing_consumer 及 F07 激活检查依赖原始占位。建议先完成继承条件核验与唯一归属计划，再在 v8 专用步骤按 ID、原算子、输入输出、别名和来源验证要替换的集合。用新语义和 OperatorSpec 同步计算最终资源，确保最终 IR 与汇总一致。若校验发生在变换后，应针对 v8 明确新期望，禁止放宽全局校验或先导出再改 JSON。缺失、重复、跨层、未消费计划和来源不符必须失败。

`resource_analysis` 会按未支持后代追加未知驻留项。解除占位后可能让格式叶的驻留状态由 incomplete 小计 0 变为已知 0。仅当已证明无额外持久对象时允许这项状态变化，按叶输出状态差分清单。无法证明则保留范围未知原因。父级按 storage ID 并集重算，保留基础/专家范围和池容量未知提示。不得把未知临时峰值当成驻留 0，也不能以旧的 unsupported 标志伪造未知来源。

## 5. 独立验收基准

下表为按 F08-E 两案四场景 v7 小计推导的 **v8 I04 预期**。算术两案相同，字节为单步逻辑读 / 写小计。所有根完整值仍为 null，status=incomplete。I01 不含专家增量，I02 起只增加 T×276 个 FLOPs。

| 场景 | S / 目标 token/s | MAC | v7 FLOPs | v8 FLOPs | 融合 B | 单独物化 B |
|---|---|---:|---:|---:|---|---|
| first | 0 / 20 | 104393654272 | 209253938283 | 257874310251 | 137537747924 / 532963332 | 137538337748 / 533553156 |
| baseline | 4096 / 20 | 114661310464 | 229826999403 | 278447371371 | 137650994132 / 532963332 | 137651583956 / 533553156 |
| rate | 4096 / 40 | 114661310464 | 229826999403 | 278447371371 | 137650994132 / 532963332 | 137651583956 / 533553156 |
| history | 8192 / 20 | 124928966656 | 250400060523 | 299020432491 | 137764240440 / 532963336 | 137764830264 / 533553160 |

1. 每案节点 18392、算子叶 16195、Tensor 18954。按 ID 检查输入、输出、消费者、存储别名和控制边。未支持集合须精确匹配 24 个 cache_read 和 1 个 addressing。保留 partial、not_verified、空 runtime_bindings 与原设备建议边界。
2. 对每一批从 v7 或上一批逐字段重建预期，不用新实现给自身生成期望。I04 的特殊操作未知叶 25 个，已知特殊行基准 4240、首槽 4216。48 个同型叶移除原未知特殊行，276 个解码与 92 个选择由未知转已知。首槽 24 个单元素最大值仍不生成特殊行。核对有值、未生成与未知三种状态。
3. 复跑 F08-E 的独立样例，另加 v8 专用的解码和组宽、同型条件、错误精度、选优及费用归属测试。原有 F08-A～E 的输入摘要和未知传播断言不改。跨页增加 S=5759、5760，目标速率变化保持单步值不变。两案只允许已有 MLA 物化在读写小计上各相差 589824 B。
4. 旧默认和 v1～v7 选定回归样例使用原有收据逐字节对账。每案两次基准、各场景 JSON/CSV 全字段及层级汇总对账，validate 往返一致。新产物使用 `outputs/m2f08/integration/<批次>/` 下的新目录，不覆盖历史文件。完整 preflight、离线来源核验与单独的审计脚本检查均通过。
5. 与 F07-I05 同口径，两案 baseline、rate、history 均在 Chromium 和 Firefox 离线打开，检查导航、节点详情、保留未知提示、内嵌与下载 JSON/CSV。first 仅验数据。人工仅审融合 baseline，重点看同层 gate/up 共享、down 精度、同型透传、Top-K 口径、缓存与寻址未闭合项。F07 签核不继承。

## 6. 交给 F09 的清单

- M0-03 对照 25 个剩余占位、条件执行路径与数学语义。M0-04 对照 Tensor 的实际字段差分，单列未决精度、累加、重排、别名和物化。M0-05 对照独立样例、费用去重及尚缺生命周期证据的临时峰值。
- Q01～Q05 分别追踪 MLA 后端、专家量化、分页与状态池、Norm/路由/输出、普通投影与临时峰值。每项提交来源、适用条件、接入状态、已验证范围和剩余限制。静态案例不证明实际部署成功。
- I05 只签核本次增量。F09 可以先做集成对账，但仍有范围内未解决的节点或数值时，不得签为 M2 全量完成。M4 运行时映射和后续性能预测不在本次范围。

仓库内依据为 docs/M2_F08_OPERATOR_COVERAGE_SPEC.md 第 5～8 节、docs/M2_F07_INTEGRATION_SPEC.md 第 10～11 节、docs/M2_MODEL_ANALYSIS_SPEC.md 收尾清单、evals/m2/f08_counts.csv 及固定来源收据。本规格可单独阅读。

## 7. I01 配置与兼容层

2026-12-24，选择 `counts_fused_v8` 或 `counts_materialized_v8` 时，场景与根节点会在继承证据之后展示本批条件。场景保留对应 v7 的全部设置，更新计划、profile ID 和摘要，新增 `operator_count_case=k3_decode_counts_v1` 和 `counts_manifest_sha256`。两份 v8 的 `mla_sigmoid_case` 分别保持 fused 与 materialized，不由目标速度自动切换。

### 7.1 文件与校验

| evals/m2 文件 | SHA-256 |
|---|---|
| kimi3_runtime_counts_fused.json | `af596ebafbdeacec496583ff0c0c746b38c0e1e070317778e45582bd3a1811a2` |
| kimi3_runtime_counts_materialized.json | `b11b758eef5886c77cd0241d36947147d3e971305787267d77ead22fc88825cb` |
| kimi3_counts_conditions.json | `e812bc9005739072d4673a85eb890aded2b9608efcbe445b5cfe74a45e6aff81` |
| expert_compute_sources.json | `dc6d82d820d8e608024d1bb8bb867c3c2f44c188ca4b779b53f05bdced9918f4` |

`runtime_profile.py` 将 v8 ID、原始字节、严格设置和 plan 一一绑定。v7 的注册表保持独立，v8 共享既有激活路径。完成 v7 校验后，`counts_conditions.py` 校验条件清单、两份 v7 配置、父清单摘要、模型与运行时提交，以及专家计算收据和其中的 8 份原生文件及 LICENSE。旧计划不读取新增清单或专家计算收据。仅校验来源字节，不编译或执行上游代码。

`scenarios.py` 和 `kimi3.py` 将证据写入独立场景和 Artifact 根节点。沿用 `m2-resource-17-activation-attention`。I01 的已知算术小计取第 5 节的 MAC 与 **v7 FLOPs** 列，读写沿用对应案。仍有 349 个未支持叶，92 个 Top-K 比较计数未知。不得用 v8 计划名称判断 I02 或 I04 已实施。

### 7.2 复现

从仓库根目录运行，先准备对应的 F07-I04 原始基准以及 F08-B 离线源码。独立对账工具读取旧产物，产品运行不需要旧产物。以下入口复现 I01 版本，后续公式切换后以本节留存产物为基准。

```bash
set -e
P=outputs/m2f07/integration/attention/verified
D=outputs/m2f08/integration/configuration/replay
for mode in fused materialized; do
  B="$D/$mode"
  for name in first baseline history rate s5758 s5759 s5760 s5761 repeat; do
    s=4096
    speed=20
    case "$name" in
      first) s=0 ;;
      history) s=8192 ;;
      rate) speed=40 ;;
      s57*) s=${name#s} ;;
    esac
    args=(--runtime-profile "evals/m2/kimi3_runtime_counts_$mode.json"
          --history-tokens "$s" --target-tokens-per-second "$speed")
    .venv/bin/python -m model2hardware scenario "${args[@]}" --output "$B/scenario-$name.json"
    .venv/bin/python -m model2hardware build-kimi3 "${args[@]}" \
      --output "$B/$name/kimi3_decode.json" --nodes-csv "$B/$name/kimi3_decode.nodes.csv"
    if [ "$name" != repeat ]; then
      .venv/bin/python evals/m2/audit_f08_configuration.py "$P/$mode/$name" "$B/$name" "$mode"
    fi
  done
  cmp "$B/scenario-baseline.json" "$B/scenario-repeat.json"
  diff -qr "$B/baseline" "$B/repeat"
  .venv/bin/python -m model2hardware validate "$B/baseline/kimi3_decode.json" \
    --output "$B/roundtrip.json"
  cmp "$B/baseline/kimi3_decode.json" "$B/roundtrip.json"
done
```

`validate` 负责结构与序列化。独立脚本从旧版重建 v8 预期，限定场景身份、来源说明和根节点证据差分，完整核对 JSON、独立场景与 CSV。CSV 只允许分析计划和根节点的来源引用发生变化。

### 7.3 I01 数据核验

正式目录为 `outputs/m2f08/integration/configuration/verified/`。融合与单独物化两案均覆盖 S=0、4096、5758、5759、5760、5761、8192，另测 S=4096 时的 40 token/s。每案 first 共 98446 行，其余七组各 98470 行。两案共 1575472 行 CSV 与同场景 v7 逐行对账通过。独立场景与完整 JSON 均匹配预期，所有指标保持 v7 取值。两案各自基准重导和 validate 往返逐字节一致。

| baseline 文件 | SHA-256 |
|---|---|
| fused/baseline/kimi3_decode.json | `548387f54b0ec56bbfc6289fdc8787a8493e022631415d3c2045142ed6a3f004` |
| fused/baseline/kimi3_decode.nodes.csv | `cec0b58d0bfebfa20c9087c41ad925f389b9fa80e9ea4757e1ff8dc5cb76614d` |
| materialized/baseline/kimi3_decode.json | `5f74bf616abe8aafb4e85d28f879bd25d21c89c620a03b645be5debf08af8862` |
| materialized/baseline/kimi3_decode.nodes.csv | `8b3d6b149dc06db75e3869c449b16928a41a91748a7f74be01298c0d11b4cfdc` |

旧版回归使用 S=4096、20 token/s。默认、C5、v2～v6 与 F07-I04 的 compatibility 逐字节比对，v7 的 fused、materialized 分别与 F07-I04 的两个 baseline 比对。9 组独立场景、JSON 和 CSV 均保持原字节。I01 不生成审阅报告。下一步 I02 使用独立目录，按第 3.1 节接入专家格式、组缩放和投影条件精度。

工程核验新增 23 项配置测试，全仓 1968 项通过，Ruff、mypy、M0 695/695 和 311 个原始来源哈希通过。独立对账脚本另行执行 Ruff 与格式检查。v8 的补充来源按第 7.1 节单独核验。

## 8. I02 专家格式与投影精度

2026-12-24，显式 v8 两案启用 `m2-resource-18-expert-format`。先完成权重、混合缓存及激活访问计划的原始校验，再由 `expert_format.py` 核验 92 层各三组输入、收缩式、消费者和权重分区，全部通过后同步更新 IR 和私有 OperatorSpec。资源汇总从更新后的图生成。默认与 v1～v7 不进入此步骤。

### 8.1 结果与边界

- 276 个格式叶按 F-C-MXFP4-1 计费。与 I01 相比，每步增加 48620371968 FLOPs，另有同量逻辑解码请求。第 5 节表中的 v8 FLOPs 列已适用。父节点不汇总异类特殊操作。
- 格式输出标注条件 BF16，投影出口标注 MMA 输入 BF16、累加 FP32。输出缓冲区的条件证据保留在 Tensor 上。未给独立输出填入存储类型或物理形状。下投影路由乘法仍在 weighted。
- 每个 gather 保留 93585408 B 读取小计。三路合计 25829572608 B，368 个驻留分量共 1446456066048 B。格式叶没有额外持久对象，276 行驻留指标由 incomplete 小计 0 转为 known 0。其独立读写仍未知，未计临时峰值。S=4096 的根驻留小计为 1560602590336 B。
- 252 个祖先的 MAC 和 FLOPs 从小计转为已知，另外 26 个祖先的 FLOPs 仅更新小计。剩余 73 个未支持叶包括 48 个 MLA 格式、24 个 cache_read 和 1 个 addressing。特殊操作未知叶仍有 165 个，其中 92 个是 Top-K。S=0 的已知特殊操作叶为 4124，其他验收场景为 4148。保持 partial、not_verified。

### 8.2 复现与验收

正式产物位于 `outputs/m2f08/integration/expert_format/verified/`。复跑使用第 7.2 节的循环，将 P 改为 `outputs/m2f08/integration/configuration/verified`，D 改为新的 `outputs/m2f08/integration/expert_format/replay`，循环中独立对账一行替换为以下命令。I01 历史产物只供对账，构建本身无此依赖。

```bash
.venv/bin/python evals/m2/audit_f08_expert_format.py \
  "$P/$mode/$name" "$B/$name" "$mode" > "$B/charges-$name.json"
```

脚本从 I01 重建预期变化，沿父链计算每个祖先应增加的缩放次数，逐字段对照场景、完整 JSON 及 CSV。输出的 resident_incomplete_zero_to_known_zero 逐项列出驻留状态变化。另按完整专家数、选中槽数和每组宽度复算共享分区、读取小计和投影计数。

| baseline 文件 | SHA-256 |
|---|---|
| fused/baseline/kimi3_decode.json | `14617a8e3f24bd10b57a966f60732bd333d4d64b5f2dfe2f8ab2c49f66fe9042` |
| fused/baseline/kimi3_decode.nodes.csv | `9ee9a22fef23e955273a805efdde53fe30c4963a37a72183b2d17eafd4f0ee6e` |
| materialized/baseline/kimi3_decode.json | `1ab0b18a337de887cd5778d51da8b08463a5b707b6a2de8ce6b8809707c4ac98` |
| materialized/baseline/kimi3_decode.nodes.csv | `bc022f35319031768cb38d2b0f458dc12ceca6a54f8a8299d214fa90e7529a65` |

两案共 16 组场景、1575472 行 CSV 及完整 JSON 对账通过，含跨页四点、首槽及速率变化。两次基准导出和 validate 往返逐字节一致。按第 7.3 节复核默认至 v7 的 9 组旧版场景、JSON、CSV，字节一致。新增 16 项测试覆盖 K 轴分组、空维度、错误组宽、跨角色输入、scale 归属、精度、别名及消费者等。I03 再处理 MLA 同型格式及寻址说明。I05 再生成审阅报告。

全仓 1984 项测试、Ruff、mypy、M0 695/695 与 311 个原始来源哈希核验通过。独立审计脚本另行通过 Ruff 和格式检查。未执行 GPU kernel 或实测校准。

## 9. I03 MLA 同型透传与寻址

2026-12-24，两份显式 v8 配置启用 `m2-resource-19-mla-format`。F03 的缓存边界、F06 的寻址归属、F07 的激活计划和 I02 的专家校验仍先执行。`mla_identity.py` 再检查普通 BF16、NoPE、Triton MLA、单输入单输出、消费者、逻辑形状及已计费用。沿用原有一元 OperatorSpec 和 F-C-MOVE-1，未新增 Tensor、物理存储或控制边。

### 9.1 相对 I02 的变化

- 24 个 query_format 和 24 个 cache_format 改为 identity。每叶 MAC、FLOPs、独立逻辑读写均为已知 0，不生成特殊操作行。无额外驻留对象，48 个驻留指标从 incomplete 小计 0 转为 known 0。拼接、查询读取和当前槽写入仍由原节点承担。
- 24 个 cache_read 和 metadata.addressing 保持 unsupported。三个算术指标保留未知，原因与证据列出已计项目及缺口。按第 3.2 节继续核验有效位置、页号、槽位、掩码和索引扩展，补齐无效槽位、重复访问和未用行的计数样例后再判定支持。
- 全部 Tensor、storage、依赖、父级指标和读写指标与 I02 一致。两案根算术、读写小计沿用第 5 节。特殊操作未知叶为 117 个，含 92 个 Top-K。已知特殊操作叶首槽 4124，其他验收场景 4148。保留 partial、not_verified。

### 9.2 费用归属与跨页

| 历史 S | 含当前行的页数 | 每层 cache_read 读小计 B | addressing 读 / 写小计 B | 已分布的消费端索引读取 B |
|---|---:|---:|---:|---:|
| 0 | 1 | 1160 | 100 / 60 | 936 |
| 4096 | 1 | 4719752 | 100 / 60 | 936 |
| 5759 | 1 | 6635528 | 100 / 60 | 936 |
| 5760 | 2 | 6636684 | 104 / 64 | 1032 |
| 8192 | 2 | 9438348 | 104 / 64 | 1032 |

S 从 5759 增至 5760 时，每层增加 1152 B 有效 KV 和 4 B 页号。消费端的 96 B 增量已包含在 24 层读取内。生产端额外读写各 4 B。length 的一次整数加法仍归原叶。224 条有效字段记录的出处与未计项目沿用 F08-D。

### 9.3 复现与验收

正式目录为 `outputs/m2f08/integration/mla_format/verified/`。复跑沿用第 7.2 节循环，将 P 改为 `outputs/m2f08/integration/expert_format/verified`，D 改为新目录 `outputs/m2f08/integration/mla_format/replay`。循环内的独立对账命令替换为

```bash
.venv/bin/python evals/m2/audit_f08_mla_identity.py \
  "$P/$mode/$name" "$B/$name" "$mode" > "$B/ownership-$name.json"
```

脚本从 I02 独立重建预期，核对完整 JSON、场景和 CSV。逐一验证 93 条控制边，扣除 KDA 状态和 MLA 有效 KV 后核对索引字节。输出 remaining 和 resident_incomplete_zero_to_known_zero 两份节点清单。

| baseline 文件 | SHA-256 |
|---|---|
| fused/baseline/kimi3_decode.json | `7cfb8e8e9ae67bf55d02b1ee57795edf04a2c722972131e5aff9df3c499b2f47` |
| fused/baseline/kimi3_decode.nodes.csv | `8a85e6d213f404964bf6cd9a8b87a2425f37365c5b9e6aacae42d1d1049ef3ea` |
| materialized/baseline/kimi3_decode.json | `3fd7120bdd51db8a53c73b5e2c782af8dac11b3a32c62217cfa7e57e4ffdc5f7` |
| materialized/baseline/kimi3_decode.nodes.csv | `d8e91b601b892391c148ae8c8073b5e8d6252e70fee31c1e4eef26744689d278` |

两案共 16 组场景，首槽各 98398 行，其余场景各 98422 行，合计 1574704 行 CSV。全部 JSON、独立场景及 CSV 对账通过。两案重复导出、validate 往返和默认至 v7 的 9 组回归逐字节一致。I04 将以本批数据为基准，接入 92 个 Top-K 条件比较并核验整图覆盖。I05 再交付离线报告。

新增 18 项测试，含跨页、FP8、旋转、错误来源与消费者、别名、组外占位及重复计费。全仓 2002 项测试通过，Ruff、mypy、M0 695/695 和 311 个来源文件哈希核验通过。独立验收脚本另行通过 Ruff 和格式检查。

## 10. I04 Top-K 与整图覆盖

2026-12-24，两份显式 v8 配置启用 `m2-resource-20-decode-counts`。既有路由校验先核对单组融合条件、FP32 投影和校正偏置、原分数权重、动态索引和消费者。只有全部 92 层的选择输入、输出、形状和精度条件通过后，才给私有 OperatorSpec 标记融合选择。FP32 校正分数是融合内部计算条件，未为独立校正分数分配存储。

### 10.1 计数与差异

- 每个 router.topk 按第 3.3 节计 5584 次二元顺序比较等价数。92 层合计 513728 次。F-C-COMPARE-2 仅用于 special_operations。MAC、FLOPs 沿用 F-C-COMPARE-1 的 0，说明更新为本批口径。原输出 64 B 不重复收费。
- 相对 I03，场景和根节点证据、公式版本、Top-K 算术说明及特殊操作行更新。CSV 仅 92 行特殊操作变化。IR 拓扑、全部 Tensor、驻留与逻辑访问、父级指标保持原样。有限同分取较小索引，不外推到非有限分数或其他后端。
- 第 5 节四个基准场景与两案物化差额均已核对。根特殊操作保持未知。两案增加 S=5758～5761 四点，基准速率翻倍后单步台账逐字节一致。

| 叶级状态 | 首槽 S=0 | 其他验收场景 |
|---|---:|---:|
| MAC 和 FLOPs 各自已知 | 16170 | 16170 |
| 特殊操作已知 | 4216 | 4240 |
| 特殊操作未生成行 | 11954 | 11930 |
| 特殊操作未知 | 25 | 25 |
| 算子种类 | 40 | 40 |
| 按算子、算术规则、特殊规则及支持状态分组 | 42 | 41 |

首槽有 24 个单元素 MLA 最大值，无需比较，因此与其余 reduce_max 分为两组。25 个未知叶与未支持集合一致，包含 24 个 cache_read 和 1 个 metadata.addressing。第 3.2 节的退出条件继续保留。

**供 F09 复核。** 融合基准的 1738 个收缩输出中，存储类型、计算类型和累加类型分别有 1369、1324、1462 个未知。逻辑读取有 8165 个未知、3201 个不完整，写入有 9461 个未知、1741 个不完整。驻留有 2622 个不完整。不同字段的缺口可能落在同一节点。不能据算术覆盖率宣布全模型资源或临时峰值已闭合。

### 10.2 复现与台账

正式目录为 `outputs/m2f08/integration/decode_counts/verified/`。复跑在仓库根目录使用第 7.2 节循环，将 P 改为 `outputs/m2f08/integration/mla_format/verified`，D 改为新目录 `outputs/m2f08/integration/decode_counts/replay`。将原循环内包含独立校验的 if 块替换为以下命令，repeat 也执行。

```bash
.venv/bin/python evals/m2/audit_f08_decode_counts.py \
  "$P/$mode/$name" "$B/$name" "$mode" --output-dir "$B/ledger/$name"
```

循环结束后执行

```bash
for mode in fused materialized; do
  diff -qr "$D/$mode/ledger/baseline" "$D/$mode/ledger/repeat"
done
.venv/bin/python evals/m2/audit_f08_decode_matrix.py "$D"
.venv/bin/python evals/m2/audit_f08_counts_matrix.py outputs/m2f08/counts/verified
```

最后一条单独回归 F08-E 的 50 个样例和八份历史台账，需先按覆盖规格第 8 节准备。产品生成数据不读取任何历史产物。

每个模式的 `ledger/<场景>/` 生成四个文件。

| 文件 | 内容 |
|---|---|
| operators.csv | 16195 个叶逐项列出来源、输入输出、形状、规则、计数、状态、样例测试及字段缺口。测试链接代表相应公式的样例或未知保护 |
| groups.csv | 按算子和规则统计叶数，区分未生成特殊操作行和已知比较 |
| unsupported.csv | 25 个未支持叶的 ID、原因及逐项状态 |
| summary.json | 输入摘要、场景、版本、叶状态分布、精度缺口、同类比较总数及根小计 |

独立脚本从 I03 重建预期变化，复用 F08-A 的形状复算，单独枚举排序网络和归约树的比较次数，核对组缩放费用。父级只对 MAC、FLOPs 和读写做加法验证。驻留按 I03 逐字段比对，不相加共享存储。两案共 16 组完整 JSON 和 1574704 行 CSV、259120 条叶记录通过。重复导出与台账、validate 往返、默认至 v7 的 9 组回归逐字节一致。

| baseline 文件 | SHA-256 |
|---|---|
| fused/baseline/kimi3_decode.json | `327cd3aef7f8825c9e475b37017ad15270413f2a485c60dc3958674cad703a52` |
| fused/baseline/kimi3_decode.nodes.csv | `f87529fc87c77f4a7c33aec44ecde98db4b55c50b91a34582e70ed6791f52e19` |
| materialized/baseline/kimi3_decode.json | `b6e4b13ca71f76d3e29f1ba1d1c22d9c7568af58027f747ff023ecf01791d9ca` |
| materialized/baseline/kimi3_decode.nodes.csv | `a85be2620484a448126a2e0e29a50c840f61d6c14c257e897174bfd7f453d531` |

新增 13 项测试，覆盖两案、旧版、非单组、非融合、错误精度、形状和额外选择节点。全仓 2015 项通过，Ruff、mypy、M0 695/695 和 311 个来源哈希通过。两份独立脚本另行通过 Ruff 及格式检查。I05 使用上述基准执行离线验收。本次未执行 GPU kernel、浏览器或人工审阅。

## 11. I05 离线验收

2026-12-24，**自动技术核验和融合基准人工审阅通过**。正式目录为 `outputs/m2f08/integration/acceptance/`，汇总为 `acceptance.json`。沿用 I04 产品及公式，未改 UI、布局、指标、schema、产品 CLI 或 previews。

### 11.1 人工审阅范围

仅审阅第一行，S=4096，单请求目标 20 token/s。下载 HTML 后可单独离线打开。审阅结论仅绑定完整 SHA-256，其他五份用于技术核验。

| 相对路径 | SHA-256 |
|---|---|
| fused/baseline/report.html | `1d4c82223aa9e183111383791d291334dc2a0f82ca427a7afc23a7ef8a004548` |
| fused/rate/report.html | `488c7a33e75dcbe4ef242078ef4240ecb45923acd1001729b00a47d5c8831ed6` |
| fused/history/report.html | `d9f7c32abee358aa42eb5b35016af1eb12b5f16860a6e62f7ece4daa262ea5d3` |
| materialized/baseline/report.html | `e8941556b72931cc5f4d1dabc935728fa22370b7def3810a0bdc7a11c11715a7` |
| materialized/rate/report.html | `0e31d50d374e048a32c3d363dc1d6d1ae6f77ee2ed07b7051525f01c0ca930a3` |
| materialized/history/report.html | `a3ac90f1f1cd8c8eeb218d9f647a2ee54241662803388d14368c7fdc35aefc2b` |

请检查层级、箭头方向、下钻和节点详情。表中相对 ID 以 `kimi3.decode.baseline.decode.` 为前缀。可用记录 ID 定位，查看 Tensor 时选择 tensor。

| 相对 ID | 审阅要点 |
|---|---|
| 根节点与 Decode | 部分分析和未知项清晰可见。MAC、FLOPs 已知小计为 114661310464、278447371371。特殊操作在叶节点按类别列出 |
| `layer.001.ffn.selected_experts.gate_format` 和 `up_format` | 两者为 w13 的独立分区。各计 176160768 FLOPs 及同量解码请求，packed 和 scale 归 gather，格式叶独立读写未知 |
| `layer.001.ffn.selected_experts.down_proj.out` | MMA 输入 BF16，累加 FP32。down 路由乘法归 weighted，独立物化和存储类型仍未知 |
| `layer.001.ffn.router.topk` | 5584 次顺序比较等价数，0 MAC、0 FLOPs，输出 64 B。能看到组合键、填充和同分规则 |
| `layer.003.attention.query_format` 和 `cache_format` | BF16 同型透传，无独立转换流量。检查拼接、透传和缓存写入是否易于区分 |
| `layer.003.attention.cache_read` 和 `metadata.addressing` | 两者保留 unsupported。前者读小计 4719752 B，后者读写小计 100 / 60 B，消费端索引不重复计费 |

### 11.2 自动验收

- 两案各复核 first、baseline、rate、history。首槽只验数据。独立重建的 8 份台账与 I04 原件逐字节一致。另跑第 10 节 16 组矩阵，含跨页点。
- 两案基准各重复导出一次，四个文件逐字节一致。六份正式报告各含 619 个数据块，已核对全部原始字段、展示记录、导出文件与下载数据。JSON 和 CSV 与 I04 一致。
- Chromium 141.0.7390.37 与 Firefox 142.0.1 共执行 12 次单文件离线加载和下载验证。无外部请求和控制台错误。缺失原生 API 及压缩索引损坏均显式失败。
- 两案基准在每种浏览器分别执行 16 项通用交互与 88 项详情检查。保留历史 72 项，另查 10 个节点和 6 个 Tensor，覆盖第 11.1 节的变化。截图仅供定位，自动回执保留 `visual_acceptance=requires_human_review`。
- 汇总工具复用 F07 的报告文件与浏览器核验，独立核对 v8 场景、I04 基准摘要、指标行数、未知项和详情。删除、重复、错计、丢失未知提示及错误对象类型五种详情回执均被拒绝。历史 F07 两案回执重新汇总一致。

### 11.3 复现

从仓库根目录运行。使用第 9、10 节的原始数据与完整 I04 台账。B 指向隔离的 Playwright 1.56.0 环境，按本机配置 PLAYWRIGHT_BROWSERS_PATH。D 必须是新目录。仅导出单份报告可按开发说明执行，无需历史数据。

```bash
set -e
F=outputs/m2f08/integration
P=$F/decode_counts/verified
D=$F/acceptance-replay
B=.browser-venv/bin/python
mkdir "$D"
.venv/bin/python evals/m2/audit_f08_decode_matrix.py "$P" > "$D/matrix.json"
for mode in fused materialized; do
  A="$D/$mode"
  mkdir "$A"
  for name in first baseline rate history repeat; do
    if [ "$name" != repeat ]; then
      .venv/bin/python evals/m2/audit_f08_decode_counts.py \
        "$F/mla_format/verified/$mode/$name" "$P/$mode/$name" "$mode" \
        --output-dir "$A/ledger/$name"
    fi
    if [ "$name" = first ]; then continue; fi
    .venv/bin/python scripts/export_m3.py "$P/$mode/$name/kimi3_decode.json" \
      --output-dir "$A/$name"
    if [ "$name" = repeat ]; then continue; fi
    .venv/bin/python evals/m3/audit_delivery.py "$A/$name" --output "$A/delivery-$name.json"
    for b in chromium firefox; do
      "$B" evals/m3/browser_smoke.py "$A/$name" --browser "$b" \
        --result-json "$A/smoke-$name-$b.json"
      if [ "$name" = baseline ]; then
        "$B" evals/m3/browser_interaction.py "$A/$name" --browser "$b" \
          --result-json "$A/interaction-$name-$b.json" --screenshots "$A/review-$b"
      fi
    done
  done
done
.venv/bin/python evals/m2/audit_f08_delivery.py "$D" --inputs "$P"
make preflight M0_REPORT_DIR="$D/preflight"
make verify-sources
```

全仓 2015 项测试、Ruff、mypy、M0 695/695 及 311 个离线来源哈希通过。另行检查两份交付脚本与浏览器交互脚本的 Ruff 及格式。F07 融合基准在两种浏览器中复跑通过，各 16 项交互和 72 项详情检查。自动回执保留生成时的待审状态。

### 11.4 人工审阅结论

2026-12-24，用户明确确认 F08-I05 审阅通过。仅绑定 `outputs/m2f08/integration/acceptance/fused/baseline/report.html`，SHA-256 为 `1d4c82223aa9e183111383791d291334dc2a0f82ca427a7afc23a7ef8a004548`，历史长度 4096，单请求 20 token/s。其余五份仅完成自动核验。F08 在显式 v8 范围内关闭。M2 仍需 F09 核对 25 个未支持叶、精度、访存与临时峰值。
