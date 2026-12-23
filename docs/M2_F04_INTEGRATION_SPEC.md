# M2-F04 · Norm、单组路由与输出链产品接入规格

2026-12-23 · **用户已整组采纳 F04-D01～D05**。显式 v4 已通过 I05 技术核验及基准报告人工审阅，见第 10 节。第 6～8 节保留历次增量基线。适用范围仅为固定 KIMI 3 文本单请求、单步 Decode。

## 1. 已采纳决策

| 编号 | 实施方案 | 选择理由与限制 |
| --- | --- | --- |
| F04-D01 | 用现有 `--runtime-profile` 显式启用独立 v4，完整继承 v3。保留默认、C5、v2、v3 | 新的分派和计费假设只影响主动选择者，已签核 v3 仍可重建 |
| F04-D02 | 69 层 KDA 输出门控 RMSNorm 选连续输入的 FLA Triton CUDA 条件，eps=1e-5 | 可唯一归属原位写回和 rstd。native 另有复制，暂留独立对照 |
| F04-D03 | 92 层 MoE 选普通模块化 CUDA 融合 grouped_topk，单组 896 选 16 | 与图中分母常数一致，有限同分优先小索引。PyTorch 回退的零和、同分规则不同 |
| F04-D04 | 选普通 BF16 LM head、无额外处理的 greedy、FP32 块归约。限定无 NaN 的 logits 和固定 Triton 并列规则 | 可解释整行复制何时省去，防止把 kernel 加载转型计为 FP32 整行写回 |
| F04-D05 | 按配置、门控 Norm、路由、输出、离线交付五步推进。先接入已证调用边界，权重格式、元数据和跨区生命周期分别留 F05～F07 | v4 的可见变化为条件语义和读写小计。完整资源量继续未知，最终基准 HTML 单独审阅 |

## 2. 条件、来源与兼容

- 配置文件 `evals/m2/kimi3_runtime_semantics.json`、`evals/m2/kimi3_semantics_conditions.json`，profile ID 为 `kimi3.decode.unsharded.kda_conv_mla_semantics.v4`。复用现有 scenario、build-kimi3、validate 和离线导出入口。保持 Artifact schema、输入限额、旧公式及历史文件不变。不得由环境探测、空设置或加载 v3 自动激活 v4。
- 模型提交 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。绑定 v3 profile、MLA 与卷积条件文件摘要，继承 SM100 条件、B=1、并行度均为 1、普通 eager、非投机、无专用 Decode、非 batch-invariant、Marlin W4A16、NoDPEP Standard、Triton KDA 与 TRITON_MLA。遵守既有 slot、分页和 S+1 约定。实际设备、可部署性和运行结果不作保证。
- 在 `evals/m2/` 固定并复验 gated_norm_sources、routing_kernel_sources、native_boundary_sources、output_sources、output_dependencies、linear_path_sources 和 torch_linear_sources 各 JSON 收据及所引用文件，复用既有模型、权重头部、F01 和 C17 证据。PyTorch 2.14.0 的 CI pin 指向 Triton `675c59878aa2280b31f722aaf42b825fcee21de8`，仅作本案例参考。报告分列来源事实、选定条件和仍未知项，运行时绑定留 M4。
- 共享只读校验器，从配置与快照推导层号、头部、shape、算子、边、消费者、别名及条件。先校验原图，再验证 v4 变换和区域成员。三个审计入口继续接受原 v3 数据。产品不得依赖审计输出、递归构建旧 Artifact、联网或执行第三方代码。
- 缺证、哈希不符、条件冲突、遗漏层、拓扑错误、重复收费均拒绝构建，不写部分结果、不静默回退。无法从快照验证的运行值须显式标为假设。超出本案例的输入不继承条件结论。未覆盖资源项继续显示 unknown 或 incomplete，其他 unsupported 不变。

## 3. 图与计费规则

保留节点 ID、层级、依赖和消费者。仅在对应阶段通过核验后，v4 将 69 个 attention.output_norm.epsilon 标为 represented，将 92 个 ffn.router.runtime_routing 和 1 个 logits_processing.unexpanded 的 operator 改为现有 identity 并标为 represented。保留 ID 便于跨版本定位，显示标签和证据改写为已选择的条件。边界 identity 仅表达数学值透传，不能据此推断零复制。以逐项访问计划决定读写。

下表按单步、单次调用列出**新增已知贡献**，单位 B。每项只归属一个叶，父级仅聚合。未列的未知读写不能自动填零。同一方向同时有已知项与未知项时，value 保持 null，仅将已知部分写入 incomplete 的 known_subtotal。已核实融合内部无独立物化的中间值可标条件零，说明覆盖范围。不同调用的生产写和消费读各计一次，不因共用地址而抵消。已登记的访问必须先核对并复用或替换。下表不包含硬件分块重载、HBM 事务或工作区峰值。

### 3.1 KDA 门控 Norm

仅匹配 69 个 KDA attention 子树。对每头 128 个元素计算 `x / sqrt(mean(x²) + 1e-5) × w × sigmoid(g)`。x、g 各 96×128 个 BF16 元素，w 跨头共享。转 FP32 计算，按 x 类型写回。选择 FLA 的 forward_cuda，连续 x、有效 gate 行步长、无 bias、残差或 prenorm。单独验证输出与 x 同址、外部 copy_ 确为自拷贝。递推选 Triton 本身不足以选择此路径。

| 归属叶 | 读 | 写 | 说明 |
| --- | ---: | ---: | --- |
| output_norm.square | 24576 | 0 | 读 recurrence.cast_back.out 一次，normalize 复用 |
| output_sigmoid | 24576 | 0 | 读 g，output_gate_heads 仅视图 |
| output_norm.rsqrt | 0 | 384 | 96 个 FP32 rstd 辅助写，不伪造图边 |
| output_gated | 0 | 24576 | 写回 x 一次，自拷贝无额外流量 |

output_norm.affine 的 w 读仍未知，F32 头部不证明加载后类型。沿用既有额外副本条件，不新增驻留量。递推和 g_proj 的生产写不在此区，保留既有已知项与未知原因，后续按 F07 处理。原 epsilon 已按参数无关加法计 96 FLOP/层，不再增加。不得修改 AttnRes、Q/K 或其他 Norm。

### 3.2 单组路由

限定层 1～92、有效非 padding token、非 MegaMoE、无 EPLB 重映射或模拟。显式要求融合开关、可用 CUDA 分支、FP32 校正偏置、单组、归一化及比例 1。按 s=sigmoid(logits)，用 s+b 选专家，按原 s 取权，再乘以 `1/(Σs+1e-20)`。保留 IR 数学除法与比例节点，禁止叠加实现指令。有限同分取较小专家 ID。有效分全零时输出零。全部无效时权重 1/16，ID 无保证。正常案例要求至少 16 个有效候选，异常例只验行为，不能据此选定专家或推导 bank 访问。

| 归属叶 | 读 | 写 | 说明 |
| --- | ---: | ---: | --- |
| sigmoid | 3584 | 0 | 接收 projection 的 896 个 FP32 logits |
| corrected | 3584 | 0 | 读一次偏置。v3 已计其驻留容量 |
| topk | 0 | 64 | 16 个 INT32 ID，仅限 grouped_topk 出口 |
| runtime_routing | 0 | 64 | 16 个 FP32 最终权重 |

融合区从 sigmoid 到 runtime_routing，projection 在区外。gather、sum、epsilon、renormalize、scale 及选择中间量不另收边界流量。保留 topk 到所有专家消费者的边。下游索引转换和专家侧读写未核验，不向全图传播 INT32。topk 比较指令数仍未知。

### 3.3 输出链

普通 V1 GPU runner 先选一行，compute_logits 应用一次最终 RMSNorm，eps=1e-5，按既有 native/vllm_c 同型输出条件。无偏置、普通未量化 BF16 头，TP1 无 gather，词表无填充，scale=1，无 soft cap、head_dtype 覆盖、语法约束、惩罚、强制生成、回放、logprobs 或自定义处理。temperature=0，top_k 禁用、top_p=1、min_p=0。无额外整行复制。FP32 头覆盖和处理器触发的 FP32 副本只作反例。

| 归属叶 | 读 | 写 | 说明 |
| --- | ---: | ---: | --- |
| output.final_norm.square | 14336 | — | 选中行作为输入，按一次 Norm 调用计 7168 个 BF16 元素 |
| output.final_norm.affine | — | 14336 | 最终归一化结果，内部临时访问和权重读未知 |
| lm_head.projection | 14336 | 327680 | 输入行和 163840 个 BF16 logits，权重读另留未知 |
| logits_processing.unexpanded | 0 | 0 | 透传同一行，无独立物化 |
| sampling.argmax | 328328 | 1928 | 包含两级归约间交换和最终 INT64 结果 |

“—”表示本行不新增该方向的计划。Norm 按调用边界列贡献，不断言其内部融合。保留行选择和采样元数据等未覆盖项的未知状态。argmax 的读为 327680 + 160×4 + 8，写为 160×4 + 160×8 + 8。每块 1024 个元素，加载后转 FP32，温度为零不加噪声。合并 160 个块时屏蔽补至 256 的无效项，只读取胜出块的一个 ID。相等最大值取最小全局 ID，块内 NaN 行不保证结果。不得把数组字节再次记为驻留或将局部归约再加到语义比较次数。

## 4. I04 累计验收预期

以 v3 同场景为对照，逐项在产品代码之外复算。每步增量与 S、目标速度无关。

| 来源 | 新增逻辑读 B | 新增逻辑写 B |
| --- | ---: | ---: |
| 69 × 门控 Norm | 3391488 | 1722240 |
| 92 × 路由 | 659456 | 11776 |
| 1 × 输出链 | 357000 | 343944 |
| 合计 | 4407944 | 2077960 |

| 场景 | S | Token/s | v4 根读小计 B/步 | v4 根写小计 B/步 | 驻留小计 B |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 1120363760 | 464532232 | 1097825152 |
| baseline | 4096 | 20 | 1233609968 | 464532232 | 1211071360 |
| rate | 4096 | 40 | 1233609968 | 464532232 | 1211071360 |
| history | 8192 | 20 | 1346856176 | 464532232 | 1324317568 |

完整值均保持 null。baseline 的 MAC/FLOP 已知小计仍为 114661310464 / 229826999403，LM head 为 1174405120 / 2348810240，argmax 语义比较 163839 次。相同 S 下 20→40 Token/s 只按速率改变需求和时间预算，不能输出实测性能或预测时延。历史增长沿用 v3 缓存差额。保持 partial、not_verified 和空 runtime binding，不以节点状态改善推定 M2 完成。

## 5. 实施顺序与退出条件

| 步骤 | 交付与公式 | 必须核验 |
| --- | --- | --- |
| I01 配置与兼容 | 仅增加显式 v4，暂沿用 m2-resource-5-mla-projection | plan 与案例精确绑定，拒绝未知键、错版、篡改、跨计划混用。v4 与 v3 数值一致。默认、C5、v2、v3 基准 JSON/CSV 逐字节复现 |
| I02 门控 Norm | m2-resource-6-gated-norm | 69 个权重及全部消费者，近零区分 eps，非连续输入或 native 不得使用原位规则，错误副本及重复计费拒绝 |
| I03 单组路由 | m2-resource-7-grouped-routing | 92 层 184 个头部及动态索引边，覆盖跨 warp 并列、零和、无效槽、误用校正分数和回退开关 |
| I04 输出链 | m2-resource-8-decode-output | 两个头部及 9 个算子，检查投影方向、重复 Norm、处理器覆盖、1023/1024 并列、全负无穷、NaN、末端 ID 与 BF16 舍入 |
| I05 交付 | 沿用 I04 公式，独立复建、导出与审阅 | 四场景数据对账。baseline、rate、history 三份离线报告，重复基准四文件字节一致。双浏览器断网检查，单独审阅基准 HTML |

每步用 `outputs/m2f04/integration/` 下不同新目录，旧结果只读。逐层校验成员数、方向、宽度、归属、父级并集、未知原因和幂等性。每步只接受该步累计差额，检查旧计划回归和完整预检。独立公式禁止读取产品生成的小计作为期望。I05 复核 HTML 内嵌数据、JSON、CSV 和详情一致，检查 KDA 原位写回、路由偏置与并列、输出旁路与块间交换。仅审核本批指定摘要的 HTML，不继承 F03 图审、不自动更新 previews。F04 关闭须有技术证据和人工结论，Q04 与 M2 分别评估。

仓库依据为 `docs/M2_F04_SEMANTICS_SPEC.md` 第 2～7 节、`docs/M2_F03C_INTEGRATION_SPEC.md` 第 8～9 节和 `docs/M2_MODEL_ANALYSIS_SPEC.md` 的 F05～F07 分工。本文可独立审阅。

## 6. I01 配置与兼容实跑记录

2026-12-23 · 用户整组采纳 F04-D01～D05。使用[开发文档中的显式 v4 命令](DEVELOPMENT.md#f04-i01-显式语义配置与兼容)。计划为 `kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_semantics_v4`。I01 仍使用 `m2-resource-5-mla-projection`，不应用第 4 节增量。

| 文件 | SHA-256 |
| --- | --- |
| evals/m2/kimi3_runtime_semantics.json | `59ff8ffd21677c40dbb0aacb483c61ff9c5e8a93ff1af8bac50bef97fe34e473` |
| evals/m2/kimi3_semantics_conditions.json | `8988c930c7957ef9edf7a8235777af8768563ff6977718a9fcf170c48799c08a` |
| baseline/kimi3_decode.json | `31af11768b072224ddb354eae3efa72e864380583d713329b66ed6a3efd8db7d` |
| baseline/kimi3_decode.nodes.csv | `557e8caac6df84a844ea0a0851c90cf4850235a8749cbe5aa542ba03b14e1348` |

场景校验绑定 v3 基线、三项案例和七份收据。构建沿用 v2 的 F01 输入核验和 v3 的 MLA 校验。三项选择为 `k3_fla_triton_contiguous_v1`、`k3_cuda_fused_single_group_v1`、`k3_bf16_greedy_fp32_v1`。不接收额外设置或跨版本拼接。根节点保留卷积、MLA 和 F04 条件证据，未新增运行时绑定。三个原先未支持的边界类别均保持原状态。

正式目录为 `outputs/m2f04/integration/configuration/verified/`。上一级旧 baseline 是根节点缺失 MLA 说明的调试产物，已用作负例，不能用于验收。基准独立场景和 Artifact 内场景一致。重复生成 JSON/CSV、validate 往返 JSON 均字节一致。默认、C5、v2 和 v3 各自基准的 JSON/CSV 均与历史文件字节一致。

| 场景 | S | Token/s | 指标及 CSV 行数 | 当前读 B/步 | 当前写 B/步 | 当前驻留 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 98539 | 1115955816 | 462454272 | 1097825152 |
| baseline | 4096 | 20 | 98563 | 1229202024 | 462454272 | 1211071360 |
| rate | 4096 | 40 | 98563 | 1229202024 | 462454272 | 1211071360 |
| history | 8192 | 20 | 98563 | 1342448232 | 462454272 | 1324317568 |

四组均为 18392 个节点、511 个未支持算子。首槽的 24 层 MLA 各只有一个有效位置，softmax.max 比较次数为零，不生成该项 special_operations。资源列均为 incomplete 的已知小计，完整量保持 null。独立脚本逐项比较同场景 v3 和 I01，仅允许计划、配置与来源证据的指定差异。

```bash
V3=outputs/m2f03/integration/projection/verified
V4=outputs/m2f04/integration/configuration/verified
for name in first baseline rate history; do
    .venv/bin/python evals/m2/audit_f04_configuration.py "$V3/$name" "$V4/$name"
done
```

I02 按第 3.1 节在新目录接入门控 Norm，仅该区增加读 3391488 B/步、写 1722240 B/步。延续未知权重读，不重复计入既有 epsilon 加法。后续进度见第 8～9 节。

## 7. I02 门控 Norm 实跑记录

2026-12-23 · 仅显式 v4 使用 `m2-resource-6-gated-norm`。profile、条件清单和来源摘要延续第 6 节。旧 I01 文件留作增量对照。当前命令见[开发文档](DEVELOPMENT.md#f04-i02-显式门控-norm-计费)。

- 核对固定 FLA 源码中类默认 eps 和 forward_cuda 的显式参数、69 个 F32 [128] 权重头部、完整算子链与消费者。固定 K3 `nvidia/kda.py` 第 976～989、1552～1554 行提供输入与外层写回证据。FLA `ops/kda.py` 第 181～238、317～452、457～527 行提供 FP32 计算、辅助值写入、连续化、原位输出和默认值证据。连续输入和有效 gate 行步长为本计划的适用前提。未执行设备代码。
- 每层 9 个叶按第 3.1 节收费。recurrence.cast_back.out、output_gated.out 及 flatten.out 共用 storage，g_proj.out 与 output_gate_heads.out 共享另一份。gated_norm_access 校验两组别名、单独权重、条件零副本及访问归属，拒绝与现有计划重叠。内部值不增独立写入，FP32 rstd 写入 384 B，结果原位写回 24576 B。保留递推生产写的原有未知状态。未估算临时峰值或物理 HBM 事务。
- 69 个 epsilon 仅解除 unsupported，每层仍为 96 FLOP。其叶驻留从缺少支持证据的 incomplete 小计 0 变为 known 0，无持久参数。affine 的权重读取仍为 unknown，output_norm 子树的读为 incomplete 小计 24576 B，写为 known 384 B。另一个输入 g 和最终写回归属同层兄弟节点，不应从 output_norm 子树单独反推整个融合调用。
- 首槽仍少 24 项比较。每场景 18392 个节点，未支持节点从 511 降至 442。全图仍为 partial、not_verified，完整读写和驻留量为 null，运行时绑定为空。

| 场景 | S | Token/s | 指标及 CSV 行数 | 读小计 B/步 | 写小计 B/步 | 驻留小计 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 98539 | 1119347304 | 464176512 | 1097825152 |
| baseline | 4096 | 20 | 98563 | 1232593512 | 464176512 | 1211071360 |
| rate | 4096 | 40 | 98563 | 1232593512 | 464176512 | 1211071360 |
| history | 8192 | 20 | 98563 | 1345839720 | 464176512 | 1324317568 |

正式目录为 `outputs/m2f04/integration/gated_norm/verified/`。独立核验不导入产品代码，每个场景逐项核对 621 个叶、父级差额、未变的算术及驻留小计、别名与 CSV。基准独立场景与内嵌场景一致，重复生成 JSON/CSV 与 validate 往返 JSON 均逐字节一致。默认、C5、v2、v3 的历史基准 JSON/CSV 及 F04-A 静态审计输出复建后字节不变。

| 基准文件 | SHA-256 |
| --- | --- |
| baseline/kimi3_decode.json | `36af333365f8562f491cc8fa8fbde32b7700cc97e63db1f7aee35e45acd07988` |
| baseline/kimi3_decode.nodes.csv | `602469f2d441615b4ef966c3ef57bb98bef20040dcee95546309bb38efddb6fb` |

```bash
I01=outputs/m2f04/integration/configuration/verified
I02=outputs/m2f04/integration/gated_norm/verified
for name in first baseline rate history; do
    .venv/bin/python evals/m2/audit_f04_gated_norm.py "$I01/$name" "$I02/$name"
done
```

以上为 I02 历史基线，供 I03 增量对账使用。

## 8. I03 单组路由实跑记录

2026-12-23，显式 v4 使用 `m2-resource-7-grouped-routing`。依据第 3.2 节和 [F04-B 静态证据](M2_F04_SEMANTICS_SPEC.md)，仅对 `k3_cuda_fused_single_group_v1` 生效。默认、C5、v2、v3 继续沿用旧路径。

`routing_conditions.py` 复用配置和路由方法检查，核对 92 层 Gate 与校正偏置的 184 个权重头部、输入来源和专家消费者。`routing_access.py` 核对全部层的算子、别名和访问归属后再写入计划。校正分数只决定专家 ID，归一化用原 sigmoid 分数，分母加 1e-20。PyTorch 回退不沿用该条件。

- 每层融合区读 FP32 logits 和偏置各 896 × 4 B，写 16 个 INT32 ID 和 16 个 FP32 权重各 64 B。相对 I02 每步新增读 659456 B、写 11776 B。偏置驻留已计，沿用原容量。投影写入和下游 ID 转换仍未知。
- 18392 个节点和原连边保留，未支持算子从 442 减到 350。92 个 `runtime_routing` 改为透传，移除其特殊操作占位项，`topk` 比较次数仍未知。MAC、FLOP 和驻留已知小计不变。
- 下表为根节点已知小计。每步逻辑读写不代表 HBM 流量。完整资源值仍为空，保留 `partial/not_verified` 和空运行时绑定。

| 场景 | S | Token/s | 指标数 | 读 B/步 | 写 B/步 | 驻留 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 98447 | 1120006760 | 464188288 | 1097825152 |
| baseline | 4096 | 20 | 98471 | 1233252968 | 464188288 | 1211071360 |
| rate | 4096 | 40 | 98471 | 1233252968 | 464188288 | 1211071360 |
| history | 8192 | 20 | 98471 | 1346499176 | 464188288 | 1324317568 |

正式目录为 `outputs/m2f04/integration/routing/verified/`。每组独立核对 828 个叶、父级差额、边、存储与 CSV。基准独立场景与内嵌场景一致，重复生成 JSON/CSV 和 validate 往返 JSON 逐字节一致。默认、C5、v2、v3 的历史基准 JSON/CSV 及 F04-B 静态审计复建后字节不变。

| 基准文件 | SHA-256 |
| --- | --- |
| baseline/kimi3_decode.json | `8be636857820c6a75fa8b502fba0a6809be0d6fdc8e7746328751f0eb00b69f6` |
| baseline/kimi3_decode.nodes.csv | `089d82c2d98eedd9d2cf0a9e8bd9790278eedb6f28415d9ed00655970bd85652` |

以下增量核验依赖留存的同场景 I02 文件。

```bash
I02=outputs/m2f04/integration/gated_norm/verified
I03=outputs/m2f04/integration/routing/verified
for name in first baseline rate history; do
    .venv/bin/python evals/m2/audit_f04_routing.py "$I02/$name" "$I03/$name"
done
```

以上为 I03 历史基线，供 I04 增量对账使用。

## 9. I04 输出链实跑记录

2026-12-23，显式 v4 使用 `m2-resource-8-decode-output`。适用条件见第 3.3 节和 [F04-C 输出链证据](M2_F04_SEMANTICS_SPEC.md#6-f04-c-输出链的条件与结论)。默认、C5、v2、v3 保留旧规则。

`output_conditions.py` 核验两个 BF16 权重头部和 9 个算子，检查投影方向、Norm 次数、消费关系和归约轴。`output_access.py` 检查存储、别名和已有计划后，按调用边界接入最终 Norm、未量化 LM head、透传和两级 greedy。保留 18392 个节点及原连边。原 `logits_processing.unexpanded` 沿用 ID，改为 identity，与投影输出复用同一存储。未支持算子从 350 减至 349，移除该叶的特殊操作占位，父模块特殊操作汇总仍未知。

| 相对 I03 的贡献 | 读 B/步 | 写 B/步 |
| --- | ---: | ---: |
| 最终 Norm | 14336 | 14336 |
| LM head | 14336 | 327680 |
| BF16 同址透传 | 0 | 0 |
| 两级 greedy | 328328 | 1928 |
| 合计 | 357000 | 343944 |

加载时转 FP32，不分配整行 FP32 副本。两级归约的块间交换计入采样，语义比较仍为 163839 次。LM head 为 1174405120 MAC、2348810240 FLOP。选行、Norm 内部物化、运行时权重读取和采样元数据仍有未知项。仅含未知访问的方向保留空值，已知小计为 0。透传的 0 表示本条件下没有独立读写。

正式目录为 `outputs/m2f04/integration/output/verified/`。独立脚本从 I03 核对叶和父级增量、原连边、存储变化及 CSV，再从 v3 核对第 4 节累计增量。四组结果均与预期一致。下表均为已知小计，完整值为空，保留 `partial/not_verified` 和空运行时绑定。

| 场景 | S | Token/s | 指标数 | 读 B/步 | 写 B/步 | 驻留 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 98446 | 1120363760 | 464532232 | 1097825152 |
| baseline | 4096 | 20 | 98470 | 1233609968 | 464532232 | 1211071360 |
| rate | 4096 | 40 | 98470 | 1233609968 | 464532232 | 1211071360 |
| history | 8192 | 20 | 98470 | 1346856176 | 464532232 | 1324317568 |

| 基准文件 | SHA-256 |
| --- | --- |
| baseline/kimi3_decode.json | `80cd71887b62fb2e4c9d7145d178365140c2d6cb5a2cb9be02b4b7cd83061a2d` |
| baseline/kimi3_decode.nodes.csv | `e8c389e3420016558767ac7306334d66f2272b63f54bb425a8674f9b3dd9b276` |

基准重复导出 JSON/CSV 与 validate 往返 JSON 逐字节一致。默认、C5、v2、v3 的历史基准 JSON/CSV 及 F04-C 正式审计文件复建后字节不变。运行以下增量核验需要留存的同场景 I03 产物。

```bash
V3=outputs/m2f03/integration/projection/verified
I03=outputs/m2f04/integration/routing/verified
I04=outputs/m2f04/integration/output/verified
for name in first baseline rate history; do
    .venv/bin/python evals/m2/audit_f04_output.py "$V3/$name" "$I03/$name" "$I04/$name"
done
```

I04 的产物作为 I05 独立复建的对照。

## 10. I05 离线交付与人工审阅

2026-12-23，沿用显式 v4 和 `m2-resource-8-decode-output`。用户于 2026-12-23 明确确认“F04人工审阅通过”。签核仅绑定下表 baseline 的完整 SHA-256，显式 v4 范围内 F04 关闭。Q04 跨模块覆盖仍由 F08/F09 汇总，M2 保持开放。

### 审阅入口

仅审阅 `outputs/m2f04/integration/acceptance/baseline/report.html`，S=4096、20 Token/s。交付副本名为 `F04-I05-kimi3-decode-1190353f.html`。请离线打开，检查以下内容是否清楚。

- 第 0 层 KDA 的 `output_gated` 显示 24576 B 原位写回，`output_norm.rsqrt` 另写 384 B。检查 affine 的权重读取仍有未知提示。
- 第 1 层 MoE 的 `router.corrected` 与 `router.gather` 分别说明用偏置选专家和按原分取权。`topk` 解释有限同分优先小 ID，出口索引为 INT32。
- Decode 下最终 Norm、LM head、Logits 透传和采样之间的方向应清晰。透传不另存整行。采样按两级归约展示已知读 328328 B 和写 1928 B，保留元数据读取未知。
- 确认模块和根节点区分已知小计与未知总量，能定位未支持算子。检查下钻、返回和窄窗口详情是否易读。

### 技术结果

独立复建目录为 `outputs/m2f04/integration/rebuild/`，导出及技术记录在 `outputs/m2f04/integration/acceptance/`。四场景 JSON/CSV 与第 9 节逐字节一致。以同场景 I03 和 v3 重验增量及累计值。first 仅核对数据。baseline 重复生成，四个导出文件逐字节一致。

| 报告 | report.html SHA-256 |
| --- | --- |
| baseline | `1190353f6c984665af8d298d942934f38c78fb1aa3e9acbf77ee27bd7fece2f9` |
| rate | `8f40a1145bdafbdef923fe262d5b95ac95b1fe34d85748a91c84a9521ccbd485` |
| history | `65cc019521a968ba68fe67dbcbcdffc3d38637cabfe97f05b3360d0184b36039` |

- 三份 HTML 各自核验内嵌原始字段、展示记录和下载数据。基准 JSON/CSV 摘要见第 9 节。各报告含 18392 节点、18954 个 tensor、18072 个 storage，保留 349 个未支持算子、空运行时绑定及 `partial/not_verified`。
- Chromium 141.0.7390.37 和 Firefox 142.0.1 分别断网打开独立 HTML，六次均无外部请求或控制台错误。下载 HTML、JSON、CSV 后核对摘要，缺失解压 API 和损坏索引均明确报错。
- 基准在两端各核验 16 项通用交互以及 18 个 KDA、11 个 MLA、11 个 F04 详情样例。详细结果在 `acceptance.json`、`delivery-*`、`smoke-*` 和 `interaction-*`。浏览器记录单独保存，不回写导出清单。技术检查不代替视觉审阅。

### 复跑

按[复现说明](REPRODUCIBILITY.md#可选浏览器功能验收)准备独立环境和浏览器路径。使用新目录，以下命令不依赖历史 I03 产物。

```bash
set -e
D=outputs/m2f04/integration/acceptance-rerun
P=outputs/m2f04/integration/rebuild-rerun
B=.browser-venv/bin/python
profile=evals/m2/kimi3_runtime_semantics.json
for spec in first:0:20 baseline:4096:20 rate:4096:40 history:8192:20 repeat:4096:20; do
  IFS=: read -r name history rate <<< "$spec"
  args=(--runtime-profile "$profile" --history-tokens "$history" --target-tokens-per-second "$rate")
  .venv/bin/model2hardware scenario "${args[@]}" --output "$D/scenario-$name.json"
  .venv/bin/model2hardware build-kimi3 "${args[@]}" --output "$P/$name/kimi3_decode.json" --nodes-csv "$P/$name/kimi3_decode.nodes.csv"
  if [[ "$name" == first ]]; then continue; fi
  .venv/bin/python scripts/export_m3.py "$P/$name/kimi3_decode.json" --output-dir "$D/$name"
  if [[ "$name" == repeat ]]; then continue; fi
  .venv/bin/python evals/m3/audit_delivery.py "$D/$name" --output "$D/delivery-$name.json"
  for browser in chromium firefox; do
    "$B" evals/m3/browser_smoke.py "$D/$name" --browser "$browser" --result-json "$D/smoke-$name-$browser.json"
    if [[ "$name" == baseline ]]; then
      "$B" evals/m3/browser_interaction.py "$D/$name" --browser "$browser" --result-json "$D/interaction-$name-$browser.json" --screenshots "$D/review-$browser"
    fi
  done
done
.venv/bin/python evals/m2/audit_f04_delivery.py "$D" --inputs "$P"
make preflight M0_REPORT_DIR="$D/preflight"
make verify-sources
```
