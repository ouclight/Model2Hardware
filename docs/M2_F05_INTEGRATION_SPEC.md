# M2-F05-D · 权重容量与必要读取产品接入规格

2026-12-23 · **用户已整组采纳 F05-D01～D05，I01～I04 已实施**。适用范围为固定 KIMI 3 文本单请求、单步 Decode。依据为 [F05-A～C 独立对账](M2_F05_WEIGHT_LAYOUT_SPEC.md) 与 [F04-I05 已签核 v4](M2_F04_INTEGRATION_SPEC.md#10-i05-离线交付与人工审阅)。显式 v5 已接入基础容量及每步必要权重读取，见第 10 节。第 7～9 节保留 I01～I03 基准。I05 离线技术核验通过，人工审阅见第 11 节。

## 1. 已采纳决策

| 编号 | 实施方案 | 理由与约束 |
| --- | --- | --- |
| F05-D01 | 用现有 `--runtime-profile` 显式启用独立 v5，完整继承 v4，增加冷加载与必要读取条件 | 默认、C5、v2～v4 保留各自行为和复现基线。禁止环境探测或自动迁移 |
| F05-D02 | 一个最终基础参数对应一个 weight storage，融合切片共用 ID。专家 bank 的主引用指向 packed，scale 通过现有额外驻留机制归属消费叶 | 保持单一 `Tensor.storage_id` 和现有 schema。父级按 ID 并集去重，保留可追溯的 scale ID |
| F05-D03 | 常驻只纳入最终基础参数、已核验的条件副本和原状态。第 0 层两份无消费者参数显式挂层 | 加载中的同时存活量单列为证据。未证实的额外驻留、实际释放时点及加载峰值继续未知 |
| F05-D04 | 一步按每个必要权重片段一次计逻辑读取。独立核对 347 个已计叶，仅补 2273 个叶的缺口 | 分离输入激活、权重、索引和写入。保留已有未知项，防止重复计费或把未注册写入改成零 |
| F05-D05 | 分配置、普通参数容量、专家容量、读取、离线验收五批实施 | 每批独立验证且可回退。新报告单独人工审阅，不继承 v4 签核 |

## 2. 配置与证据边界

- 采用 `evals/m2/kimi3_runtime_weights.json` 与 `evals/m2/kimi3_weight_conditions.json`。profile ID 为 `kimi3.decode.unsharded.kda_conv_mla_semantics_weights.v5`，analysis plan 为 `kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_semantics_weights_v5`。复用 scenario、build-kimi3、validate 和离线导出入口，保持现有 Artifact schema、256 MiB 输入上限和 CSV 列。选择 v5 必须同时执行 v4 及其前置条件校验。
- 固定模型 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。绑定 v4 profile SHA-256 `59ff8ffd21677c40dbb0aacb483c61ff9c5e8a93ff1af8bac50bef97fe34e473`、既有条件链、配置、索引、96 份权重头部和 F05-A/B 补充收据。条件文件固定 expert_layout、expert_padding、marlin_native、ordinary_layout、mla、output 等来源收据摘要，逐个校验实际文件。报告记录模型与运行时提交、profile 和条件摘要、规则版本、来源位置及未证实前提。
- 继承 B=1、非投机、单分区、普通 eager、SM100、Triton KDA、TRITON_MLA、Marlin W4A16、NoDPEP Standard、BF16 普通构造和完整词表 greedy。额外限定普通冷加载成功，无预加工、重载、外部保留转换输出、绑权、冗余专家、额外量化或类型覆盖。Marlin 转换结果独立、同设备、稠密且偏移对齐，满足等字节写回。单个有效输入 token，每层 16 个互异有效专家，ID 动态选择。环境条件作为显式假设，不承诺可部署性。
- 共享纯校验及布局推导函数，产品从已验证快照、配置、IR 和旧计划构造映射。不得读取 `outputs/`、调用独立审计脚本、递归构建 v4 Artifact、联网、执行上游代码或依赖完整权重。历史审计仍接受原 v4。条件缺失或冲突、来源漂移、重复项、错误类型、未覆盖权重、拓扑或旧计费不符时拒绝构建，不产生部分输出。仅实际无法证明的额外资源保留未知。

## 3. 唯一存储与归属

先在原始 ID 上完成 v4 绑定、区域前置校验和旧计费核对，再应用 v5 的明确变换。对依赖旧别名或未知类型的校验器分开验证变换前后状态。不得放宽 v4 的校验来接受 v5。内部映射至少保留参数 ID、来源、目标形状与类型、成员 tensor、切片、额外 storage、消费叶及旧金额。每份 storage 使用稳定可重建 ID，禁止保留已被替代的孤立旧项。现有根节点会收集所有持久 storage。

| 类别 | 映射及容量归属 | 明细要求 |
| --- | --- | --- |
| 普通独立参数 | 沿用原 ID。Embedding 和 LM head 两份独立 BF16 矩阵，各 2348810240 B | 保持逻辑 shape。已证实际存储形状和类型分别填入 stored_shape、storage_dtype，计算与累加精度单独处理 |
| 融合投影 | 69 组 KDA 六合一、24 组 MLA 三合一、93 组 dense/shared gate 与 up 二合一。每组用 F05-B 的参数 ID 加 `.storage` | 成员描述各自物理切片的形状。证据列出完整矩阵、行偏移和共享 ID。叶引用整份容量，读只计本切片 |
| 已计项目 | 保留 323 份既有权重及其容量，含 24 份 kv_b。MLA 两视图复用同一份，138 个 KDA 条件副本仍各为已知 0 | 保持 v4 的卷积、A_log、dt_bias、校正偏置和吸收投影约定。门控 Norm 的 FP32 文件参数按 BF16 构造，每层 256 B |
| 无消费者 | 两份参数以原始来源名加 `.storage` 作 ID，通过 `resident_extras` 绑定 `layer.000`，共 28672 B | 没有消费叶，不建虚构读写、tensor 或算子。根、阶段和该层各去重一次 |
| 专家 | 每层 w13、w2 各有独立 packed 与 scale，采用 F05-C 参数 ID 加 `.storage`。gate、up 共享 w13，down 引用 w2 | 主 `storage_id` 指向 packed，两个 w13 消费叶各自通过 `resident_extras` 引用同一 scale ID，w2 同理。scale 按每层每组一份计，禁止按消费者复制 |

专家逻辑 tensor 的 shape、生产者、消费者保持不变。混合表示无法用单一字段完整表达，逻辑 bank 的 stored_shape 与 storage_dtype 保留带理由的未知，分别在 tensor 和 storage 证据中列出 packed INT32、scale E8M0 的 ID、形状、分组 32、容量与共享关系。不要把逻辑权重写成 INT32 计算，也不要把 w13 的逻辑平分解释为物理连续切片。额外 storage 可能在展示索引中没有直接 tensor 引用，须通过现有节点证据和驻留说明可追溯，验收时查找对应 ID。

每层专家四份共 15722348544 B，加载首次替换前原参数和转换结果同时存在共 31444697088 B。后者仅为特定时点参数载荷。排除转换临时量、类型转换中间量、分配器缓存和工作区。若额外常驻副本尚未核实，受影响的驻留汇总保留明确的未知贡献及已知小计，不制造虚假零容量 storage。全局保留状态池、额外副本与未支持区域的未知原因。

## 4. 每步逻辑读取

以 F05-C 参数与消费叶对为唯一计费键。普通融合按行宽切分，专家按 16/896 选中比例，w13 的 packed 与 scale 各逻辑平分到 gate、up。按叶合并后再沿父链求和。读取和容量采用不同聚合规则。

| 检查点 | 每步权重读取 B | 实施约束 |
| --- | ---: | --- |
| Embedding | 14336 | 只取一行，输入 token 索引仍单独处理 |
| KDA 门控 Norm | 每层 256 | 由既有融合区 affine 替换未知权重项，写仍为 0。不能额外注册重叠的普通计划 |
| 最终 Norm | 14336 | 仅替换 affine 的权重未知项。内部读取仍未知，原写入保持 |
| LM head | 2348810240 | 保留 14336 B 输入，合计读 2348824576 B。完整投影无其他未知读时为 known |
| 每层专家 gate、up、down | 每个 93585408 | 每个包含 88080384 B packed 和 5505024 B scale。三者合计 280756224 B。索引、解包和 gather 物化独立保留未知 |
| 已计权重 | 合计 648425344 | 保留原 347 个叶的计费。MLA 只抵扣投影中的权重部分，视图零读；dt_bias 保留不完整读。不可把同叶激活算入抵扣 |

`resource_analysis.py` 在普通计划后使用区域结果覆盖读写。建议由既有区域处理其内部权重，普通计划精确替换指定项。其余无计划的叶在已有指标形成后、父级聚合前合入已核验的权重贡献，保留未决输入及写入。每个键必须恰好有一个处理方。严格验证 2273 个新增权重消费叶中 v4 有 2271 个 unknown 读、2 个 incomplete 读，写有 2202 个 unknown、71 个 known。禁止为未注册方向传空列表，空列表会产生已知 0。已知范围不完整时保留 `value=null` 和 `known_subtotal`。已证完整的方向才可转 known。

## 5. 分批实施与数值验收

| 批次 | 变更范围 | 退出标准 |
| --- | --- | --- |
| I01 | 配置和来源校验，沿用 v4 公式 `m2-resource-8-decode-output` | 显式 v5 可构造且数值与 v4 相同，拒绝条件和来源漂移。明确此时未接入新增计费 |
| I02 | 普通参数驻留，使用 `m2-resource-9-base-weights` | 2320 个普通逻辑权重及两份无消费者映射到 1836 份参数。净增 112861089024 B，storage 总数从 18072 降到 17588。读写不变 |
| I03 | 专家驻留，使用 `m2-resource-10-expert-banks` | 276 个逻辑 bank 改映射到 368 份参数，额外增加 1446456066048 B。共 17680 个 storage，其中 2204 份基础参数与 138 个条件副本。读写不变 |
| I04 | 权重读取，使用 `m2-resource-11-weight-reads` | 共 2620 个权重消费叶，新增已知读 136341837056 B/步。驻留与 I03 相同，写入不变 |
| I05 | 独立复算、离线导出、浏览器与人工审阅 | 满足下列矩阵与交付检查。只有新基准 HTML 获用户确认后才登记本范围签核 |

以下均为**产品根节点预期已知小计**。驻留含原状态，读含原非权重访问。来自 v4 同场景的算术增量，实施时须另从明细独立复算。

| 场景 | S | Token/s | I02 驻留 B | I03/I04 驻留 B | I04 读 B/步 | 写 B/步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 113958914176 | 1560414980224 | 137462200816 | 464532232 |
| baseline | 4096 | 20 | 114072160384 | 1560528226432 | 137575447024 | 464532232 |
| rate | 4096 | 40 | 114072160384 | 1560528226432 | 137575447024 | 464532232 |
| history | 8192 | 20 | 114185406592 | 1560641472640 | 137688693232 | 464532232 |

最终权重基础容量为 1559965580416 B，必要读为 136990262400 B/步。两项分别扣除 v4 已计 648425344 B，净增 1559317155072 B 和 136341837056 B/步。不得将这些差额硬编码到产品。目标速度只影响相应需求约束，不改变每步权重载荷。禁止据此推断 HBM 流量、加载峰值、最低硬件配置或预测时延。

## 6. 回归、交付和关闭标准

- 每批写入独立的 `outputs/m2f05/integration/` 子目录，重复导出与 validate 往返字节一致。负例覆盖旧存储残留、孤立参数遗漏、跨层别名、重复或缺少 scale、重叠行范围、旧权重重复计算、错误 ID、错误专家选中比例、把未知写改为零和配置降级。每批运行工程检查，来源变动时复核来源及 M0。
- 独立验收不导入产品计算函数，逐项比对四个场景的来源、参数、层和父节点并集、读取明细及 CSV。检查 18392 节点、18954 个 tensor、349 个未支持算子，节点 ID、依赖、逻辑 shape、算术、写入、原状态及空运行时绑定保持。保留 `partial/not_verified`，根完整数值仍为 null。不得依靠总和相等掩盖叶间错记。
- 默认、C5、v2、v3、v4 的既有基准 JSON/CSV 各自字节一致。v4 基准 SHA-256 分别为 `80cd71887b62fb2e4c9d7145d178365140c2d6cb5a2cb9be02b4b7cd83061a2d`、`e8c389e3420016558767ac7306334d66f2272b63f54bb425a8674f9b3dd9b276`。新 v5 有预期数据变化，离线导出的下载数据必须与同版输入一致。产品计费不得依赖 UI。若需修改 presentation.py，单独走分支及 PR，并复核同一 Artifact 导出前后 JSON/CSV 不变。
- I05 对 baseline、rate、history 三份离线报告执行 Chromium 和 Firefox 功能核对。重点检查第 0 层、KDA、MLA、共享专家、w13 与 scale、输出头、根小计及未知说明。仅提交新的基准 HTML 人工审阅，按项目约定交付并记录 SHA-256。不得自动刷新 previews。F05 的签核范围不延伸至 F06～F09、完整 M2 或 M4。

## 7. I01 配置与兼容核验

2026-12-23，用户整组采纳 F05-D01～D05。本节为配置批历史记录，当前[开发入口](DEVELOPMENT.md#f05-i04-显式权重读取)生成 I04。I01 的 `weight_layout_case` 为 `k3_unsharded_marlin_cold_v1`，`weight_read_case` 为 `k3_unique_decode_slices_v1`。配置选择只进入场景与根节点条件证据，公式仍为 `m2-resource-8-decode-output`。第 5 节的容量与读取增量从 I02 起分批实施。

`runtime_profile.py` 校验 profile 的原始字节、ID、设置类型与值。场景先核验 MLA、F04，再由 `weight_conditions.py` 绑定 v4 文件、条件摘要、六份收据与其中的固定 vLLM 文件。构建保留前置 F01、模型快照、权重元数据和 IR 核验。未设置 profile 时不启用 v5。旧计划不依赖新增的权重条件文件。

正式结果位于 `outputs/m2f05/integration/configuration/verified/`。以下为基准摘要。

| 文件 | SHA-256 |
| --- | --- |
| evals/m2/kimi3_runtime_weights.json | `37091518a7be956bb925aeb111bfdf0cf9b93fe296d60d51c7bf45482a5223e1` |
| evals/m2/kimi3_weight_conditions.json | `8ac9e3e17fbe91e06c7655278a8bf151ed17ac0f5e4dbbfad26403afcac30c9f` |
| baseline/kimi3_decode.json | `87111ba0ebf1a765a2c61232daff56a5d29bb45ab85d931ca3436bf497507717` |
| baseline/kimi3_decode.nodes.csv | `1217f4ec617a5125f02bcbb364ae23f822f2afc0bcab57965dc9e8cf90fb9597` |

`evals/m2/audit_f05_configuration.py` 独立对比 v4 与 v5。仅允许计划、配置身份、条件和对应来源证据变化。四组场景全部通过，独立构造的场景与内嵌场景相同。根节点的已知小计如下，完整值保持 null。

| 场景 | S | Token/s | 指标及 CSV 行数 | 驻留 B | 读 B/步 | 写 B/步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 98446 | 1097825152 | 1120363760 | 464532232 |
| baseline | 4096 | 20 | 98470 | 1211071360 | 1233609968 | 464532232 |
| rate | 4096 | 40 | 98470 | 1211071360 | 1233609968 | 464532232 |
| history | 8192 | 20 | 98470 | 1324317568 | 1346856176 | 464532232 |

每组保留 18392 个节点、18954 个 tensor、18072 个 storage、349 个未支持算子和 `partial/not_verified`。基准重复 JSON/CSV 与 validate 往返 JSON 逐字节一致。默认、C5、v2、v3、v4 的基准 JSON/CSV 各自与历史文件字节一致。无新增人工审阅报告，I05 再交付。

## 8. I02 普通权重容量核验

2026-12-23，本节为 I02 历史基准，profile 与条件摘要沿用第 7 节。公式为 `m2-resource-9-base-weights`。正式目录为 `outputs/m2f05/integration/base_weights/verified/`。

### 接入与归属

- `parameter_layout.py` 从 F05-B/C 提取共用的形状、来源、融合切片和消费者验证。产品通过 `base_weights.py` 直接从固定配置、头部与权重绑定重建普通参数。运行时不读开发审计文件。
- 在 v4 的卷积、MLA、门控 Norm 等旧图校验全部完成后核对替换前的 storage、条件副本和既有计费，再应用变换。保留 323 份已计权重、138 份零副本和 276 份未计的路由专家逻辑 bank。1997 个原未知权重 tensor 映射到 1511 份 BF16 参数，另新增两份无消费者参数。独立矩阵沿用 ID，融合组删除原分片 storage。总数为 `18072 − 1997 + 1511 + 2 = 17588`。
- 例如第 0 层 KDA 的 q_proj 和 b_proj 共享 `attention.in_proj_qkvgfab.weight.storage`。对应物理切片分别为 [12288,7168]、[96,7168]，起始行为 0、49280。完整矩阵容量 707854336 B，父级仅收一次。第 0 层两份 AttnRes 参数共 28672 B，归于层及其祖先。
- 基础参数 storage 记录条件已知容量。受影响节点驻留保留额外副本未知，已知小计按原状态与基础参数的 ID 并集计算。节点没有新增读取或写入，未覆盖的格式转换仍未支持。349 个未支持算子、18392 个节点、18954 个 tensor 和 `partial/not_verified` 保持。

### 独立对照

`evals/m2/audit_f05_base_weights.py` 不导入产品代码，从 I01 逻辑形状、独立分组和消费边复算切片、字节与父级并集。每组核对 3234 个受影响节点和全部 JSON/CSV 行。与 I01 相比每组净增 112861089024 B 驻留已知小计，其他指标保持原值和状态。

| 场景 | S | Token/s | 驻留 B | 读 B/步 | 写 B/步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 113958914176 | 1120363760 | 464532232 |
| baseline | 4096 | 20 | 114072160384 | 1233609968 | 464532232 |
| rate | 4096 | 40 | 114072160384 | 1233609968 | 464532232 |
| history | 8192 | 20 | 114185406592 | 1346856176 | 464532232 |

| 基准文件 | SHA-256 |
| --- | --- |
| baseline/kimi3_decode.json | `86fb27fb3c16ad31f9e14eb2e3d056b622489fc5dbe03502b2aa03260006abe0` |
| baseline/kimi3_decode.nodes.csv | `ede704a959a66589ccabc5b08fd6fc9695b312f1c48065dc0d2f2c1852e46855` |

独立构造与内嵌场景一致，重复基准 JSON/CSV、validate 往返 JSON 均字节一致。默认、C5、v2、v3、v4 的基准 JSON/CSV 与历史文件逐字节一致。I03 接入专家基础容量，I04 再处理必要读取。I05 前不更新审阅报告。

## 9. I03 路由专家容量核验

2026-12-23，使用[显式 v5 入口](DEVELOPMENT.md#f05-i03-显式专家权重容量)，profile 与条件文件沿用第 7 节。公式为 `m2-resource-10-expert-banks`，正式目录为 `outputs/m2f05/integration/expert_banks/verified/`。

### 布局和访问边界

`expert_parameters.py` 共用 F05-A 的头部绑定、Marlin 形状和 top-k 路径检查。`expert_weights.py` 从固定配置与头部核对 494592 个专家条目。第 1～92 层各自驻留全部 896 个专家。第 0 层为 dense，保持 I02。校验旧 bank、别名、消费者、输入边、目标形状、类型和额外归属后统一替换旧存储。每层的四份参数如下。

| 参数 | 运行形状 | 条件容量 B | 归属 |
| --- | --- | ---: | --- |
| w13_weight | [896,224,12288] INT32 | 9865003008 | gate、up 共用 |
| w13_weight_scale | [896,112,6144] E8M0 | 616562688 | 两个 gather 共用 |
| w2_weight | [896,192,7168] INT32 | 4932501504 | down |
| w2_weight_scale | [896,96,3584] E8M0 | 308281344 | down_gather |

以同层 `ffn.selected_experts.` 为前缀，参数名后加 `.storage`。逻辑 bank 主引用指向 packed，scale 由对应 gather 叶通过 `resident_extras` 归属。叶、tensor 和 storage 的条件证据列出两个存储 ID、形状、类型及字节，逻辑 bank 的单一存储类型和形状保留带原因的未知。gate、up 叶各引用 10481565696 B，共享父级只收一次。加上 down 的 5240782848 B，每层合计 15722348544 B。加载期临时重排量不入账。

全模型新增 packed 1361370415104 B 和 scale 85085650944 B。普通与专家基础权重共 1559965580416 B。保留 138 个 KDA 条件零副本。storage 总数为 `17588 − 276 + 368 = 17680`。完整状态池、额外常驻副本和峰值仍未知，根节点下表为已知小计。动态选中 16 个专家的读取留给 I04，I03 保留 I02 全部读写与算术指标。

| 场景 | S | Token/s | 驻留 B | 读 B/步 | 写 B/步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 1560414980224 | 1120363760 | 464532232 |
| baseline | 4096 | 20 | 1560528226432 | 1233609968 | 464532232 |
| rate | 4096 | 40 | 1560528226432 | 1233609968 | 464532232 |
| history | 8192 | 20 | 1560641472640 | 1346856176 | 464532232 |

### 回归与复现

`evals/m2/audit_f05_expert_banks.py` 不导入产品代码，从 I02 的三份逻辑矩阵分别计算每元素 4 位及每 32 个元素 1 B scale，按物理 ID 合并，再沿实际父链取并集。四组场景每组核对 554 个节点的增量、全部存储和 JSON/CSV 指标。保留 18392 个节点、18954 个 tensor、349 个未支持算子、空运行时绑定以及 `partial/not_verified`。

| 基准文件 | SHA-256 |
| --- | --- |
| baseline/kimi3_decode.json | `5f8c167b861de9becb680c1ea439d6a400c16dcddbcc82cea2474dc08bd64960` |
| baseline/kimi3_decode.nodes.csv | `d767fa527d00ecb850eda2ff85608a957f9da485ad9ba7b24c3d9d5685d6388b` |

各组独立场景与内嵌场景一致。重复基准 JSON/CSV 和 validate 往返 JSON 字节一致。默认、C5、v2、v3 和 v4 的基准 JSON/CSV 均逐字节复现。未生成新 HTML，I05 单独交付。

## 10. I04 每步必要权重读取核验

显式 v5 使用 `m2-resource-11-weight-reads`。正式目录为 `outputs/m2f05/integration/weight_reads/verified/`。复现步骤见[开发文档](DEVELOPMENT.md#f05-i04-显式权重读取)。

- `base_weights.py` 按普通参数与融合切片登记消费叶，`weight_reads.py` 按每层 16/896 计算路由专家份额，w13 的 packed 和 scale 都分给 gate、up 各一半。逐 storage 核对覆盖量。第 0 层两个未消费参数只计驻留，Embedding 每步取一行。
- 2620 个消费叶的必要权重读取共 136990262400 B/步，其中路由专家 25829572608 B/步。347 个叶原已计权重 648425344 B/步，原值保留。其余 2273 个叶净增 136341837056 B/步。MLA 投影原有激活不抵扣，dt_bias 仍有未知项。
- 69 个 KDA 门控 Norm affine 在原融合区内各计 256 B，写仍为零。同步更新节点与写入证据的权重说明。LM head 投影保留 14336 B 激活，合计读 2348824576 B。上述 70 个叶读取为 known，另 2203 个叶仍为 incomplete，包括内部读取未知的最终 Norm。原未知写入均保留。

| 场景 | S | Token/s | 驻留小计 B | 逻辑读小计 B/步 | 逻辑写小计 B/步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 1560414980224 | 137462200816 | 464532232 |
| baseline | 4096 | 20 | 1560528226432 | 137575447024 | 464532232 |
| rate | 4096 | 40 | 1560528226432 | 137575447024 | 464532232 |
| history | 8192 | 20 | 1560641472640 | 137688693232 | 464532232 |

`evals/m2/audit_f05_weight_reads.py` 仅用标准库，从同场景 I03 的逻辑形状、消费者和父链独立复算。每组逐项核对 3602 个读量变化节点及其余 JSON/CSV 字段。驻留、写入数值与状态、算术、拓扑及空运行时绑定不变。保留 18392 个节点、18954 个 tensor、17680 个 storage、349 个未支持算子及 `partial/not_verified`。完整读写和容量仍为 null。逻辑读取不含物理重载，不能直接解释为 HBM 流量。

| 基准文件 | SHA-256 |
| --- | --- |
| baseline/kimi3_decode.json | `44f7f6f578465cb0df5a30551780d8508e028b77056248f58a3de45dcddfa40b` |
| baseline/kimi3_decode.nodes.csv | `b940d331a5a5e151074af9b9fadf3f72183771fa07ad25cf7eafd385668e3aac` |

独立场景与内嵌场景一致。基准重复构建、validate 往返、默认和 C5～v4 的历史基准、F05-A～C 独立审计输出均逐字节复现。I05 另行导出离线报告并进行浏览器核验与人工审阅。

## 11. I05 离线交付与人工审阅

2026-12-23，基于第 10 节的显式 v5 产物，公式 `m2-resource-11-weight-reads`。审阅范围仅为下表 baseline。用户于 2026-12-23 确认人工审阅通过，签核仅绑定下表 baseline 的 SHA-256。F05 在显式 v5 范围内关闭。额外副本、峰值与完整访存仍未知，M2 保持开放。

### 审阅入口

离线打开 `outputs/m2f05/integration/acceptance/baseline/report.html` 或审阅仓库中的同字节副本 `model2hardware/F05-I05-kimi3-decode-d028e685.html`。建议按以下顺序检查。

1. 在根节点区分驻留、每步逻辑读写的已知小计和未知总量。对照第 10 节的 baseline 行，确认页面仍标注部分分析。
2. 在第 0 层查看无消费者的 AttnRes 权重，检查 KDA 门控 Norm affine 共享的 256 B 读取。第 3 层 MLA 的两份视图共享同一份 kv_b。
3. 在第 1 层对照共享专家与路由专家。查看 gate、up 共用的 w13 和 scale，区分全量 896 个常驻专家与每步选中的 16 个专家。每个 gather 必要权重读 93585408 B，其他访问仍有未知项。
4. 在输出链检查最终 Norm affine 内部读取未知，以及 LM head 的 2348824576 B 已包含 14336 B 输入激活。确认详情中来源与未知原因可读，箭头、层间导航、缩放与抽屉可用。

| 场景 | S | Token/s | report.html SHA-256 |
| --- | ---: | ---: | --- |
| baseline | 4096 | 20 | `d028e6851b5cd083007d5d0e9e03f43ca9db8d3338e5ec3a291153a35e4f4d88` |
| rate | 4096 | 40 | `8b4780382f4dcaa10b5491a222183d64bf98c2154bde6cd593730c0949b66870` |
| history | 8192 | 20 | `af7fd256da1062a4e1b94b9e26d6ea5eba531281f88f52e9d439ac2a9d71a38b` |

### 自动核验范围

- 四个场景从 v4 到 I01～I04 逐批独立复算。first 仅核对数据，共 98446 项指标。其余各有 98470 项指标，每份 HTML 核验 617 个数据块、原始字段和展示记录。基准重复导出四个文件逐字节一致。
- Chromium 141.0.7390.37 与 Firefox 142.0.1 各自只打开单份 HTML，检查三场景加载、下载摘要、损坏索引与缺失原生 API 提示。没有外部请求和控制台错误。JSON、CSV 下载与 I04 对应输入字节一致。
- 基准在每个浏览器各执行 16 项通用交互和 51 项详情检查（KDA 18、MLA 11、F04 11、F05 11）。截图用于定位问题，不做像素比对。汇总与明细见 `acceptance.json`、`delivery-*`、`smoke-*`、`interaction-*`。

### 复现

在仓库根目录使用 Bash。保留四个场景的历史输入和 I04 重复基准，使用新的输出目录。将 B 指向已配好 Playwright 和双浏览器的独立 Python 环境。

```bash
set -e
D=outputs/m2f05/integration/acceptance-replay
F=outputs/m2f05/integration
P=$F/weight_reads/verified
B=.browser-venv/bin/python
mkdir "$D"
for name in first baseline rate history repeat; do
  if [[ "$name" != repeat ]]; then
    cp "$P/scenario-$name.json" "$D/"
    old=outputs/m2f04/integration/output/verified/$name
    for stage in configuration base_weights expert_banks weight_reads; do
      new=$F/$stage/verified/$name
      .venv/bin/python "evals/m2/audit_f05_$stage.py" "$old" "$new" > "$D/$stage-$name.json"
      old=$new
    done
  fi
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
.venv/bin/python evals/m2/audit_f05_delivery.py "$D" --inputs "$P"
make preflight M0_REPORT_DIR="$D/preflight"
make verify-sources
```
