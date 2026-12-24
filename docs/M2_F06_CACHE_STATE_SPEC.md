# M2-F06 · KIMI 3 Decode 缓存、状态与寻址

[F06-D 接入规格](M2_F06_INTEGRATION_SPEC.md) 五项决策已采纳。显式 v6 已接入请求块余量、有效行寻址生产端及 MLA 页号和长度读取。以下 A～C 仍为独立核验。

2026-12-23 启动。首批 F06-A 使用已审阅的显式 v5 输入，独立核验状态有效载荷与 MLA 页尾。沿用 F03-B 条件样例，不选择部署参数。保持产品公式、配置、schema、CLI 和 UI 不变。

## 1. 核算边界

- 固定单步、单请求，历史 S，写入后 N = S + 1。配置层号从 1 开始，IR 层号从 0 开始。检查 93 层分区，以及每个状态的输入、输出、写回、形状、类型和唯一 storage。更新前后共享一份存储，只累计更新后有效字节。
- 每个 KDA 层的卷积历史为 (4−1) × (3 × 96 × 128) × 2 B，递推状态为 96 × 128 × 128 × 4 B。S=0 也保留一个活动状态槽的载荷，不推断初始化流量。vLLM 的 MambaSpec 先逐状态按字节对齐再求和，允许额外页填充。none、无投机分支的单请求最大用量公式为一页，不能据此确定池大小。
- 每个 MLA 层缓存 576 个 BF16 元素/token。对于连续、不跨请求共享、框架块和内核块等长的条件样例，页长 P，逻辑页数 ceil(N/P)，末页空位为 ceil(N/P) × P − N。24 层空位字节为该空位数 × 24 × 576 × 2。页尾只列在条件表，不加进已核验的驻留小计。逻辑页数不等于物理池块数。
- v5 的 cache_block_size、state_pool_slots 为空。容量核算分开列示有效数据、条件尾部和未知的完整分配。不同设备缓存组可共享块池，禁止直接把各层的逻辑页数相加当作分配块数。保留 null block、状态复制、页表等未核验项。

## 2. 来源与后续范围

以 F05-I04 固定配置和快照为输入，复用 F03-B 收据。静态依据为 vLLM 固定提交的 v1/kv_cache_interface.py 中 MLAAttentionSpec、MambaSpec，以及 v1/core/kv_cache_utils.py 的 get_max_concurrency_for_kv_cache_config。前者约束单层布局，后者区分共享设备池和主机池。不得运行上游源码。

F06-B 已按第 5、6 节的限定条件核验分组、池和 null block。F06-C 已按第 7、8 节核验条件状态迁移与寻址字段，并对账 v5 已计索引。新增输入或符号表达需另行评审。F06-A 不关闭 Q03 或 M2。

## 3. F06-A 结果

四组输入均核对 162 个唯一状态 storage 和 324 个输入输出引用。69 层卷积历史合计 15261696 B，递推状态 434110464 B。24 层 MLA 每增加一个历史 token，合计多 27648 B。每组按唯一权重加有效状态重建根驻留小计，均与 v5 一致。下表各列单位为 B。

| 场景 | S | Token/s | KDA 活动状态 | MLA 有效缓存 | 合计有效状态 | 根驻留已知小计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 449372160 | 27648 | 449399808 | 1560414980224 |
| baseline | 4096 | 20 | 449372160 | 113273856 | 562646016 | 1560528226432 |
| rate | 4096 | 40 | 449372160 | 113273856 | 562646016 | 1560528226432 |
| history | 8192 | 20 | 449372160 | 226520064 | 675892224 | 1560641472640 |

以 baseline 和假设的 P=16 为例，4097 个有效 token 每层需 257 个逻辑页，末页剩余 15 个空位，24 层合计空位 414720 B。若只按这些页的内容计算，合计 113688576 B 已包含有效的 113273856 B。五组 P 均为 selected=false。表中数值均不含这些条件空位，不能用来推断实际块管理开销。JSON 中未知项为 null，CSV 中 allocated_bytes 留空。

## 4. 开发复现

正式产物位于 `outputs/m2f06/active/verified/`。使用 F05-I04 的固定四场景及重复基准，从仓库根目录执行以下命令。输入由既有加载器按 256 MiB 上限检查。报告保留配置和 KDA 源文件摘要、缓存接口来源收据、模型与运行时提交、profile 摘要。脚本不下载或运行上游实现。

```bash
set -e
P=outputs/m2f05/integration/weight_reads/verified
D=outputs/m2f06/active/replay
for scene in first baseline rate history repeat; do
  .venv/bin/python scripts/audit_kimi3_cache_state.py "$P/$scene/kimi3_decode.json" \
    --output "$D/$scene/state.json" --csv "$D/$scene/states.csv"
done
.venv/bin/python evals/m2/audit_f06_active.py "$D"
```

独立核验只用标准库，从固定的层分布、字节数和场景复算 JSON 与 CSV，核对空位、未知项、速度不变性和重复构建。baseline 的 SHA-256 如下。

| 文件 | SHA-256 |
| --- | --- |
| state.json | `b6fb70f56d6208fdd30d904c7b658291ebb45a9245a741bfd1b4cacde91d57a7` |
| states.csv | `4541188d61a0e1268b92708093d70aafed79de9cec6ec0e178995fc5a1c7ff8d` |

## 5. F06-B 混合页与单设备共享池核算口径

本批只做独立条件审计。沿用 F06-A 已核验的单步有效载荷，额外限定普通混合管理器、默认分组、单设备、无主机卸载、无额外缓存类型或跳层、无分支共享和预留前瞻。假设各类层按模型层号依次登记、同类规格可合并、布局通过校验且步长不再增补。令 N = S + 1，为普通请求更新后的有效长度。假设部署最大长度 L ≥ N，KDA 在 none、无前缀缓存和无投机时以 L 为块长。L 不从模型上限或 S 反推。

1. 仅在平台走 hybrid MLA 分支、单头 BF16 576 维、唯一非 SSM 后端为 TRITON_MLA 时讨论。记平台调整前注意力块长为 B，最小内核粒度 16，A = max(B, 16, 128)。KDA 每层内容 K 为两份状态分别按 1 或 16 B 对齐后的和。管理块长 P = max(B, round_up(A × ceil(K / (1152 × A)), 16))，两类每层物理页内容统一为 U = 1152 × P。KDA 单层填充 U − K。仅评估 B 在 16 至 128 内且为 16 正倍数的条件。B、P 与内核实际分块分开记录，F06-A 页尾样例不参与累加。
2. 等页时跳过混合页大小打包分支。按类型建桶，宽度取较小桶层数，若较大桶层数严格小于较小桶的 1.5 倍则取较大值。每桶分成 ceil(层数 / 宽度) 组，以步长等于组数的交错切片分层。各组从同一池申请独立块 ID。每个块的字节数 C 取最宽组的字节数。按组拆分有效载荷、页内填充、末页空位、未用层位置，四者相加应等于该组占用的块数乘 C。
3. 当前请求在每个 KDA 组占一块，MLA 组占 ceil(N/P) 块。同一设备池只保留一个 null block，ID 0，已经包含在总块数之内。单独列该请求块与保留块的字节数，不推断调度器可准入、实际空闲或最低硬件规格。
4. 仅在设备缓存预算 M 已知、无覆盖和后续收缩时，总块数为 floor(M/C)。有显式块数覆盖时按覆盖值，跨 rank 取最小值、后续收缩等应以最终块数 T 为准。公共块池规划字节为 T × C，初始可用块为 T − 1。正常容量检查还要使扣除一个保留块后的预算满足按 L 的各组需求。实际 M、L、T 未提供，相关字段留空。分配器额外开销、元数据和状态复制不计入本批。

## 6. F06-B 核验结果

### 6.1 静态证据

固定 vLLM v0.34.0，提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。收据 [hybrid_pool_sources.json](../evals/m2/hybrid_pool_sources.json) 记录 20 份源码及 LICENSE 的 URL、Git blob、长度与 SHA-256。以下路径相对于该提交的 `vllm/`。

| 核验点 | 依据及适用条件 |
| --- | --- |
| KDA 的块长与页内容 | `config/vllm.py:2832–2848,3583–3595` 和 `model_executor/models/config.py:905–919,1081–1118` 处理 hybrid 配置及无前缀时的 mamba_block_size。模型状态来自 `models/kimi_k3/nvidia/model.py:1596–1625,2092–2101`。沿 `kda.py:574,920–928` 经 `model_executor/layers/mamba/gdn/base.py:22` 到 `mamba/abstract.py:30–47,78–99`，状态按形状、类型、对齐量切片，传递填充页长。KDA 增加的 prefill 检查点字段不触发 none 模式的 align 公式 |
| MLA 与平台对齐 | `config/model.py:1676–1696`、`model_executor/layers/attention/mla_attention.py:1567–1598`、`v1/kv_cache_interface.py:741–762,1121–1198`。本例要求平台与层使用一致的 576 维单头 BF16。按 `platforms/interface.py:760–830,950–1149`，MLA 分支将对齐基数至少提高到 128，再按非 SSM 后端粒度取整。`v1/attention/backends/mla/triton_mla.py:126–133` 允许 16 的正倍数。这个检查不证明实际 kernel 页长 |
| 组与共享步长 | `v1/core/kv_cache_config_builder.py:87–103`、`platforms/interface.py:1505–1524` 解析构造器。`v1/core/kv_cache_planning.py:529–603,615–681,718–772,958–977,1157–1221,1778–1825` 区分自定义、同类、混合页打包和等页路径。这里要求普通等页路径。对 `v1/kv_cache_layout.py` 定义的布局，只有在步长对齐不再扩大时，两种次序才复用同一个块字节数。各组从同一地址起点映射，不能把每个视图标注的池大小求和 |
| 申请与保留 | `v1/core/kv_cache_coordinator.py:106–125,990–1015` 在禁用前缀缓存时使用 NoPrefixCache 协调器，它仍持有共享 BlockPool。`single_type_kv_cache_manager.py:405–416,1800–1814` 按已有与所需块数的差申请。表中为更新后的占用，非本步新增量。`block_pool.py:139–165,681–696` 在队列头取出 ID 0 作为 null。KDA、MLA 不各自另扣一块 |
| 预算与准入 | `v1/core/kv_cache_planning.py:1297–1329,1612–1701,1825–1894` 在准入检查中扣除一块，再按总预算规划分配。这个分支的最大请求块需求为 3 + ceil(L/P)，与当前 N 的占用分开。仍须满足用户覆盖、跨 rank 收敛、后续收缩等约束。`v1/core/kv_cache_utils.py:854–875` 的调度块长取组块长的最小公倍数，不能代替单层页长 |

### 6.2 单请求条件账目

上述条件下，调整前 8 个 B 和 2 种状态对齐量得到相同结果。KDA 内容为 6512640 B/层。实际计算为 45 × 128 = 5760 token/MLA 管理块，统一页 6635520 B/层。各 KDA 层补齐 122880 B。KDA 组为 0、4、…、88 层及偏移 1 和 2 的两组，均含 23 层。MLA 组为 3、7、…、91 和 92 层，共 24 层。组号仅用于这个案例，不指认实际运行的 ID。

最宽组为 24 层，每个共享池块为 159252480 B。每个 KDA 组空一个层位置，三组合计 19906560 B。69 层 KDA 页内填充另计 8478720 B。设备池统一保留一个块，折合 159252480 B。下表字节数都仅在第 5 节前提下成立。

| 场景 | N | 请求块数 | 有效载荷 B | MLA 尾部 B | 请求占块 B | 请求与池内保留合计 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 1 | 4 | 449399808 | 159224832 | 637009920 | 796262400 |
| baseline | 4097 | 4 | 562646016 | 45978624 | 637009920 | 796262400 |
| rate | 4097 | 4 | 562646016 | 45978624 | 637009920 | 796262400 |
| history | 8193 | 5 | 675892224 | 91984896 | 796262400 | 955514880 |

基准的 637009920 B 已含 562646016 B 有效数据。若需要与 F06-A 对照，仅差额 74363904 B 来自请求块内部的填充和空位。保留块与请求独立，不能按请求重复计入。所有样例均为 `selected=false`。缺少设备预算、部署长度和最终块数时，完整分配、空闲块和实际准入仍未知。F06-B 不修改产品驻留、访问或报告。

### 6.3 复现

正式产物在 `outputs/m2f06/pool/verified/`。以下命令使用已复核的 F05-I04 及 F06-A 输入，不执行上游源码。

```bash
set -e
.venv/bin/python -m model2hardware.linear_path_sources --hybrid-pool
D=outputs/m2f06/pool/replay
P=outputs/m2f05/integration/weight_reads/verified
for name in first baseline rate history repeat; do
  .venv/bin/python scripts/audit_kimi3_hybrid_pool.py "$P/$name/kimi3_decode.json" \
    --output "$D/$name/pool.json" --csv "$D/$name/groups.csv"
done
.venv/bin/python evals/m2/audit_f06_pool.py "$D" --active outputs/m2f06/active/verified
```

独立复算从 F06-A 逐层记录取数，按固定层分布、页内字节数和块数核对分组、各组明细及根小计。另核对未选项、未知项、速度不变性与重复基准字节。基准摘要如下。

| 文件 | SHA-256 |
| --- | --- |
| pool.json | `c8d9bb469b6ac8ea316c0974d0a080fba076558b46d552729975fd38c8dc446f` |
| groups.csv | `8d21b7033e603e4919962d36d10f39b54886f69065c1b688f84c949331c3040b` |

## 7. F06-C 状态复制与寻址边界

仅审计第 5 节条件样例，继承显式 v5 的单个真实 Decode 行、无前缀复用、无投机、非 align、非 ReplaySSM/RecoverSSM、无上下文分片。再限定普通 GPU runner、无 FULL CUDA graph 暂存、无共享尾块或外部搬运、无滑窗和预分配多余块，页表恰好覆盖当前有效长度，模型确实走纯 Decode 分支。S=0 仅作为显式 Decode 的边界样例。若实际请求被标记为首段 prefill，则不能套用本表。

沿用每次调用边界内的必要元素只计一次。独立统计有效行动态寻址字段，区分生产和消费。跨组程序对同一个位置、行号或查询边界的重复加载不重复加，页表行按组区分。v5 已计读取只核对，不再叠加。令 N=S+1，P 为 F06-B 条件管理块长，H=ceil(N/P)，G=4，R=3+H。非 SSM 组只有 TRITON_MLA，且统一块支持检查通过时，按无拆块分支计算，管理块和内核使用相同 token 粒度。该结论只用于本表。

| 调用 | 有效行读 B | 有效行写 B |
| --- | ---: | ---: |
| 位置和长度 | idx_mapping 8、num_computed_tokens 4、query_start_loc 两项 8 | positions 8、seq_lens 4 |
| 收集批次块表 | idx_mapping 8、num_blocks 4G、原始块表 4R | 批次块表 4R |
| 生成槽位 | idx_mapping 8、query_start_loc 8、positions 8、原始块表当前项 4G | slot_mappings 8G |
| KDA 卷积与递推 | 每层各取一个 INT32 索引，共 69 × 2 × 4，已计 | 无独立索引写 |
| MLA 插入 | 每层一个 INT64 slot，共 24 × 8，已计 | 无独立索引写 |
| MLA 解码 | 每层 H 个 INT32 页号与一份 INT32 seq_lens，共 24 × (4H + 4) | 无独立元数据写 |

不将静态指针表、stride、配置标志、未用行清零、PAD 尾部、调度及 CPU/GPU 暂存、其他算子的索引和重复事务纳入表中。块表更新取决于调度增量，不能按每步重写整表。总量、物理流量和这些排除项保持未知。状态槽迁移与状态本身的读写分开，条件零仅覆盖已核验的额外迁移路径。保留产品 metadata.addressing 和 cache_read 的未知项，不直接修改指标。

## 8. F06-C 静态证据与结果

### 8.1 生产、消费及复制条件

沿用第 6 节固定的 vLLM 提交。补充 [addressing_sources.json](../evals/m2/addressing_sources.json) 中的 15 份实现和原 LICENSE。下列路径以该提交的 `vllm/` 为根，CUDA 文件除外。

| 边界 | 核验依据与限定 |
| --- | --- |
| GPU 上的长度和位置 | `v1/worker/gpu/model_runner.py:1475–1478,1534–1576` 将请求映射转为 INT64，将查询边界写入输入缓冲。`gpu/states.py:61–63` 的已计算 token 计数器为 INT32。`gpu/input_batch.py:29–36,357–411` 按 S 和单步长度写 INT64 位置 S 与 INT32 长度 N，另有依赖最大请求数的填充 |
| 批次块表 | `gpu/model_runner.py:1321–1352,1664–1685` 和 `gpu/block_table.py:65–96,125–158,178–212,275–330` 区分请求持久块表与本次输入表。实际新增 ID 经 StagedWriteTensor 和多组 FusedStagedWriter 写入，依赖调度。无滑窗的 gather 按每组有效块数从原始表复制 INT32 页号。即使没有新块也要区分有效行收集和块表增量更新 |
| 槽位 | `v1/kv_cache_interface.py:328–334`、`gpu/model_runner.py:684–695` 和 `gpu/block_table.py:229–260,334–414`。单设备真实行按原始表当前块号和位置取模计算 slot，各组写一份 INT64。额外程序从有效 token 末端填 PAD 至最大批次容量，无法由单请求长度推出。KDA 的槽位行也会生成，卷积和递推实际读取的是块表索引。不能把生成次数当作层消费次数 |
| KDA 取址 | `gpu/model_states/mamba_hybrid.py:282–288,323–359`、`v1/attention/backends/utils.py:1286–1304` 和 `gdn_attn.py:342–351,373–409,673–685,738–746`。none 返回传入块表，非投机分支取第 0 列。显式排除 FULL 图暂存，未宣称所有框架路径都无复制。首段若满足 no_prior_state 且 is_prefilling 为真，可能转入 prefill |
| KDA 更新 | `models/kimi_k3/nvidia/kda.py:1125–1128,1373–1378,1497–1531` 的纯 Decode 分支将同一索引传给卷积和递推，跳过 prefill 的 gather 与写回分支。`model_executor/layers/mamba/ops/causal_conv1d.py:876–951` 从同一槽读历史并写回更新。`models/kimi_k3/nvidia/ops/third_party/kda/fused_recurrent.py:486–671` 读写同一状态指针并返回 initial_state。两次调用分别读 4 B。核对 69 层每层卷积读 221188 B、写回 221184 B，递推读 6291460 B、写回 6291456 B |
| 额外状态复制 | `gpu/model_states/mamba_hybrid.py:94–112,162–208,388–438` 的 align 预复制与后处理均不触发。第 5 节条件排除 `v1/core/single_type_kv_cache_manager.py:393–403` 的部分命中写时复制。仅上述路径和纯 Decode 绕开的 prefill 状态搬运记条件零。完整复制量仍为 null |
| MLA 页长与分发 | `v1/worker/utils.py:288–326,482–536,648–698` 在后端支持管理块时沿用原长度，无需把块号拆成多个索引。结合第 6 节，5760 可被 16 整除。该限定只影响本批独立计算，不更改 F06-B 未指定的实际内核参数。`gpu/attn_utils.py:461–471,524–559` 按组分发同一槽位行及输入块表，`model_executor/layers/attention/mla_attention.py:2721–2735,2907–2908` 使用解码行切片 |
| MLA 调用 | `csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu` 的 INT64 slot 已归属 cache_append。`v1/attention/backends/mla/triton_mla.py:325–377` 单行单查询不走 repeat_interleave。`v1/attention/ops/triton_decode_attention.py:338–389,611–629,742–778` 按列号整除页长查 INT32 页表，分段和归约均读长度。沿用 F03 的每次 decode_attention_fwd 调用唯一访问口径，长度只记一次，不乘以头数或分段数 |

### 8.2 对账

每个场景核对 14 项生产端字段及 210 项消费端字段。下表均为有效行动态字段 B/步，所有场景均未选择部署参数。

| 场景 | 生产端读 | 生产端写 | KDA 两次索引已计读 | MLA slot 已计读 | MLA 页表及长度读 | 表内读合计 | 尚未计读 | 尚未计写 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 100 | 60 | 552 | 192 | 192 | 1036 | 292 | 60 |
| baseline | 100 | 60 | 552 | 192 | 192 | 1036 | 292 | 60 |
| rate | 100 | 60 | 552 | 192 | 192 | 1036 | 292 | 60 |
| history | 104 | 64 | 552 | 192 | 288 | 1136 | 392 | 64 |

history 相对 baseline 多一个 MLA 页号。批次块表多读写各 4 B，24 个 MLA 调用各多读 4 B。槽位生成只查当前项。以上明细只用来核验访问归属，不能直接加入现有指标。若继续产品接入，须明确运行条件、生产端归属及既有不完整指标的替换规则。完整元数据读写、分配容量和物理流量仍未知。

### 8.3 复现

正式产物位于 `outputs/m2f06/addressing/verified/`。复用 F06-B 及 v5 的输入。开发脚本直接复核固定来源和 v5 数据，不从历史 JSON 取产品指标的增量。独立脚本用标准库从 F06-B 结果与 v5 原始 CSV 核对访问键、字段宽度、去重、状态、速度不变性及重复基准。

```bash
set -e
.venv/bin/python -m model2hardware.linear_path_sources --addressing
D=outputs/m2f06/addressing/replay
P=outputs/m2f05/integration/weight_reads/verified
for name in first baseline rate history repeat; do
  .venv/bin/python scripts/audit_kimi3_addressing.py "$P/$name/kimi3_decode.json" \
    --output "$D/$name/addressing.json" --csv "$D/$name/accesses.csv"
done
.venv/bin/python evals/m2/audit_f06_addressing.py "$D" --pool outputs/m2f06/pool/verified --inputs "$P"
```

| 基准文件 | SHA-256 |
| --- | --- |
| addressing.json | `55e7875492e9da88a4ce638c4a4241595a3cef5c40fdb7c9371d313d50d1f216` |
| accesses.csv | `f180156a7d7c29d0c0ce47091e0c41e1c8abc15eb0aaffee1e2f1dd6658b83e0` |
