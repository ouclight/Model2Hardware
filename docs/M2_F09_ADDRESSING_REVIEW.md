# M2-F09-B · KIMI 3 Decode 寻址审阅

2026-12-25。**25 个占位均已追溯到有效行的寻址步骤。用户已采纳 F09-B-D01～D05。显式 v9 已接入，v8 保留 25 个 unsupported。** 前五节记录独立核验，第 6 节记录产品实施及审阅范围。

## 1. 范围

- KIMI 3 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。F09-A 两案 v8，公式 `m2-resource-20-decode-counts`。每份输入按 SHA-256 固定，复用 F06 混合分组与寻址收据。
- 一个真实请求、一行、一 token、单设备 CP=1，非 FULL graph，无滑窗、共享命中、投机或拆块，KDA none，MLA CUDA Triton BF16。S 表示历史长度，N=S+1 含刚写入的行，P=5760，H=ceil(N/P)。S=0 是公式边界。位置、页号与槽位都从 0 编号，物理页号由块表提供，不能用列号替代。
- 路径以下均相对固定 vLLM 仓库。生产端依据 `vllm/v1/worker/gpu/`，消费端依据 `vllm/v1/attention/` 和 CUDA 插入实现。以下事件按有效逻辑地址计数，物理指令、缓存命中及编译优化均未知。

## 2. 一个生产节点与 93 条控制边

| 步骤 | 证据与语义 | 归属 |
|---|---|---|
| 位置与长度 | `input_batch.py` 357–411，从前缀数组取 end−start=1，位置 S+0，长度 S+1。尾部长度清零 | position 透传，length 已有一次整数加。固定单 token 下的前缀解码和循环下标不计入候选槽位公式 |
| 收集块表 | `block_table.py` 275–330，当前行复制每组有效列，无滑窗时起点为 0。未用行清零，真实行超出有效列的尾部不可读 | 3 个 KDA 组各 1 列，MLA 组 H 列。表复制已有字节，无新增索引算术 |
| 生成槽位 | `model_runner.py` 681–694、752–760，`block_table.py` 90–95、334–414。真实行按组从持久表取 INT32 页号，生成 INT64 槽位。CP=1 无跨设备位置换算 | 同一个 S 对四组分别处理。启用组宽 G 时，列 q=S//G，偏移 r=S%G，槽位 b[q]×G+r |
| KDA | `vllm/model_executor/models/config.py` 1099–1118，`vllm/model_executor/layers/mamba/abstract.py`，`vllm/v1/kv_cache_interface.py` 328–334、1121 起。无前缀缓存、无块长覆盖，KDA 取模型最大长度，要求 G>S。MambaSpec 和 MLAAttentionSpec 沿用启用槽位的默认值 | 三个 KDA 组的槽位被生成。69 层卷积与递推各读本层组批次表第 0 列 INT32 状态索引。控制边进入 convolution.window，不能按槽位替换状态索引 |
| MLA | `csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu` 432–436 等。slot_id≥0 才按商、余数定位写入，负数跳过 | 24 条控制边进入 cache_append。每层读 INT64 槽位，插入端的逆变换不归入 cache_read 或 metadata.addressing |

四个组仅是 F06 条件案例。KDA 的 G 与 MLA 的 P 分开。槽位写入类型不能证明整数乘法的中间宽度。当前案例要求地址有效且中间结果可表示。脚本实例取 G=16384，仅用于检验 KDA 始终取第 0 列，未填入产品配置。

生产端按 F06 的有效字段口径复核。prepare 读写 20/12 B，gather 读写 24+4(3+H) / 4(3+H) B，slot 读写 40/32 B，合计 96+4H / 56+4H B。14 条生产记录、210 条消费记录。消费端索引共 69×2×4 + 24×(8+4H+4) B，已分布到对应叶。93 条控制边只表示依赖。

## 3. 24 个 cache_read

`backends/mla/triton_mla.py` 277–376 传入块表、长度、页长与 is_mla=True。单 token 不扩展查询行。`ops/triton_decode_attention.py` 800 起进入 grouped 路径，见 326–446、498–535。逐层检查 cache_append.out → cache_read → qk 与 latent_values，输入输出均为 [1,N,576]。

1. 无滑窗时，从 0 开始。设分段数 K，W=ceil(N/K)，第 j 段为 [jW,min((j+1)W,N))。跳过空段。CUDA 每块 32 个位置，页表加载和 KV 加载都受段尾掩码约束，不能只检查 i<N，否则前段可能重读后段。有效前缀上的 score 掩码仍由 valid_positions 表达。
2. 对每个有效 i，列号 i//P，页内行 i%P。批次表的 INT32 页号显式扩展到 INT64，随后计算 page×page_stride + row×token_stride。步长来自实际缓存视图，不能默认物理布局连续。页内 512 个 latent 和 64 个附加分量共用行偏移。V 复用 latent，不再次寻址。
3. 页表按有效列计 4H B，长度一次 4 B，KV 按唯一行计 1152N B，每层读小计 1152N+4H+4 B，独立写 0 B。逻辑行数与页表列数不同。96 个头按 16 个头分组，六组重复访问不能乘入唯一字节。两条 scale 加载是否被消除仍未知。
4. 分段数受最大序列长度和 SM 数量等条件影响。审计用 K=1、2、4 交叉验证，均非部署实测。S=4096 时，每个头组分别有 31、31、95 个被屏蔽位置，均恰好读取 4097 个有效逻辑位置。

## 4. 已采纳的产品计数口径

| 编号 | 建议 | 边界 |
|---|---|---|
| F09-B-D01 | 两类节点都采用有效逻辑地址口径。仅在第 1 节完整条件成立时表征，寻址本身 MAC 和 FLOPs 各 0 | 原读写小计和状态不变，缺条件继续未知 |
| F09-B-D02 | metadata.addressing 每组各计一次整除、取余、槽位乘、槽位加，四组共 16 次整数操作 | 含三组已生成但未被 KDA 消费的槽位。按公式计，不折叠常量。不再加 length 或插入端运算 |
| F09-B-D03 | 每层 cache_read 每有效行计整除、取余、页号扩展、两次步长乘和一次偏移加，合计 6N 次 | 按逻辑行计，不按 H、头组、通道或分段复制。整数乘加分开，页号扩展有显式源码依据 |
| F09-B-D04 | 两类节点按叶分别写入 special_operations，逐项解释构成。掩码作为有效域约束，另列尾部样例 | 排除循环控制、程序编号、通用指针基址、固定行准备与设备调度。无全图混合特殊操作总数，不折算指令或 FLOPs |
| F09-B-D05 | 后续接入用显式新配置与公式版本，保留 v8 和旧版字节兼容。先核对图边、Shape、来源及 224 条字段再替换占位 | 验收两案 16 组及旧版、重复导出、离线报告。即使 25 个占位全部解除，精度、物化与峰值仍须单独核验 |

| S | H | 每层既有读小计 B | 每层候选事件 | 24 层同类事件 | 生产端既有读 / 写 B |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 1160 | 6 | 144 | 100 / 60 |
| 4096 | 1 | 4719752 | 24582 | 589968 | 100 / 60 |
| 5758 | 1 | 6634376 | 34554 | 829296 | 100 / 60 |
| 5759 | 1 | 6635528 | 34560 | 829440 | 100 / 60 |
| 5760 | 2 | 6636684 | 34566 | 829584 | 104 / 64 |
| 5761 | 2 | 6637836 | 34572 | 829728 | 104 / 64 |
| 8192 | 2 | 9438348 | 49158 | 1179792 | 104 / 64 |

从 S=5759 到 5760，新增一行和一个页号，每层读小计增加 1156 B，候选事件增加 6 次。两个物化方案的地址结果一致。S=4096 的 20 与 40 token/s 不改变单步结果。

## 5. 反例与复核

- 非连续物理页 [7,2]。S=5759 写槽位 46079，S=5760 写 11520。当前写入与最后一个读取位置一致。
- dummy 请求不读取持久表并产生 −1。禁用映射的真实请求仍取第 0 列，随后输出 −1。负槽位不插入。未用行长度 0 不读缓存，S=0 则读 1 行。未用槽位填 PAD 的写入不计入有效行。实际行的负页号或 null 页不作为合法输入。
- 物理页 [8,8] 会使 i=0、5760 指向同一位置，逻辑位置仍有两个。此例违反无共享条件，审计拒绝沿用唯一载荷公式。页尾陈旧列、空分段和多余掩码位置不访问页表。
- 生产侧表更新、UVA、尾部清零、额外暂存及静态描述符继续沿 F08-D 单列。完整访存、真实部署分段、物理整数指令与时延仍未知。

从仓库根目录执行以下命令，需已恢复的固定来源和 F09-A 原始数据与台账。输出目录须为新目录。

```bash
D=outputs/m2f09
.venv/bin/python -m pytest -q tests/test_f09_addressing.py
.venv/bin/python evals/m2/audit_f09_addressing.py "$D/integration" --output-dir "$D/addressing/replay"
.venv/bin/python evals/m2/audit_f09_addressing_matrix.py "$D/integration" "$D/addressing/replay"
```

正式结果位于 `outputs/m2f09/addressing/verified/`，重复输出在同级 repeat，逐字节一致。summary.json 的 SHA-256 为 `2b37dc22e25b96eb54942bf4e72395a45864dc24a9ef709a45dd14e058d932b1`。独立对照 F09-A 的 unsupported.csv 和 summary.json，共 16 组、400 条节点记录、3584 条字段记录、1488 条控制边。24 项定向测试通过。另在跨页案例注入六组重复计费、同总量字段错配、尾部掩码丢失、长度加法重复和消费归属错接，五项均被拒绝。

## 6. v9 产品接入与验收

2026-12-25。显式选择 `evals/m2/kimi3_runtime_address_fused.json` 或 `evals/m2/kimi3_runtime_address_materialized.json`。新增条件 `address_count_case=k3_active_addresses_v1`，分别绑定同模式的 v8 配置及既有证据链。公式为 `m2-resource-21-active-addresses`，schema、CLI、默认计划和历史配置不变。

先由 F06 检查 14 条生产字段、210 条消费字段和 93 条控制边，F08 检查 NoPE、BF16、Triton MLA、剩余占位及各项既有费用。`address_counts.py` 再验证输入顺序、length 的整数加法、形状及 qk 和 latent_values 两个消费者。只在整组通过后将一个节点改为 active_slot_mapping，24 个改为 paged_kv_read。另行保留 25 个节点及祖先的额外驻留未知条件。没有生成新存储、张量或边。

<a id="61-结果和人工审阅"></a>

### 6.1 结果和人工审阅（已通过）

2026-12-25，用户确认本节指定的融合基准报告通过人工审阅（SHA-256 前缀 `4fdd5d1a`）。以下保留原核验范围。

两案各 8 组，完整 JSON 与 1574704 行 CSV 对账。每组 18392 个节点，16195 个算子叶全部 represented。每组 177 条算术指标状态改变，25 个叶各 3 条从未知变为已知，51 个祖先各 2 条从不完整变为已知。容量、逻辑读写的数值、状态与精度字段保持不变。特殊操作仅在叶级给出。全局保持 partial 和 not_verified，未验证全量运行时语义、累加精度、真实物化或临时峰值。

融合基准 S=4096、20 token/s。根节点 114661310464 MAC、278447371371 FLOPs，按本规格口径为已知。驻留、读、写分别仍为已知小计 1560602590336、137650994132、532963332 B。默认至 v8 共 11 组旧版场景、JSON 和 CSV 逐字节相同。

**人工审阅仅限** `outputs/m2f09/acceptance/fused/baseline/report.html`，SHA-256 `4fdd5d1a0a80d0118964fed599d1950abfb102b96c05692d585d0141f5db676e`。请查看层级、连线、节点下钻及以下详情。旧版人工确认不沿用。

- 根节点保留部分分析及未知项提示，未支持算子为 0。
- `metadata.addressing` 为有效行块表与槽位生成，16 次，读写小计 100 / 60 B。`metadata.length` 仍为一次。
- `layer.003.attention.cache_read` 和 `layer.092.attention.cache_read` 均为 24582 次，读小计 4719752 B，写 0 B，页号扩展与 V 复用有说明。

基准 JSON SHA-256 `6d0e3bb1fce1bd0822c299d65ff971e269579098fbe489dd387899094cbdf370`，CSV SHA-256 `4fea62931788b3664c9b9e7403d859617a2a90f8bb761dd456cbe278787a9c9e`。两案 baseline、history、rate 共六份 HTML 的摘要、两种浏览器离线核验及重复导出结果见 `outputs/m2f09/acceptance/acceptance.json`。每个基准每种浏览器检查 16 项通用交互及 88 个详情样例。图形审阅已通过。

### 6.2 最小复现

在仓库根目录执行，使用新输出目录。产品只读取固定来源和配置，无需历史产物。

```bash
set -e
D=outputs/m2f09/example
.venv/bin/python -m model2hardware build-kimi3 \
  --runtime-profile evals/m2/kimi3_runtime_address_fused.json \
  --history-tokens 4096 --target-tokens-per-second 20 \
  --output "$D/kimi3_decode.json" --nodes-csv "$D/kimi3_decode.nodes.csv"
.venv/bin/python scripts/export_m3.py "$D/kimi3_decode.json" --output-dir "$D/report"
.venv/bin/python -m pytest -q tests/test_f09_addressing.py tests/test_f09_product.py
```

独立核验需 F09-A 及 F09-B 历史证据。以 `outputs/m2f09` 为根，保留 integration、addressing/verified。按 F09-A 第 6 节生成 v9 子目录，将场景的 counts 配置换为 address 配置，旧版兼容目录再加 v8_fused、v8_materialized，对应原 counts 两案。不要套用 v8 的逐字节预期到 v9。每个新场景用以下命令对照历史台账。

```bash
set -e
D=outputs/m2f09
mkdir -p "$D/v9/audit"
for mode in fused materialized; do
  for name in baseline first history rate s5758 s5759 s5760 s5761; do
    .venv/bin/python evals/m2/audit_f09_product.py "$D" "$mode" "$name" \
      > "$D/v9/audit/$mode-$name.json"
  done
done
```

离线导出沿用 F08 接入规格第 11.3 节的 export_m3、audit_delivery、browser_smoke、browser_interaction 四个工具。输入换为 v9，输出换为 acceptance，每案四个导出目录为 baseline、history、rate 和 repeat。delivery 回执在每案根目录，浏览器回执统一放各案 browser 子目录。最后用 `.venv/bin/python evals/m2/audit_f09_delivery.py outputs/m2f09` 汇总。本轮未更新 previews。
