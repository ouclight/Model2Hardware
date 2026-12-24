# M2-F08 全算子覆盖与资源缺口审计

2026-12-24，开发审计。输入限定为 F07-I04 两份显式 v7 配置的 first、baseline、rate、history 原始 Artifact。固定 SHA-256、快照和场景，使用语义 IR、节点证据及原指标。审计不改变产品数值、接口、UI 或历史报告。

## 1. 口径

- 仅统计 kind=operator。按算子名称、算术规则和支持状态分组。每个节点恰好一次，保留 ID、来源、输入输出 Tensor、存储身份、逻辑及存储形状、存储/计算/累加 dtype。输入清单来自 consumers，包含控制输入，不表示数值操作数次序。
- 每个方向保留原 value、known_subtotal、status、formula_ref 与证据。缺少 special_operations 行单列为 not_emitted，不补零。检查收缩的 1 FMA = 2 FLOPs。独立公式验证须有可追溯的测试，规则族测试、部分直接断言和未知传播测试分开。未登记测试不等于仓库没有测试。
- 容量沿用叶节点 resident_capacity。共享存储不累加，不把临时存储计入驻留。未知或不完整的读写保留原因。融合、视图、已由其他节点计费的情况需要按区域复核，不能从未知行数直接推导待补字节数。
- 只统计精度字段是否给出。未知值可能包含不适用项，不将外部条件证明直接写回 IR。支持状态、算术计数、精度、读写、独立测试分别衡量。F08-A 不关闭 F01、F08、Q01～Q05 或 M2。

## 2. 如何查看清单

正式目录为 `outputs/m2f08/inventory/verified/<mode>/<case>/`。建议先看 `fused/baseline/groups.csv`，再用 `operators.csv` 按 operator 或 node_id 定位。两案四场景均以 F07 原始数据离线审计，无需 GPU。

| 文件 | 用途 |
|---|---|
| summary.json | 来源、模型与运行时 commit、输入摘要、场景、公式版本和覆盖统计 |
| groups.csv | 45 组算子及规则，含出现次数、样例 ID、公式说明、各状态分布、已关联的计数测试与未支持原因 |
| operators.csv | 每个叶一行。occurrences 为同名算子的总数，分规则出现次数看 groups.csv。input_* 的数组与 inputs 按下标对应，空值结合状态解读 |
| coverage.json | operators 保留原指标的取值、小计、单位、依据和缺口原因。用输入输出 ID 连接 tensors 字典，查看 dtype 和 shape 的值与未知原因。通过 node_id 和字段名可回查原 Artifact 的完整证据和条件 |
| 上级目录的 verified-场景名.json | 独立回读与复算回执，包含原始 Artifact 摘要以及逐叶汇总的四项已知小计 |
| verified/matrix.json | 两案的跨场景复核结果。仅汇总可加的 MACs、FLOPs、逻辑读写 |

`gaps` 表示需要核验的字段，同一节点可能具有多个标记。精度统计按输出 Tensor 登记，不能把输出的 compute_dtype 当作全部输入类型。分组中 `add_scalar` 分整数、浮点两种规则，因此组数多于算子种类数。

## 3. 基准结果与后续工作

### 3.1 算术和支持状态

两案各 16195 个叶、44 种算子、18954 个 Tensor。15846 个叶已表征且有 MACs、FLOPs 值，349 个叶仍为 unsupported，两项均未知。下表只针对显式 v7。

| 后续建议 | 当前节点 | 数量 | 当前读写口径 | 需要核验 |
|---|---|---:|---|---|
| F08-B | selected_experts 下的 gate_format、up_format、down_format | 各 92，共 276 | 两方向未知 | 沿 F01、F05 验证 MXFP4 packed、scale、Marlin 重排、计算与累加类型。区分加载期与单步开销，避免重复计入原权重费用 |
| F08-C | MLA query_format、cache_format | 各 24，共 48 | 两方向已知 | 逐层确认 BF16 同型路径是否存在独立转换运算，核实支撑零算术的条件 |
| F08-C | MLA cache_read | 24 | 读有小计，写已知 | 区分已有 KV 和页号、长度费用与未覆盖的寻址操作 |
| F08-D | metadata.addressing | 1 | 两方向有小计 | 复核持久表、填充、暂存、静态字段的单步边界，保留无法确定的开销 |

另有 92 个已表征的 topk_indices，其比较次数未知，逻辑读写已知。特殊操作共 441 个未知，含上述 349 个，不能重复相加。S=4096 时 3872 个叶单列已知特殊操作，11882 个叶未单列。S=0 时 24 个 MLA reduce_max 各自仅有一个有效位置，对应 24 行不再单列，已知行数为 3848。原导出中未单列字段与明确的未知项分开保存。

### 3.2 资源和精度

| 指标 | 已知 | 有小计 | 未知 |
|---|---:|---:|---:|
| 驻留容量，两案相同 | 13249 | 2946 | 0 |
| 逻辑读，融合 | 4829 | 3201 | 8165 |
| 逻辑写，融合 | 4993 | 1741 | 9461 |
| 逻辑读，单独物化 | 4829 | 3225 | 8141 |
| 逻辑写，单独物化 | 4993 | 1765 | 9437 |

融合案有 9185 个已表征叶至少一个方向为 unknown，单独物化案为 9161 个。前者包括 2231 个 multiply、928 个 cast、740 个 scale。首先查其融合边界及费用归属，不应逐个假定有额外传输。两案只有 24 个 MLA output_sigmoid 叶的读写小计发生变化，各方向相差 589824 B/步。对应 24 个 gate_mul 的说明随输入来源变化，字节数相同。

全部 Tensor 的逻辑形状已给出，实际存储形状给出 2692 个。存储、计算、累加 dtype 分别给出 3824、8983、1254 个。优先核查需要精度分类的收缩类输出。

| 收缩算子 | 数量 | 输出 compute_dtype 未知 | 输出 accumulation_dtype 未知 |
|---|---:|---:|---:|
| matmul | 1228 | 1228 | 1228 |
| batched_matmul | 96 | 96 | 96 |
| expert_batched_matmul | 276 | 276 | 276 |
| state_matvec | 138 | 0 | 138 |
| 合计 | 1738 | 1600 | 1738 |

以上是产品字段的现状。需把 F01、F03、F05、F07 已有条件证据与缺字段逐项对照，区分已知但未接入、仅有条件证据、无证据及不适用。276 个专家收缩与 276 个格式节点属于不同叶。八组输入均已核对每个格式输出确实接入同层同投影的专家矩阵乘。可用以下路径直接提取 F08-B 的配对清单。

- 节点前缀为 `kimi3.decode.baseline.decode.layer.NNN.ffn.selected_experts.`，NNN 从 001 到 092。
- 每层按 gate、up、down 将 `*_format` 的 output 与 `*_proj` 的 inputs 连接。分别核验实际数据表示、每步发生的工作、旧收费归属和精度来源。

### 3.3 公式与测试证据

独立脚本不导入产品计数代码。按固定 K3 的输入输出形状复算收缩、归约、逐元素、比较、特殊操作和数据移动的显式算术。收缩宽度取激活的收缩维度，pv 使用可见序列长度。专家 combine 只归约带权数据，剔除路由索引。对 349 个 unsupported 只核对未知传播。对 Top-K 不猜测比较算法。全部场景逐叶校验通过。基准 MACs、FLOPs 已知小计为 114661310464、229826999403。每次 FMA 计 2 FLOPs，另有浮点加减乘除等，不能将根 FLOPs 直接设为两倍 MACs。

`test_scope` 索引当前 `tests/test_resource_analysis.py` 中明确的计数断言。按算子路径对应的测试范围分类，类别互斥。它只回答本批登记的测试能支持何种结论，不表示 pytest 执行覆盖率。

| 标记 | 数量 | 含义 |
|---|---:|---|
| fixture_assertion | 12 | 有匹配路径的小图计数断言，可能仅覆盖某个方向或某一指标 |
| rule_example | 13403 | 同一计数规则有独立算例，尚未逐个证明算子及其输入选择 |
| unknown_guard | 93 | 寻址和 Top-K 有未知传播断言，Top-K 样例沿用同类路径 |
| unmapped | 2687 | 此索引尚未关联计数测试，包含 2339 个数据移动叶和 348 个未支持叶 |

后续 F08-E 应补齐每类公式的小尺寸独立 golden，并关联已有模块数值测试。F08-F 再核对产品接入、资源缺口与 M0-03～05、Q01～Q05。仅凭本次形状复算不能证明真实后端执行、精度或物化，F09 最终验收另行进行。

## 4. 复现和验证

使用 [F07-I04 接入规格第 10 节](M2_F07_INTEGRATION_SPEC.md) 所列原始数据。开发入口只接受固定八个摘要，repeat 复用各自基准摘要。输出目录请用新路径，脚本拒绝覆盖不同内容。下列命令从仓库根目录运行。

```bash
set -e
P=outputs/m2f07/integration/attention/verified
D=outputs/m2f08/inventory/replay
for mode in fused materialized; do
  for name in first baseline rate history repeat; do
    A="$D/$mode/$name"
    S="$P/$mode/$name"
    .venv/bin/python scripts/audit_kimi3_f08.py "$S/kimi3_decode.json" --output-dir "$A"
    if [ "$name" != repeat ]; then
      .venv/bin/python evals/m2/audit_f08_coverage.py "$S" "$A" "$mode" "$name" \
        > "$D/$mode/verified-$name.json"
    fi
  done
done
.venv/bin/python evals/m2/audit_f08_matrix.py "$D" > "$D/matrix.json"
```

两案基准各重复生成一次，四份文件逐字节一致。改变目标速率 20→40 token/s，两个 CSV 均不变。历史长度 0、4096、8192 分别校验。所有产物只写在 outputs 下，不作为产品输入。

2026-12-24 核验记录。新增 14 项单测，全仓 1847 项通过，Ruff、mypy、M0 695/695 和 311 个来源哈希通过。两份独立复核脚本另行执行 Ruff 与格式检查。审计只读取原始产品数据，未新增 HTML 或人工图审。

## 5. F08-B

2026-12-24，专家格式与收缩精度的条件审计。每个场景单独核对 92 层 × 3 个角色，276 个格式叶与 276 个投影叶一一对应。8 个场景共核对 2208 对。结果在 `outputs/m2f08/experts/verified/{fused,materialized}/{first,baseline,history,rate}/`。每个目录含 `experts.json` 和 `pairs.csv`。JSON 的 banks 保存逻辑权重来源、加载和重排后的 shape、dtype、容量与选中份额。CSV 每行对应一个逻辑投影，gate 和 up 共享同一次 GEMM1，不能按两次 GEMM1 计算。

### 5.1 适用条件与证据

限定 F07-I04 显式 v7、单请求单步、普通 eager Marlin W4A16、BF16 激活、无零点、无 hook、输入端不乘路由权重、禁用原子累加、启用 FP32 归约，且命中对应原生模板。两案只在 MLA 物化上不同。沿用 F05 的权重头部、配置及重排核验，F07 的调用条件。新增 [原生源码收据](../evals/m2/expert_compute_sources.json) 对应固定 vLLM v0.34.0 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。下列行号均指该提交。

| 环节 | 源码定位 | 核验结果 |
| --- | --- | --- |
| 加载 | `marlin_utils_fp4.py` 125–131、262–285、521–569 | U8 容器每字节两个 E2M1 权重。每 32 个 K 元素共享一个 E8M0 scale。先按专家打包重排为 INT32 容器，scale 经参数类型、转置和置换回到 E8M0。两种容器均不代表 MMA 精度 |
| 调用 | `fused_moe/experts/marlin_moe.py` 88–196、590 附近、686–738、821–848，`_custom_ops.py` 2452–2506 | GEMM1 使用合并 w13，(M,N,K,top_k)=(1,6144,3584,16)。GEMM2 使用 w2，参数为 (16,3584,3072,1)。两个输出缓冲区沿输入 BF16 |
| 构建与分派 | `CMakeLists.txt` 1445–1520，`generate_kernels.py` 94–102，MoE Marlin `ops.cu` 379–424、502–530、643–644 和 `kernel.h` | 生成器列出 BF16 × E2M1、E8M0、group_blocks=2，组宽为 2×16。绑定和参数检查与该路径相符。未核实安装包或实际 GPU 选型 |
| 片段解码 | `marlin_template.h` 112–120、273–326、1041–1152，`dequant.h` 434–471、507–519 | E8M0 路径未跳过指数修正。寄存器内取符号和幅值，按 BF16 位放置后乘 2^126，再乘组 scale。MMA 两个输入均为 BF16 |
| 累加与写回 | `marlin_dtypes.cuh` 59–70，`marlin_mma.h` 69、141，`marlin_template.h` 1309、1403、1656–1679 | 普通及转置 MMA 指令均为 f32.bf16.bf16.f32。多切片且满足归约条件时走 FP32 暂存归约。写回转换到 BF16。不能据此认定所有调用都使用多切片 |
| 路由 | `marlin_template.h` 476–484、1477–1485 | GEMM2 加权时将 FP32 路由权重转为 BF16，与已转换的 BF16 结果相乘。沿用已有加权语义，不重复记入投影或格式转换。此证据不延伸到跨专家求和 |

极值限制见 `dequant.h`。对传入原生模板的 E8M0 码 1～254，位移得到 2^(码值−127)。编码 0 对应的 2^-127 在该位移中变为零。编码 255 不纳入有限数值等价结论。只读权重头部无法判定实际 scale 分布，也不能保证乘积无溢出、下溢或舍入。小尺寸位模式测试覆盖全部 E2M1 编码和 E8M0 边界，未执行 CUDA。

### 5.2 计费与接入边界

每个角色选中元素数 T = 16 × 3584 × 3072 = 176160768。gate、up 对应 w13 的不同部分。down 的 K、N 对调。92 层的 368 个独立存储分量按 w13/w2 各自的权重和 scale 去重。

| 单请求单步口径 | 每角色每层 | 全部 276 对 | 处理 |
| --- | ---: | ---: | --- |
| 选中 packed 字节 T/2 | 88080384 | 24310185984 | 已包含在 gather 读取小计 |
| 选中 scale 字节 T/32 | 5505024 | 1519386624 | 已包含在同一小计 |
| 投影 MAC | 176160768 | 48620371968 | 已由投影计入 |
| 投影 FLOPs | 352321536 | 97240743936 | 1 FMA = 2 FLOPs |
| 组缩放乘法标量等价数 | 176160768 | 48620371968 | 每个选中权重解码一次的条件口径 |
| 指数修正乘法标量等价数 | 176160768 | 48620371968 | 模板实现细节，单独列出 |

全部专家常驻 1446456066048 B，与单步选中读取 25829572608 B 分开。加载期重排不按 token 收费，寄存器解码没有独立的完整 BF16 权重矩阵分配证据。保留索引、分块重读、临时空间访问、实际执行次数及物理流量未知。后两项乘法描述每个权重解码一次时的标量工作量，不含填充、重复解码、位操作或指令打包，不能直接叠加到产品 FLOPs。

本批仅建立条件证据。产品仍有 349 个 unsupported 叶，含 276 个专家格式叶。保留原算术、精度和流量字段。F08-F 接入前需区分数学缩放与实现开销，明确格式叶计数和融合归属，再变更规则版本。下一步 F08-C 核对 24 层 MLA 的 48 个格式叶与 24 个 cache_read 叶。

### 5.3 复现

先按第 4 节准备 A 台账。以下示例读取已核验台账，若使用 replay 目录，替换最后一行的第一个目录。复核程序独立对照 A 的来源摘要、输入输出边、形状、指标、存储和 B 的 JSON/CSV，检查每案重复基准逐字节一致。

```bash
set -e
.venv/bin/python -m model2hardware.linear_path_sources --expert-compute
P=outputs/m2f07/integration/attention/verified
D=outputs/m2f08/experts/replay
for mode in fused materialized; do
  for name in first baseline rate history repeat; do
    .venv/bin/python scripts/audit_kimi3_f08_experts.py \
      "$P/$mode/$name/kimi3_decode.json" --output-dir "$D/$mode/$name"
  done
done
.venv/bin/python evals/m2/audit_f08_experts.py outputs/m2f08/inventory/verified "$D"
```

## 6. F08-C

2026-12-24，显式 v7 两案各四个场景，零基层号 3、7、…、91 和 92。每层复核 query_format、cache_format、cache_read。72 个目标叶的原始支持状态均为 unsupported，MAC、FLOPs 和特殊操作计数仍为 unknown。以下结论用于后续接入评审，未改动产品。

### 6.1 同型转换与执行路径

限定固定 KIMI 3 单请求单步、单 rank、有效 slot、BF16 查询及缓存、NoPE、普通 Triton MLA，无 FP8、DSA、滑窗或多 token 展开。脚本校验 v7 原始摘要、固定配置、F06/F07 来源收据，复用 F03 的语义边和形状规则。证据路径相对固定 vLLM 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，K 指 `vllm/models/kimi_k3/nvidia/`，A 指 `vllm/v1/attention/`。

| 源码位置 | 条件与结果 |
| --- | --- |
| K 下 model.py 745–788、1050–1057，mla.py 500–516、702–726、753–811 | 512 维吸收查询与 64 维共享分量进入拼接。缓存含 512 维归一化 latent 和 64 维共享分量。固定配置不旋转。普通分支不传量化逆 scale，读取端沿用原缓存 |
| K 下 ops/fused_mla_key_concat_kv_cache.py 241–326 | 输出查询以 ql_nope 的 dtype 分配，调用普通插入算子。当前 KV 行按 slot 原位更新 |
| csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu 123–188、303–325、668–751、1329–1442 | 输入、查询输出和缓存类型约束相符。Q_FP8、KV_FP8 和 APPLY_ROPE 均为 false。两种行划分均进入 writeLatent576，copyChunk8 直接复制 uint4 位模式。每次复制 8 个 BF16 元素，无浮点转换、缩放或旋转 |
| A 下 backends/mla/triton_mla.py 286–379，ops/triton_decode_attention.py 337–449、798–849 | 查询 96 头、共享 KV 单头，进入 grouped 路径。按序列长度和页表取数据。BF16 分支跳过 FP8 缩放，K 转到查询同型。MLA 用已读 latent 的转置参与 PV，避免独立加载 V |

**48 个格式叶**在上述条件下各有 0 MAC、0 FLOPs 的独立格式转换工作，输入输出均按 BF16 解释。拼接仍有数据移动。每层 q_concat 已各读写 110592 B，qk 已读取查询 110592 B。kv_concat 已读 1152 B，cache_append 已读 INT64 slot 8 B，latent_kv_write 已写 1152 B。两个格式叶本身已知读写均为 0 B。以上结论仅适用于格式转换，不能据此消除相邻节点的费用。

**24 个 cache_read 叶**在有效载荷读取时无需额外浮点格式转换。页号取值后扩展为 INT64，地址表达式涉及分页、步长和掩码。循环分段、实际执行的整数指令数及物理重复加载未知。Triton 的源程序在有效分段中有 ks 和 vs 两条加载，调用方为两者传入同一份 layer._k_scale。BF16 路径不消费这两项进行反量化，不能从源码推断编译后读取次数或增加固定字节数。读总值保持 null，状态为 incomplete。不能把条件性的零浮点转换扩展到整个 cache_read 的操作计数。

### 6.2 已计读取对账

沿 [F06 第 10 节](M2_F06_INTEGRATION_SPEC.md) 的无拆块条件。N=S+1 含本步。H=ceil(N/5760) 为活跃页数，5760 为该条件下的块长。每层唯一读取小计为 1152N + 4H + 4 B，分别对应 N 行有效 KV、H 个 INT32 页号和一份 INT32 长度。同层前后状态共用一个 latent_kv.storage。写入、生产端元数据、QK/PV 算术各保留原有归属。读取小计不乘头数、程序组数或分段数。

| 场景 | S | 单层页数 | 单层已计 B | 24 层有效 KV B | 24 层页号 B | 24 层长度 B | 24 层已计 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 1 | 1160 | 27648 | 96 | 96 | 27840 |
| baseline、rate | 4096 | 1 | 4719752 | 113273856 | 96 | 96 | 113274048 |
| history | 8192 | 2 | 9438348 | 226520064 | 192 | 96 | 226520352 |

两种物化方案表内结果相同。目标速度从 20 调到 40 token/s 不影响单步元素数。这些字节均已计入原产品。没有新增流量或独立的全缓存副本。地址计算和其他访问继续列为未知。下一步 F08-D 复核 metadata.addressing 的生产端与消费端边界，保留本表的唯一归属。

### 6.3 复现与独立验证

正式产物在 `outputs/m2f08/mla/verified/`，每案每场景输出 mla.json 与 nodes.csv。前者保留来源、约束、未知项和节点记录，后者每个目标叶一行。product 字段来自原产品，conditional_conversion 仅反映对应浮点转换。独立检查从第 4 节台账核对摘要、输入输出、形状、存储、原状态、已计小计及两份文件的一致性。若重建 A 台账，请将下方 inventory/verified 换为对应目录。

```bash
set -e
P=outputs/m2f07/integration/attention/verified
D=outputs/m2f08/mla/replay
for mode in fused materialized; do
  for name in first baseline rate history repeat; do
    .venv/bin/python scripts/audit_kimi3_f08_mla.py \
      "$P/$mode/$name/kimi3_decode.json" --output-dir "$D/$mode/$name"
  done
done
.venv/bin/python evals/m2/audit_f08_mla.py outputs/m2f08/inventory/verified "$D"
```

8 组共 576 个目标叶复核通过。两案基准重复导出的两份文件均逐字节一致。在临时副本中同步为 JSON、CSV 增加 4 B 页号的负例被拒绝。14 项定向测试覆盖历史长度、跨页、漏计、重复读取和错误的完整状态等情况。

## 7. F08-D

2026-12-24，按原始 F07-I04 v7 的两种物化方案和四种场景，核对唯一的 `metadata.addressing` 叶及全部 93 条控制边。只分析一个真实请求、单步单 token、CP=1、非 FULL graph、无滑窗、无投机、无额外块、无拆块和有效槽位。S=0 仅作公式边界。沿用 [F06 生产和消费规则](M2_F06_INTEGRATION_SPEC.md) 及 [固定源码收据](../evals/m2/addressing_sources.json)。不修改产品。

### 7.1 从位置到状态索引

固定 vLLM 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。下文路径以 `vllm/v1/worker/gpu/` 为根。控制张量只表达依赖，不能通过其形状推算实际元数据字节。

1. `input_batch.py` 357–411 取已计算 token 数 S 和查询起止位置。单行位置为 S，有效长度为 N=S+1。IR 的 history、position、length 已表达常量、恒等和整数加法。length 已计一次特殊操作，addressing 不重复增加。
2. `model_runner.py` 1664–1685 调用 `block_table.py` 160–211、275–330，从请求持久表收集当前批次块表。无滑窗时按各组有效块数复制。即使没有新增页号，这次收集仍涉及读取和写入。
3. `block_table.py` 229–260、334–414 再从持久表取当前项。单设备真实行在启用映射时，组块长为 P，列号为 floor(S/P)，槽位为 block_table[列号] × P + S mod P。禁用映射时输出 PAD。每组写一个 INT64 值。不能把四组相同的位置视为四次独立的位置张量读取。
4. 69 条 KDA 控制边指向 convolution.window。卷积与递推分别消费同层批次块表第 0 列的 INT32 状态索引。24 条 MLA 控制边指向 cache_append，使用 INT64 槽位。MLA 的 cache_read 另读批次块表和序列长度。见 [F06 证据第 8 节](M2_F06_CACHE_STATE_SPEC.md) 和本规格第 6 节。控制边数与消费字段数不同。

### 7.2 已计动态字段

H=ceil((S+1)/5760)，R=3+H。3 个 KDA 组各占一块，1 个 MLA 组占 H 块。按调用内有效元素去重，跨调用保留各自的访问。每案 14 条生产记录、210 条消费记录。下表仅列元数据，剔除状态与 KV 载荷，所有字节都已有产品归属。

| 调用 | 读 B/步 | 写 B/步 | 归属 |
| --- | ---: | ---: | --- |
| prepare_pos_seq_lens | 8+8+4 | 8+4 | addressing |
| gather_block_tables | 8+16+4R | 4R | addressing |
| compute_slot_mappings | 8+8+8+16 | 32 | addressing |
| KDA 卷积和递推 | 69×2×4 | 0 | 每层 window、state_float 的原有读取分别扣除 221184、6291456 B 状态 |
| MLA 插入 | 24×8 | 0 | cache_append |
| MLA 解码 | 24×(4H+4) | 0 | cache_read 已知小计剔除每层 1152N B 有效 KV |

| 历史 S | H | addressing 读 / 写 B | 消费端读 B | 合计已知读 / 写 B |
| ---: | ---: | ---: | ---: | ---: |
| 0、4096 | 1 | 100 / 60 | 936 | 1036 / 60 |
| 8192 | 2 | 104 / 64 | 1032 | 1136 / 64 |

S 从 5759 增至 5760 时，收集块表多读写各 4 B，24 层多读页号共 96 B。目标速度变化不改变每步字段量。F08-C 中的页号和长度与此处逐层匹配，不能将两张表相加。

### 7.3 暂存、填充与静态描述符

下表表示源码级数据范围。缺少调度记录、请求和缓冲上限、前一步批次情况与最终编译行为时，无法确定实际传输。每项均在 JSON 的 excluded 中单列，actual_transfer_bytes 为 null。表内共享或跨阶段的数据范围不能累计为新增流量。

| 范围 | 条件表达式，单位 B | 固定源码与含义 |
| --- | --- | --- |
| 持久页号更新 | 4D | model_runner.py 1321–1352、1849 和 block_table.py 125–158。D 为本次调度实际暂存的 INT32 页号数。新请求可覆盖，续批按增量追加，不能用 R 代替 D |
| 多组暂存 | 16W+4D | buffer_utils.py 217–238、301–368。W 为非空写段数，每段含组号、请求索引、起点、累计长度四个 INT32，另含页号内容。没有写段时提前返回 |
| num_blocks 暂存 | 16M | block_table.py 72–78、146–158 和 buffer_utils.py 123–136、146–165。调用 apply 时四组按最大请求行数 M 刷新计数数组。UVA 主机拷贝与设备侧有效行读取分开 |
| 查询边界 | 4(M+1) | model_runner.py 1530–1540。填充后的完整 INT32 前缀数组，与调用内读取的两个边界分开 |
| 请求映射 | 未知 | model_runner.py 1473–1479。目标 INT64 类型不能独立证明主机传输字节 |
| 序列长度尾部 | 4(L−1) | input_batch.py 29–36、357–411。L 为 seq_lens 缓冲行数，额外程序清零未用部分 |
| 批次表清零 | 4(B−1)ΣC | block_table.py 178–212、293–303。共享输出路径中 B 取请求填充行数与前次脏行数的较大值，C 为各组行跨度，按单真实行计算 |
| 槽位 PAD | 32(T−1) | block_table.py 229–260、354–366。T 为槽位缓冲列数。每组从真实 token 末端填到缓冲尾，不由 S 推断 |
| 收集描述符 | 4×(8+8+8) | block_table.py 99–123、293–310。四组源和目标指针、行跨度的字段宽度 |
| 槽位描述符 | 4×(8+8+4+1) | block_table.py 99–123、368–375。四组指针、行跨度、块长和布尔开关。CP=1 不进入分片标志读取分支 |

本批保留 addressing 的 unsupported、读写 incomplete 以及算术和特殊操作未知。槽位公式不确定底层整数除法、取模、索引扩展、控制掩码及地址指令的实际执行数。F08-A 登记的 349 个未支持叶至此均有分批审计记录，产品支持状态未改变。下一步 F08-E 逐类复核独立计数样例及 Top-K 未知项，F08-F 再评审接入。

### 7.4 复现与验证

正式结果在 `outputs/m2f08/addressing/verified/`。每案生成 addressing.json 与 fields.csv。独立复核同时使用第 4 节和第 6 节生成的台账。重建时请将最后一条命令中的前两个目录替换为对应输出目录。

```bash
set -e
P=outputs/m2f07/integration/attention/verified
D=outputs/m2f08/addressing/replay
for mode in fused materialized; do
  for name in first baseline rate history repeat; do
    .venv/bin/python scripts/audit_kimi3_f08_addressing.py \
      "$P/$mode/$name/kimi3_decode.json" --output-dir "$D/$mode/$name"
  done
done
.venv/bin/python evals/m2/audit_f08_addressing.py \
  outputs/m2f08/inventory/verified outputs/m2f08/mla/verified "$D"
```

八组共 1792 条字段记录核验通过，两案重复基准逐字节一致。临时副本中将 4 B 从 num_blocks 转给 positions，同时保持生产端总量和 JSON/CSV 一致，独立复核仍拒绝了错误归属。

## 8. F08-E

2026-12-24，独立核对 v7 的 MAC、FLOPs 和特殊操作计数。每案 16195 个叶均关联到 [小尺寸样例](../evals/m2/f08_counts.csv)。复用 F08-A 的原始 Artifact 摘要和逐叶形状复算，单独生成 E 台账。第 3.3 节保留 A 当时的测试登记结果。未修改产品计数规则、原台账、报告或 UI。

### 8.1 计数样例与覆盖边界

50 行固定样例对应 44 种算子、45 个算子与规则组合。分隔符为竖线，shape 中 x 分隔各维，空格分隔不同输入。问号表示计数未知，0 表示该口径下的确定零。用 [test_f08_counts.py](../tests/test_f08_counts.py) 构造小图，将产品计数器的三项结果和规则名与样例逐项比较。[独立矩阵复核](../evals/m2/audit_f08_counts_matrix.py) 不导入产品计数模块，对收缩逐对匹配输入坐标，对归约按保留坐标分组，检查样例和实际叶节点之间的关联。

| 规则 | 样例数 | 关键核验 |
| --- | ---: | --- |
| CONTRACT | 6 | 普通投影、吸收与扩展、QK、PV、专家、状态矩阵向量。每个匹配项计 1 MAC、2 FLOPs，共享轴只枚举一次 |
| REDUCE | 3 | 末轴求和、倒数第二轴求和与均值。每组 n−1 次加法，均值另计一次除法。专家 combine 排除控制索引 |
| COMPARE | 4 | 最大值、单元素最大值、argmax、Top-K。单元素归约为 0 次比较，产品可省略零值特殊项 |
| ELEMENT、INTEGER | 10 | 广播、外积、单输入乘法及双输入乘法。整数 length 和浮点 epsilon 分别计特殊操作和 FLOPs |
| SPECIAL | 5 | exp、tanh、sigmoid、rsqrt、cast 按逻辑请求次数计，不折算指令数 |
| MOVE | 15 | 核对显式算术为零，读写与物化仍按原计划判定 |
| UNKNOWN | 7 | 专家格式三类、MLA 三类、寻址一类，仅核对未知传播 |

每案 15754 个叶关联已知算术样例，92 个 Top-K 保留未知比较计数并另列条件分析，349 个 unsupported 只验证未知传播。首槽 S=0 的 24 个 MLA softmax.max 关联 first，其他场景关联 max。两种物化方案的算术关联一致。每个样例至少在一个场景命中。固定样例不覆盖同一算子的所有输入组合。

`counts.json` 的 related_tests 指向 [模块数值测试](../tests/test_kimi3_expansion.py) 中的 SiTU、Norm、Softmax、AttnRes、KDA 卷积与递推、MLA、路由、选中专家，以及 [路由语义测试](../tests/test_routing_semantics.py) 的同分、非有限值和分层归并。模块数值测试用于核对逻辑语义，样例断言用于核对计数。测试函数索引仅表明关联关系，测试运行结果另行记录。

### 8.2 Top-K 的条件比较计数

限定 [F04-B](M2_F04_SEMANTICS_SPEC.md) 的 CUDA 融合单组路径，896 个 FP32 校正分数选 16 个专家。两案的 fused/materialized 指 MLA 门控物化，均使用同一路由条件。按 [固定收据](../evals/m2/routing_kernel_sources.json) 核查 vLLM 提交 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。条件模型只统计排序和取最大值的二元顺序比较等价次数。一次 32 路最大值用 31 次二元比较表示，包含网络填充位置。比较键包含分数与反向索引，有限同分时较小的原始索引优先。

- `csrc/moe/grouped_topk_kernels.cu` 867–869、936–954、984–1043、1195–1314。896/16 特化每个工作 warp 有 32 个 lane，每个 lane 保留 8 个输入。4 个工作 warp 共 1024 个位置，含 128 个无效填充。各选 16 项，归并 warp 再从 64 项中选 16 项。
- `csrc/moe/moeTopKFuncs.cuh` 38–77、130–140、180–213、222–225、301–359。8 元素双调排序有 1+2+3 轮，每轮 4 对。归并时每个 lane 只有 2 个元素，局部比较一次。5 个 warp 各执行 16 次取最大值。

| 选优部分 | 每层条件比较等价数 |
| --- | ---: |
| 工作 warp 局部排序 | 4 × 32 × 6 × 4 = 3072 |
| 归并 warp 局部排序 | 32 × 1 = 32 |
| 80 次 warp 最大值归约 | 5 × 16 × 31 = 2480 |
| 合计 | 5584 |

92 个叶合计 **513728 次条件顺序比较等价操作**。不含以下各项，也不按 FLOPs 计。

- 从第 2 轮起每个 lane 对旧最大值执行相等判断。源码级判定次数为 5 × 15 × 32 = 2400 次/层。未将这些判断、索引控制、有效性过滤和输出归一化合并到顺序比较。
- `moeTopKFuncs.cuh` 79–109 的 FP32 分数对应 64 位键。编译目标架构主版本低于 10 时使用 cg::reduce。主版本至少为 10 时，每次选择用高、低字两次 redux.sync.max.u32，另有高字相等判断。源码展开为每层 160 次 warp 级归约调用、2560 次 lane 级高字相等判断。与上表的逻辑归约属于同一工作，不叠加。
- `test_two_stage_selection` 用升序、降序、全同分、重复分值和末段高分五组有限校正分数模拟局部排序、逐轮选优和归并，与全局排序结果核对。该模型不估算编译器消除、实际硬件比较器、物理部署或 PyTorch 回退路径。

保留 topk_indices 的产品 MAC 和 FLOPs 为 0，special_operations 为未知，INT32 输出每层已计 64 B。建议 F08-F 先评审是否采用上述含填充的条件口径，并明确与其他特殊操作的汇总关系。不能直接将 5584 写入所有 Top-K。

### 8.3 复现与验收

正式产物为 `outputs/m2f08/counts/verified/<mode>/<case>/`。fixtures.csv 按叶关联样例与测试，selection.csv 列出 92 个分层选择案例，counts.json 保存场景摘要、原始小计、覆盖分布和来源。以下命令在仓库根目录执行，读取 F07-I04 原始数据和第 4 节的对应 A 台账。repeat 使用同案 baseline 的输入摘要和场景名。

```bash
set -e
.venv/bin/python -m pytest -q tests/test_f08_counts.py
P=outputs/m2f07/integration/attention/verified
A=outputs/m2f08/inventory/verified
D=outputs/m2f08/counts/replay
for mode in fused materialized; do
  for name in first baseline rate history repeat; do
    case_name=$name
    if [ "$name" = repeat ]; then case_name=baseline; fi
    .venv/bin/python evals/m2/audit_f08_counts.py \
      "$P/$mode/$name" "$A/$mode/$name" "$mode" "$case_name" --output-dir "$D/$mode/$name"
  done
done
.venv/bin/python evals/m2/audit_f08_counts_matrix.py "$D"
```

8 组共 129560 条叶记录复核通过。两案各自重复的三文件逐字节相同。内存负例将收缩表达式破坏、把 Top-K 未知值替换为 5584，审计分别拒绝。F08-F 仍需评审接入边界和未覆盖项，M2 仍开放。

## 9. F08-F 接入评审

[产品接入规格](M2_F08_INTEGRATION_SPEC.md) 列出 F08-D01～D05、八组 v7 对账基准和五批实施条件。五项已整组采纳。I01 只选择 v8 条件，I02 接入组缩放与解码请求，I03 接入 MLA 同型透传，[I04](M2_F08_INTEGRATION_SPEC.md#10-i04-top-k-与整图覆盖) 已接入 Top-K 条件比较并生成独立 v8 整图台账。A～E 的产品现状及固定摘要保持原样。
