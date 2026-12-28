# M2-F09-C · KIMI 3 Decode 的 MoE 合并出口审阅

2026-12-25。**建议在新配置中补齐 92 个合并结果的 BF16 存储类型、二维存储形状和单份有效载荷，沿用现有读写计费。** 用户已采纳第 4 节全部建议，显式 v10 接入见第 6 节。现有 v9 数据、HTML 和人工审阅状态不变。

## 1. 每个出口存什么

第 0 层为 dense。第 1～92 层各有一个 `ffn.merge`，把路由专家升维投影和共享专家下投影的结果相加。以单请求单步 Decode 为例，两份输入各含 7168 个 BF16 元素。普通 eager 加法产生一份独立结果，返回时的切片和 view 共用它。

| 项目 | 单层结论 | 含义 |
|---|---:|---|
| 逻辑形状 | [1, 1, 7168] | 保留批次、当前 token 和隐藏维 |
| 条件存储形状 | [1, 7168] | 将有效 token 展平，宽度不变 |
| 合并输出有效载荷 | 14,336 B | 7168 × 2 B，只计一份激活 |
| 两输入和输出同时存在 | 43,008 B | 局部三行数据，不含其他存活对象和分配器开销 |
| 数学计算 | 7,168 FLOPs，0 MAC | 逐元素加，内部计算和累加类型仍未核定 |
| 已有逻辑读 / 写小计 | 28,672 / 14,336 B | 两份输入各读一次，结果写一次 |
| 后继读取 delta | 14,336 B | 已包含在下一次 AttnRes 的读小计中 |

每步 92 个合并节点合计已计读 2,637,824 B、写 1,318,912 B。新证据带来的**增量读写为 0 B**。这些数值不能推导实测 HBM 访问量。激活不计入常驻容量，不能把所有层的输出相加作为全图临时峰值。

## 2. 条件与来源

固定 KIMI 3 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`，vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`，PyTorch 2.14.0 `2b3ec34829036a65cd9d1398ea72a0167dc37470`。以下为源码静态推导，未在 GPU 上执行。

1. 显式 v9 的两种 MLA 门控配置均继承 F01 的 `k3_f01_eager_marlin_v1` 条件。要求普通 BF16 loader、CUDA SM100、eager、单分片、无 EP/SP、无 autocast 或额外覆盖、非 MegaMoE、Marlin W4A16 与 NoDPEP Standard 正常 finalize。其余前提沿用 F01 第四批及 `conv_proof.verify_producers`。逐层核对 13 个生产位置，合并前两路均为 BF16。F01 历史表仍为未选案例，未从消费者指针反推生产精度。
2. vLLM 的 `vllm/models/kimi_k3/nvidia/model.py` 第 652～688 行给出 token 展平、共享分支输入和返回 view。同目录 `latent_moe_runner.py` 第 170～186、300～315 行的融合路径要求 TP 大于 1，本例走父类。排除融合路径的原地 add_ 和 MegaMoE 的 addmm_。
3. `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` 第 490～525、551～595、780～812 行显示普通路径使用 `shared_output + fused_output`。本例无额外归约或零专家修正，返回宽度由共享输入确定，切片保留完整 7168 列。
4. PyTorch 的 `aten/src/ATen/native/native_functions.yaml` 第 542～570、5520、8183 行区分函数式 add、原地 add_ 和别名视图。`native/BinaryOps.cpp` 第 151～156 行及 `TensorIterator.cpp` 第 400～480、570～596、947～971、1325～1372 行说明同设备同类型的两个 BF16 非标量输入沿用共同类型创建输出。`native/TensorShape.cpp` 的 slice 和 view 实现保持存储别名。该证据只约束输出存储，不证明加法内部精度，也不适用于编译融合、延迟 finalize 或其他后端。

## 3. 跨层与独立对账

语义路径保留 `ffn.merge → residual.add → 下一次 AttnRes.sources`。运行时对 delta 的读取由该 AttnRes 的 `cast_back` 统一归属。第 1～91 层连接下一层 pre_attention，第 92 层连接 final_attnres。不得在 residual.add 再记一遍，也不把它的未知访问写成零。

对第 i 个 MoE 层，行宽 R = 14336 B，后继已计的读小计为 (ceil((i+1)/12) + 2) × R，写小计通常为 2R。i 取 11、23、35、47、59、71、83 时保存块，写为 3R。最终一次读 143360 B、写 28672 B。F07 四组历史 MoE 与 AttnRes 台账逐对验证这 368 组关系。每对沿用相同的历史输入，仅比较约定不变的节点、归属和费用，未将历史 Artifact 当作 v9。

v9 两案各跑 S=0、4096、5758～5761、8192 的 20 token/s，以及 S=4096 的 40 token/s。16 × 92 个出口的图边、storage 唯一性、现有未知字段与计费一致，故共同导出一张 92 行表。两次生成逐字节一致。额外注入重复写、遗漏 delta、错误存储 ID 和末层错接，独立对账均拒绝。

## 4. 已采纳的产品接入决策

| 决策 | 建议 |
|---|---|
| F09-C-D01 | 使用显式 v10 两案和新公式版本，继承 v9 条件，核验固定源码、13 个生产位置、分支和图边。条件不符拒绝套用，旧版不迁移。 |
| F09-C-D02 | 只对 92 个 `ffn.merge.out` 补 BF16 和存储形状 [1, 7168]，保留逻辑三维形状。独立标注条件来源，计算与累加类型保持未知。 |
| F09-C-D03 | 在现有 activation storage 上记录单份有效容量 14336 B，切片和 view 不另建副本。两路投影字段单独核验，不扩为分配器容量或全图峰值。 |
| F09-C-D04 | 保持已有 MAC、FLOPs、特殊操作、常驻和访问指标及完整性状态。逐层检查消费归属，保留 partial、not_verified 及全图峰值未知。 |
| F09-C-D05 | 接入后核对两案 16 组全字段差异、13 组旧版兼容、重复生成、JSON 往返及离线报告。新报告单独图审，不继承旧版签核。 |

## 5. 复核入口

在 Model2Hardware 仓库根目录执行。需要 F01 第四批 chain.json、F07 的 moe 和 attnres 两份四场景台账及 F09-B 第 6 节的 v9 原始输入。输出须使用新目录。

```bash
set -e
D=outputs/m2f09/merge
.venv/bin/python evals/m2/audit_f09_merge.py --output-dir "$D/check"
.venv/bin/python evals/m2/audit_f09_merge_matrix.py "$D/check"
.venv/bin/python -m pytest -q tests/test_f09_merge.py tests/test_source_bundle.py
```

固定输入摘要见 `evals/m2/f09c_v9_inputs.json`，PyTorch 四份源码与同版本 LICENSE 见 `evals/m2/torch_merge_sources.json`。正式结果在 `outputs/m2f09/merge/verified/`。

| 文件 | SHA-256 |
|---|---|
| merge.json | `7de42cf05df5f8214f1c4183f18490d82314ee554d5e0c5fe8c4e51fa8067203` |
| layers.csv | `cc5e294b379bfb97bb0b6e75991e788ad2a5651120c0672d6b97cc10558542bb` |

## 6. v10 产品接入与验收

2026-12-25。显式配置 `kimi3_runtime_merge_fused.json` 和 `kimi3_runtime_merge_materialized.json` 分别继承相同门控模式的 v9。新增 `merge_storage_case=k3_eager_bf16_merge_v1`，公式版本 `m2-resource-22-merge-storage`。沿用现有 CLI 和 Artifact 草案。

### 6.1 产品行为

- 场景核对固定配置摘要、PyTorch 收据和 vLLM 实现。构图时由 F01 逐层检查 13 个生产位置。缺来源、条件不符或类型链断开时拒绝生成该配置的分析。
- 在 v9 计费完成后，`merge_storage.py` 检查合并两端、prefix 普通更新与块重置、唯一 storage、投影写入和后继 delta 归属。92 层全部通过才写入条件存储字段。未使用历史 outputs 作为产品输入。
- `F-C-MERGE-1` 按每行 7168 个 BF16 元素记录 14336 B 有效载荷。Tensor 逻辑形状保持三维，stored_shape 为 [1, 7168]。不再沿用原来的通用物理格式待核验说明。compute_dtype、accumulation_dtype 仍为空，两路投影维持原状。
- 保持 `partial/not_verified`。驻留容量、逻辑访问、计算和特殊操作的计费与状态不变。v10 不提供完整临时峰值或设备实测数据。

### 6.2 复现

在项目根目录使用新输出目录。materialized 案只需替换配置文件和输出路径。

```bash
set -e
D=outputs/m2f09/example-merge
.venv/bin/python -m model2hardware build-kimi3 \
  --runtime-profile evals/m2/kimi3_runtime_merge_fused.json \
  --history-tokens 4096 --target-tokens-per-second 20 \
  --output "$D/kimi3_decode.json" --nodes-csv "$D/kimi3_decode.nodes.csv"
.venv/bin/python scripts/export_m3.py "$D/kimi3_decode.json" --output-dir "$D/report"
.venv/bin/python -m pytest -q tests/test_f09_merge.py tests/test_f09_merge_product.py
```

完整验收需要第 5 节的独立记录和既有 v9 矩阵。按 F09-B 第 6.2 节生成两案，将目录 v9 换成 v10，配置名 address 换成 merge。兼容目录在原 11 组上再加入 v9_fused 和 v9_materialized，使用 address 两案。每案 baseline 重复构建到 repeat，另用 validate 往返至 roundtrip.json。

```bash
set -e
D=outputs/m2f09
mkdir -p "$D/v10/audit"
for mode in fused materialized; do
  for name in baseline first history rate s5758 s5759 s5760 s5761; do
    .venv/bin/python evals/m2/audit_f09_merge_product.py "$D" "$mode" "$name" \
      > "$D/v10/audit/$mode-$name.json"
  done
done
```

离线导出与双浏览器核验沿用 F09-B 第 6.2 节，输入改为 v10，输出根目录改为 merge/acceptance。两案分别保存 baseline、history、rate、repeat 和 browser 子目录。最后运行以下命令。

```bash
.venv/bin/python evals/m2/audit_f09_delivery.py outputs/m2f09 --version v10 \
  > outputs/m2f09/merge/acceptance/acceptance.json
```

<a id="63-人工审阅"></a>

### 6.3 人工审阅（已通过）

2026-12-25，用户确认本节指定的融合基准报告通过人工审阅（SHA-256 前缀 `6e7bc47f`）。以下保留原核验范围。

请仅审阅 `outputs/m2f09/merge/acceptance/fused/baseline/report.html`，SHA-256 为 `6e7bc47f6cae49088a67666e3ab9954af5bd716793c880596e94ed4399937e72`。场景为 S=4096、20 token/s。可从第 1、11、92 层分别查看普通路径、跨块保存和最终消费。

1. 在记录检索中选择 tensor，输入 `kimi3.decode.baseline.decode.layer.092.ffn.merge.out`。查看逻辑与存储形状、BF16 和条件依据，计算与累加类型仍未知。
2. 查看同名加 `.storage` 的存储记录，确认 14336 B、F-C-MERGE-1 和有效载荷说明。
3. 回到 merge 节点，确认逻辑读写小计 28672 / 14336 B、常驻 0 B。final_attnres.cast_back 读写小计 143360 / 28672 B。留意未知字段和小计的区分。

浏览器技术核验不能代替人工审阅。v9 的报告独立保留，未刷新 previews。

### 6.4 技术核验结果

两案 16 组均对账通过。每组 18392 个节点、16195 个算子叶，unsupported 为 0。以 v9 和第 5 节的固定台账重建预期，核对 1472 个合并出口及全部 1574704 行指标。CSV 只更新分析计划和根节点来源。默认至 v9 共 13 组场景、Artifact 和 CSV 字节兼容。两案基准重复构建、validate 往返和重复导出一致。

融合基准 analysis.json 的 SHA-256 为 `d143fbb741ed31157a1347863a22877d9772109f22ddc1983c501d474eea3edf`，nodes.csv 为 `8d268b02912269f9c064207b1289f818e2d9b1bb819fcf35a3425b8be8431b9a`。两案共六份离线报告通过 Chromium 和 Firefox 数据下载与离线检查。每个基准每种浏览器检查 94 个详情样例，含新增的三对 Tensor 与 storage 记录。

下一步按 F09-A 第 5 节归并收缩算子精度缺口，优先核对合并前两路投影。存储、计算和累加分别取证。
