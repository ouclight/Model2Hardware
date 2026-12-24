# M2-F06-D · 混合缓存、状态与寻址产品接入规格

2026-12-23 · **用户已整组采纳 F06-D01～D05。I04 已接入 MLA 页号和序列长度读取，见第 10 节。第 7～9 节保留 I01～I03 历史基准。I05 离线技术核验通过，基准报告人工审阅通过，见第 11 节**。固定 KIMI 3 文本单请求、单步 Decode。依据为主仓库 `docs/M2_F06_CACHE_STATE_SPEC.md` 第 1～8 节和 `docs/M2_F05_INTEGRATION_SPEC.md` 第 10～11 节。本文可独立审阅。数值均为条件推导，未进行 Profiling。

## 1. 已采纳决策

| 编号 | 实施方案 | 影响和理由 |
| --- | --- | --- |
| F06-D01 | 仅通过现有 `--runtime-profile` 显式选择 v6，固定普通等页混合管理和单行寻址条件 | 保留默认和全部旧计划。无须用户输入设备预算或猜测部署页长 |
| F06-D02 | 162 份有效状态保持原归属，新增三项块内余量，统一归属 Decode 阶段 | 层级仍可查有效数据。阶段和根按请求实际占用的整块口径汇总，避免虚构空位对应的层或算子 |
| F06-D03 | 整池共用的 null 块仅在容量说明中列一次，不摊入请求。完整池容量与复制总量保留未知 | 允许核对容纳请求的必要块数，避免按请求重复分摊池级保留 |
| F06-D04 | 寻址生产端归现有元数据叶，MLA 页号和长度归各层读取叶，逐项核销已有索引读 | 基准仅补 292 B 读、60 B 写。保留未覆盖字段和原支持状态 |
| F06-D05 | 按配置、容量、生产端、消费端、离线验收五批交付 | 每批有独立差分和回退点。v6 报告单独人工审阅 |

## 2. 显式配置与证据

- I01 已新增 `evals/m2/kimi3_runtime_hybrid.json` 和 `evals/m2/kimi3_hybrid_conditions.json`。profile ID 为 `kimi3.decode.unsharded.kda_conv_mla_semantics_weights_hybrid.v6`，plan 为 `kimi3.decode.vllm_0_34_0.latent_mla.kda_conv_mla_semantics_weights_hybrid_v6`。复用 scenario、build-kimi3、validate 和离线导出，保持 Artifact schema、CSV 列、256 MiB 限制与 UI。
- 固定模型 `c7945ea0e737dcaddd22c68ddb7639b1407c081c`、vLLM v0.34.0 `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。按下表核验 SHA-256，递归验证 v5 条件链、快照与各收据中的实际文件。报告保留 profile、条件摘要、来源、规则版本及限定条件。

| evals/m2 文件 | SHA-256 |
| --- | --- |
| kimi3_runtime_weights.json | `37091518a7be956bb925aeb111bfdf0cf9b93fe296d60d51c7bf45482a5223e1` |
| hybrid_pool_sources.json | `b97bc74c2e2f0614e1897c452dc5e65f95adb9719abf8432d2acaf24570633c7` |
| addressing_sources.json | `35e41f56a9d0ef114e55942a4b1f487be12564292dfa9877f5fd2a0e40de1102` |

- 保持 v5 基础状态的 `active_request_payload_only` 口径。v6 条件单独声明 `request_block_overhead`，限定第 3 节三项。部署字段 `cache_block_size`、`state_pool_slots` 继续为 null。不得改写历史审计的 selected=false。
- 继承 v5 的单设备、普通 eager、SM100、Triton KDA、TRITON_MLA、Marlin W4A16、NoDPEP Standard、普通冷加载与 greedy 条件。限定 V1 GPU runner 单行纯 Decode，无投机、前瞻、前缀共享、滑窗、外部迁移、额外缓存或 FULL 图暂存。KDA 为 none，普通等页分组，无额外步长填充，MLA 管理块在本条件下无内核拆分。S=0 仅作强制纯 Decode 的公式边界，真实首段可能进入 Prefill。
- 产品从已核验快照、IR、条件及旧计费计划推导。不得读取 outputs、运行独立审计、执行上游代码、探测设备或递归生成旧 Artifact。拒绝来源漂移、类型错误、缺项、条件冲突、重复归属和旧计划不符，失败不落部分报告。

## 3. 请求容量和池级说明

令 S 为历史长度，N=S+1。以更新后状态计量。核对 324 个状态引用对应 162 个唯一存储，卷积与递推各 69 份，共 449372160 B。24 层 MLA 共 27648×N B。保持原别名、容量和状态写回。权重常驻小计 1559965580416 B 不变。

平台调整前块长限 16 至 128 的 16 正倍数，状态对齐限 1 或 16 B。16 种组合均须导出单层 KDA 内容 K=6512640 B，MLA 管理块长 P=128×ceil(K/(128×1152))=5760，统一层页 U=1152×P=6635520 B。KDA 层按同类顺序每隔三层取一层分成三组，每组 23 层。MLA 一组 24 层。每块 C=24×U=159252480 B。令 H=ceil(N/P)，请求占 R=3+H 块。P 只适用于本条件。

用现有 resident_extras 在 Decode 阶段直接登记三个互斥的 persistent_state 存储，附范围说明，父级按 ID 并集去重。不增加算子、tensor 或访问。三项分别为

| 拟用 ID 后缀 | 字节数 | 含义 |
| --- | ---: | --- |
| hybrid.kda_padding | 69×(U−K)=8478720 | 已用 KDA 层页内填充 |
| hybrid.unused_layers | 3×U=19906560 | 三个 KDA 组各空一个层位 |
| hybrid.mla_tail | 27648×(H×P−N) | MLA 尾页空位，恰好满页时为已知零 |

必须满足有效状态加三项余量等于 R×C。层小计不含阶段直属余量。不得再加整块、F06-A 候选页尾或未使用位的逻辑读写。

池内 ID 0 保留一块 C，容纳请求至少需 R+1 块。基准为 5 块共 796262400 B，其中请求占 637009920 B。若整池共 T 块，容量为 T×C，已含保留块。仅在阶段容量说明列出条件和下界，不新增池级计费存储。预算、部署最大长度、T、空闲块和整池实值均未知。保留原位更新读写。align 前后复制、部分命中写时复制、Prefill 聚集与散写在限定路径下各为零，完整搬运量仍未知。

## 4. 每步有效行动态字段

按调用和字段核对 14 个生产项、210 个消费项。使用现有叶访问计划和父级汇总，不直接修改根指标。表中单位为 B/步。

| 归属 | 新增读 | 新增写 | 核验 |
| --- | ---: | ---: | --- |
| metadata.addressing 的位置与长度 | 20 | 12 | 单有效行 |
| 同叶的批次块表收集 | 8+16+4R | 4R | 四组有效块号各 4 B，持久表增量更新另留未知 |
| 同叶的 slot 生成 | 40 | 32 | 四组各写一个 INT64 |
| 24 个 MLA cache_read | 24×(4H+4) | 0 | 每次调用读 H 个 INT32 页号及一份 INT32 长度，不乘头数和分段数 |
| KDA 卷积、递推及 MLA cache_append | 0 | 0 | 已有 69×2×4+24×8=744 B 读，逐叶核验并保留 |

生产叶保留 unsupported，逻辑读写由未知补为 incomplete 小计 84+4R 和 44+4R。每个 MLA 读取叶保留 N×1152 B 有效读取，读小计更新为 N×1152+4H+4，写不变。更新原因，说明表更新、填充、静态描述符、暂存及其他访问的缺口。未覆盖写入不得置零。不得推断物理 HBM 流量或实测时延。

## 5. 预期验收值

从 v5 四场景根 CSV 和 F06-A～C 独立结果推导。以下为 I04 目标，容量单位 B，读写单位 B/步，速度单位 token/s。根三项均为 incomplete 的 known_subtotal，完整值保持 null。

| 场景 | S | 速度 | 有效状态 | 驻留增量 | 根驻留小计 | 新增读 | 新增写 | 根读小计 | 根写小计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 20 | 449399808 | 187610112 | 1560602590336 | 292 | 60 | 137462201108 | 464532292 |
| baseline | 4096 | 20 | 562646016 | 74363904 | 1560602590336 | 292 | 60 | 137575447316 | 464532292 |
| rate | 4096 | 40 | 562646016 | 74363904 | 1560602590336 | 292 | 60 | 137575447316 | 464532292 |
| history | 8192 | 20 | 675892224 | 120370176 | 1560761842816 | 392 | 64 | 137688693624 | 464532296 |

另测 S=5758、5759、5760、5761。S=5759 尾页为零，下一步跨页时请求增加一块，新增元数据读写相对前一步增加 100 / 4 B。速度变化不得改变每步字节数。

## 6. 分批退出条件

| 批次 | 规则版本 | 退出条件 |
| --- | --- | --- |
| I01 配置 | m2-resource-11-weight-reads | 只验证新条件与证据，沿用 v5 数值并标明未计余量和新增寻址。验证新旧计划隔离、拒绝错误输入和往返 |
| I02 容量 | m2-resource-12-hybrid-capacity | 核对每层别名、分组、三项差额和 null 边界。存储数从 17680 到 17683，读写不变 |
| I03 生产端 | m2-resource-13-addressing-producer | 仅生产叶及祖先读写变化。基准增加 100 / 60 B，history 增加 104 / 64 B |
| I04 消费端 | m2-resource-14-addressing-consumer | 独立核对 224 项、744 B 已计读、24 个读取叶和第 5 节。拒绝重复或遗漏、宽度错误、旧读被替换两次 |
| I05 交付 | 沿用 I04 | 四场景 JSON/CSV 独立对账与重复基准，baseline、rate、history 离线导出及 Chromium、Firefox 回归。基准 HTML 单独按 SHA-256 人工审阅 |

每批使用 `outputs/m2f06/integration/` 下的新子目录。保持 18392 节点、18954 个 tensor、349 个 unsupported、原算术计数、空运行时绑定和 partial/not_verified。回归默认、C5、v2～v5 原始 JSON/CSV 字节，验证 v6 下载与对应源数据一致。拒绝变异别名、组数、页长条件、来源或重复计费。只回退到原显式计划或对应批次代码，不允许失败时静默降级。

v5 的 d028e685 报告签核仅限原文件。不更新 previews，不沿用人工签核。F06 在显式 v6 范围内关闭。Q03 和 M2 仍开放。

## 7. I01 配置与兼容层

显式 v6 复用 v5 的权重、算子和状态计划。场景及根节点附加 F06 条件证据，保留来源收据摘要和未计费说明。沿用 `m2-resource-11-weight-reads`。第 5 节的增量仅用于后续验收，I01 的基准根驻留、逻辑读、逻辑写已知小计仍为 1560528226432 B、137575447024 B/步、464532232 B/步。三项完整值均为 null。

| v6 新增条件 | 固定值 |
| --- | --- |
| hybrid_pool_case | k3_equal_pages_single_rank_v1 |
| request_block_overhead | kda_padding_unused_layers_mla_tail |
| addressing_case | v1_gpu_single_row_pure_decode_v1 |

`runtime_profile.py` 对设置精确校验类型、值及完整集合，并核对原始字节摘要。`scenarios.py` 先执行 v5 及之前的校验，再由 `hybrid_conditions.py` 校验 v5 配置、v6 条件与新增来源。两份收据共 21 和 16 条记录，按固定提交逐文件核验长度和摘要。不加载上游实现。新证据不更改 18392 个节点、18954 个 tensor、17680 个 storage 和 349 个 unsupported 的归属。

### 7.1 复现与核对

正式结果位于 `outputs/m2f06/integration/configuration/verified/`。以下命令使用独立目录，在本批代码执行。需要预先恢复固定来源和 F05-I04 的四场景数据。旧产物仅供独立比对，产品构建不依赖它们。

```bash
set -e
D=outputs/m2f06/integration/configuration/replay
P=outputs/m2f05/integration/weight_reads/verified
mkdir -p "$D"
for name in first baseline rate history repeat; do
  s=4096
  speed=20
  case "$name" in
    first) s=0 ;;
    rate) speed=40 ;;
    history) s=8192 ;;
  esac
  mkdir "$D/$name"
  args=(--runtime-profile evals/m2/kimi3_runtime_hybrid.json
        --history-tokens "$s" --target-tokens-per-second "$speed")
  .venv/bin/python -m model2hardware scenario "${args[@]}" --output "$D/scenario-$name.json"
  .venv/bin/python -m model2hardware build-kimi3 "${args[@]}" \
    --output "$D/$name/kimi3_decode.json" --nodes-csv "$D/$name/kimi3_decode.nodes.csv"
  if [ "$name" != repeat ]; then
    .venv/bin/python evals/m2/audit_f06_configuration.py "$P/$name" "$D/$name"
  fi
done
.venv/bin/python -m model2hardware validate "$D/baseline/kimi3_decode.json" --output "$D/roundtrip.json"
cmp "$D/roundtrip.json" "$D/baseline/kimi3_decode.json"
diff -qr "$D/baseline" "$D/repeat"
```

### 7.2 验证结果

独立脚本从 v5 只变换计划、配置身份和条件证据，逐字段对照 v6 Artifact、独立场景及逐行 CSV。first 为 98446 行，其余三组各 98470 行。重复基准与 validate 往返字节一致。默认、C5、v2、v3、v4 基准对照 F05-I01 的 compatibility 目录，v5 对照 F05-I04 的 verified/baseline 目录，六组 JSON 和 CSV 均逐字节一致。未新增 HTML 或人工签核。

| 文件 | SHA-256 |
| --- | --- |
| kimi3_runtime_hybrid.json | `ffacfa590a3ee04e9abc287bc5fb6c1df9c48260c637a61e4d3408d6d20cc074` |
| kimi3_hybrid_conditions.json | `b4b433369016c0d2d50d90ab11d95a567a3620f9942e80223664059c30b7e451` |
| scenario-baseline.json | `a9cf8b4cd63efe60643549244caede8d4c89a1946ca301dcf1efe0c39154cf29` |
| baseline/kimi3_decode.json | `7f932187c3ee5e1db6554f0e45c5677c510ed26cbb959280b88cda44d93c7e1e` |
| baseline/kimi3_decode.nodes.csv | `fc9acd5923e46401ef174bdb8059987afaef727c609d747bff2b488c16a8b1f0` |

## 8. I02 请求块余量

显式 v6 使用 `m2-resource-12-hybrid-capacity`。在 KDA、MLA 有效状态和 v5 权重绑定后，`hybrid_layout.py` 复核 93 层分组、162 份有效存储及 324 个别名引用。与独立核验共用纯计算和校验函数，不调用审计入口。`hybrid_capacity.py` 校验请求整块恒等式及归属冲突，再向 Decode 阶段登记三个独立存储。总数从 17680 增至 17683。MLA 层说明明确尾页余量归阶段。池内 ID 0 的一块保留仅在阶段驻留说明给出。

### 8.1 实际对账

所有容量以 B 计。每组 KDA 层内填充为 8478720，组内空位为 19906560。根和阶段驻留小计相同，均包括 1559965580416 的权重。完整值仍为 null。

| 场景 | MLA 尾页 | 余量合计 | 请求整块 | 根驻留小计 |
| --- | ---: | ---: | ---: | ---: |
| first | 159224832 | 187610112 | 637009920 | 1560602590336 |
| baseline、rate | 45978624 | 74363904 | 637009920 | 1560602590336 |
| history | 91984896 | 120370176 | 796262400 | 1560761842816 |
| S=5758 | 27648 | 28412928 | 637009920 | 1560602590336 |
| S=5759 | 0 | 28385280 | 637009920 | 1560602590336 |
| S=5760 | 159224832 | 187610112 | 796262400 | 1560761842816 |
| S=5761 | 159197184 | 187582464 | 796262400 | 1560761842816 |

四组常规场景分别与 I01 对照完整 JSON 和逐行 CSV。只有根与阶段的驻留数值变化，算术和逻辑读写未变。基准根逻辑读写仍为 137575447024 / 464532232 B/步。第 5 节读写目标待 I03、I04。另四个边界场景核对实际 JSON 的唯一容量、引用、阶段说明与跨页结果。重复基准、validate 往返及默认、C5、v2～v5 六组旧 JSON/CSV 字节一致。未新增 HTML 或人工签核。

### 8.2 复现

正式结果在 `outputs/m2f06/integration/capacity/verified/`。标准库核验脚本接受第 7 节 I01 的输出。若无 I01 历史产物，可用下列命令直接从 v5 对照，按 I01 的独立规则推导预期配置及证据。只需四组 v5 对照文件。若已有第 7 节所用 F05-I04 产物，可沿用该目录并跳过 v5 构建。

```bash
set -e
D=outputs/m2f06/integration/capacity/replay
P="$D/v5"
for name in first baseline rate history repeat s5758 s5759 s5760 s5761; do
  s=4096
  speed=20
  case "$name" in
    first) s=0 ;;
    rate) speed=40 ;;
    history) s=8192 ;;
    s*) s=${name#s} ;;
  esac
  mkdir -p "$D/$name"
  args=(--history-tokens "$s" --target-tokens-per-second "$speed")
  case "$name" in
    first|baseline|rate|history)
      mkdir -p "$P/$name"
      .venv/bin/python -m model2hardware build-kimi3 "${args[@]}" \
        --runtime-profile evals/m2/kimi3_runtime_weights.json \
        --output "$P/$name/kimi3_decode.json" --nodes-csv "$P/$name/kimi3_decode.nodes.csv" ;;
  esac
  args+=(--runtime-profile evals/m2/kimi3_runtime_hybrid.json)
  .venv/bin/python -m model2hardware scenario "${args[@]}" --output "$D/scenario-$name.json"
  .venv/bin/python -m model2hardware build-kimi3 "${args[@]}" \
    --output "$D/$name/kimi3_decode.json" --nodes-csv "$D/$name/kimi3_decode.nodes.csv"
done
.venv/bin/python evals/m2/audit_f06_capacity.py --from-v5 "$P" "$D"
.venv/bin/python -m model2hardware validate "$D/baseline/kimi3_decode.json" --output "$D/roundtrip.json"
cmp "$D/roundtrip.json" "$D/baseline/kimi3_decode.json"
diff -qr "$D/baseline" "$D/repeat"
```

| 基准文件 | SHA-256 |
| --- | --- |
| scenario-baseline.json | `37ffdfb7d87aab8c6039770dc8334b7a799cef7985e8dcbc5a0d7749b8f22b79` |
| baseline/kimi3_decode.json | `cf2977e251236a587dd31be7d6e1de871fff8734e83b5c59417eea0bbd00e612` |
| baseline/kimi3_decode.nodes.csv | `5701339e5504af27d2cf76cce6e048521b10a004f2595bb071144e36decb15d4` |

## 9. I03 有效行寻址生产端

显式 v6 使用 `m2-resource-13-addressing-producer`。复用 I02 验证后的单请求四组布局。请求块数 R=4+floor(S/5760)，排除池级保留块。`addressing_producer.py` 与 F06-C 共享生产字段定义，在生成计划时校验位置和长度输入、唯一输出、93 个下游控制依赖及既有访问计划冲突。只在 `decode.metadata.addressing` 登记一对逻辑读写小计，沿 metadata、Decode 和根节点各汇总一次。

有效行的 10 个读字段和 4 个写字段按第 4 节计量，按调用和字段附在指标证据中。该叶的支持状态保留 unsupported，未覆盖持久表更新、填充、静态描述符、暂存等开销。读写均从 unknown 变为 incomplete，完整值仍为 null。MAC、FLOP 和特殊操作的未知原因随节点说明更新，数值及状态保持未知。算术、驻留、存储引用和其他叶读写数值保持 I02 结果。

### 9.1 场景对账

下表单位为 B/步。新增读写等于生产叶已知小计。每多一页只在收集块表时多读写一个 INT32 页号，各增加 4 B。

| 场景 | S | 请求块 | 新增读 | 新增写 | 根读小计 | 根写小计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 4 | 100 | 60 | 137462200916 | 464532292 |
| baseline、rate | 4096 | 4 | 100 | 60 | 137575447124 | 464532292 |
| history | 8192 | 5 | 104 | 64 | 137688693336 | 464532296 |
| s5758 | 5758 | 4 | 100 | 60 | 137621398100 | 464532292 |
| s5759 | 5759 | 4 | 100 | 60 | 137621425748 | 464532292 |
| s5760 | 5760 | 5 | 104 | 64 | 137621453400 | 464532296 |
| s5761 | 5761 | 5 | 104 | 64 | 137621481048 | 464532296 |

核对每层 KDA 卷积和递推各 4 B 索引，以及 MLA 追加各 8 B 槽位，合计 744 B 已计读。各 MLA 读取叶仍仅含 (S+1)×1152 B 有效 KV。第 5 节为 I04 目标，基准尚余 192 B 读，history 尚余 288 B 读。不得重复加入整张寻址表。

### 9.2 复现

正式产物为 `outputs/m2f06/integration/producer/verified/`。以下在新目录生成八组 v6 与对应 v5，标准库脚本核验字段宽度、已计索引、父级差额、完整 JSON 和逐行 CSV。若有第 8 节 I02 产物，也可直接用 I02 做差分。

```bash
set -e
D=outputs/m2f06/integration/producer/replay
P="$D/v5"
for name in first baseline rate history repeat s5758 s5759 s5760 s5761; do
  s=4096
  speed=20
  case "$name" in
    first) s=0 ;;
    rate) speed=40 ;;
    history) s=8192 ;;
    s*) s=${name#s} ;;
  esac
  mkdir -p "$D/$name"
  args=(--history-tokens "$s" --target-tokens-per-second "$speed")
  if [ "$name" != repeat ]; then
    mkdir -p "$P/$name"
    .venv/bin/python -m model2hardware build-kimi3 "${args[@]}" \
      --runtime-profile evals/m2/kimi3_runtime_weights.json \
      --output "$P/$name/kimi3_decode.json" --nodes-csv "$P/$name/kimi3_decode.nodes.csv"
  fi
  args+=(--runtime-profile evals/m2/kimi3_runtime_hybrid.json)
  .venv/bin/python -m model2hardware scenario "${args[@]}" --output "$D/scenario-$name.json"
  .venv/bin/python -m model2hardware build-kimi3 "${args[@]}" \
    --output "$D/$name/kimi3_decode.json" --nodes-csv "$D/$name/kimi3_decode.nodes.csv"
done
.venv/bin/python evals/m2/audit_f06_producer.py --from-v5 "$P" "$D"
.venv/bin/python -m model2hardware validate "$D/baseline/kimi3_decode.json" --output "$D/roundtrip.json"
cmp "$D/roundtrip.json" "$D/baseline/kimi3_decode.json"
diff -qr "$D/baseline" "$D/repeat"
```

| 基准文件 | SHA-256 |
| --- | --- |
| scenario-baseline.json | `8c0dd0c58d849c5c444dd2ded42f7a034cea7ff1e34b1a4964a91f6ca8aeefd4` |
| baseline/kimi3_decode.json | `2c246e65c1d5c512bd19c694a2449fb5a50a84c72e2eb060385bb6034042309c` |
| baseline/kimi3_decode.nodes.csv | `0cfc52421f3c45f6021b67c9d80c3abd601256a899e3867f2c314627036b4ab5` |

### 9.3 核验结果

八组均已分别与 I02 和重建的 v5 对账，两份摘要一致。first 核对 98446 行，其余各 98470 行。重复基准和 validate 往返字节一致。默认、C5、v2～v5 六组基准 JSON/CSV 及 F06-C 独立寻址基准均逐字节复现。新增 29 项测试，完整预检 1624 项通过，M0 695/695。I04 接入 MLA 消费端后再按第 5 节核对目标。I05 单独交付离线报告。

## 10. I04 MLA 寻址消费端

显式 v6 启用 `m2-resource-14-addressing-consumer`。I03 生产端核验后，`addressing_consumer.py` 检查 93 条控制依赖、24 层 MLA 的缓存读写、69 层 KDA 的状态更新及生产端小计。F06-C 审计与产品共用消费字段定义。210 项消费记录中，138 次 KDA INT32 索引和 24 次 MLA INT64 槽位合计 744 B 已计。余下 48 项分别是各层页号序列与长度。

每层 `cache_read` 的读小计为 `1152 × (S+1) + 4 × ceil((S+1)/5760) + 4` B/步。含当前槽。长度在同一次调用内只计一次。分段、归约和注意力头不放大这项逻辑读取。各层写仍为已知零，当前槽写回仍归 `latent_kv_write`。24 个叶的支持状态保持 unsupported，读指标保持 incomplete，scale、静态描述符、物理重复加载等未补全。

### 10.1 验收数据

单位为 B/步。新增读相对 I03 计算。仅 24 个叶、24 个 Attention、24 个层、Decode 阶段和根节点的逻辑读小计变化。写入、算术、驻留容量均保持 I03 数值。基准驻留小计为 1560602590336 B。根三项完整值仍为 null。

| 场景 | S | 每层新增读 | 24 层新增读 | 根读小计 | 根写小计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| first | 0 | 8 | 192 | 137462201108 | 464532292 |
| baseline、rate | 4096 | 8 | 192 | 137575447316 | 464532292 |
| history | 8192 | 12 | 288 | 137688693624 | 464532296 |
| s5758 | 5758 | 8 | 192 | 137621398292 | 464532292 |
| s5759 | 5759 | 8 | 192 | 137621425940 | 464532292 |
| s5760 | 5760 | 12 | 288 | 137621453688 | 464532296 |
| s5761 | 5761 | 12 | 288 | 137621481336 | 464532296 |

基准的新增元数据读取相对 v5 为 100 + 192 = 292 B/步，写入为 60 B/步。history 对应 104 + 288 = 392 B/步和 64 B/步。S 从 5759 跨至 5760 的元数据读增量为 100 B，其中生产端多读 4 B，24 个消费端各多读 4 B。根读还增加一行有效 KV，共 27648 B，故根读差为 27748 B。

### 10.2 复现与核对

正式数据位于 `outputs/m2f06/integration/consumer/verified/`。新环境使用第 9.2 节的同一组构建命令，将 D 设为 `outputs/m2f06/integration/consumer/replay`，将核验脚本替换为 `evals/m2/audit_f06_consumer.py`。v5 对照与 v6 都可由当前代码生成。已有本仓历史产物时可直接执行以下两路核对。

```bash
set -e
P=outputs/m2f06/integration/producer
D=outputs/m2f06/integration/consumer/verified
.venv/bin/python evals/m2/audit_f06_consumer.py "$P/verified" "$D"
.venv/bin/python evals/m2/audit_f06_consumer.py --from-v5 "$P/v5" "$D"
```

独立脚本按实际父链逐层累加，核对 74 个节点、生产端 14 项和消费端 210 项的归属及旧计费。直接对照 I03 时验证生产端不变，从 v5 对照时另按 I01～I03 规则重建预期差异。两路都比较完整 JSON 和逐行 CSV。第 5 节的四场景目标已用实际导出核对。I05 另行验收离线报告。

| 基准文件 | SHA-256 |
| --- | --- |
| scenario-baseline.json | `7423d3b770b209d05ec89e6d04b8e56f81426ecd3c8d3301be0ab22bd34489ee` |
| baseline/kimi3_decode.json | `feba54b92dc35a9bbd695f42eeafe6ea03fd65ea86b2bd0bdd3036fc165d9010` |
| baseline/kimi3_decode.nodes.csv | `6a78ab9c65351203b414b6b9576febfccb5b337a5d16ba7bb7caf2d4bbf5a7da` |

### 10.3 核验结果

八组 I03 与 v5 对账摘要一致，first 核对 98446 行，其他各 98470 行。基准重复构建和 validate 往返字节一致。默认、C5、v2～v5 的 JSON/CSV 及 F06-C 基准文件逐字节复现。新增 24 项测试，完整预检 1648 项通过，M0 695/695。未生成新 HTML，未继承 v5 人工签核。

## 11. I05 离线交付与人工审阅

2026-12-24 · **自动技术核验通过，基准报告人工审阅通过**。数据输入为第 10 节显式 v6 的 I04 产物，公式版本保持 `m2-resource-14-addressing-consumer`。验收目录为 `outputs/m2f06/integration/acceptance/`，汇总文件为 `acceptance.json`。本批未修改 UI、布局、产品指标、CLI 或 schema。F06 在显式 v6 范围内关闭。Q03 和 M2 仍开放。

### 11.1 人工审阅入口

只审阅 `baseline/report.html`，S=4096，20 token/s。下载完整 HTML 后用浏览器离线打开，无需旁边的数据文件。人工审阅仅绑定下表第一行的 SHA-256。

| 报告 | SHA-256 |
| --- | --- |
| baseline/report.html | `4c8bf3cb5353489c4427969b8c4b6c5b45d729345a82efdc2fceead22b91dc70` |
| rate/report.html | `6f2baadd347505de30b51bc22d4094070b58ff335c6e6069c3902bc62814a0cb` |
| history/report.html | `6f58e5414057c933b9a53ab46d0821bba378dbb4f070511537a4fac4406e6f48` |

建议从根节点进入 Decode，再沿层或按记录 ID 核对详情。下表中以点开头的后缀接在 `kimi3.decode.baseline.decode` 后面。

| 位置 | 核对重点 |
| --- | --- |
| 根与 Decode | 驻留 1560602590336 B、读 137575447316 B/步、写 464532292 B/步均为已知小计。Decode 说明中的共享池保留块 159252480 B 未摊入请求 |
| 存储 `.hybrid.kda_padding`、`.hybrid.unused_layers`、`.hybrid.mla_tail` | 依次为 8478720、19906560、45978624 B，三项合计 74363904 B。有效状态加三项共 637009920 B |
| 节点 `.metadata.addressing` | 生产端读写小计为 100 / 60 B/步，仍可见 unsupported 和 incomplete |
| 节点 `.layer.003.attention.cache_read` 与 `.layer.092.attention.cache_read` | 每层读取有效 KV 4719744 B，页号和长度各 4 B，合计 4719752 B/步。检查来源和未知项，读取叶写入为 0 |

确认图的层级、箭头方向、详情可读性与上述数值，特别注意完整池、物理流量和临时峰值仍未知。旧报告的人工审阅不沿用，截图只用于定位问题。

### 11.2 技术核验

- 四个常规场景和四个跨页场景均重新与 I03 和 v5 独立对账。first 仅核对数据，共 98446 项指标。三份离线报告各含 98470 项指标、617 个数据块，逐项复核原始数据和展示记录。重复基准的四个文件逐字节一致。
- Chromium 141.0.7390.37 与 Firefox 142.0.1 分别在断网环境仅打开单份 HTML，检查加载、下载、索引损坏及缺失原生 API 提示。六次测试无外部请求或控制台错误。下载的 JSON、CSV 与对应 I04 输入逐字节一致，下载的 HTML 与原件一致。
- 两个浏览器对基准各执行 16 项通用交互和 58 项详情检查，包括 KDA 18、MLA 11、F04 11、F05 11、F06 7。F06 详情覆盖第 11.1 节的阶段、三个存储和三个算子。F05 基准 d028e685 另做双浏览器交互回归。
- 核验脚本使用 `delivery-*.json`、`smoke-*.json` 和 `interaction-*.json` 等回执。汇总保留 `visual_acceptance=requires_human_review`。

### 11.3 复现

以下是保留 I03、v5 与 I04 八场景数据时的完整验收命令。B 指向隔离的 Playwright 1.56.0 环境，浏览器目录由该环境配置。若只有当前代码，可按第 10.2 节重建 v5 和 v6，执行 v5 对照及导出和浏览器检查。完整双路径汇总还需要 I03 历史输入，不能将 v5 比对结果复制成 I03 回执。

```bash
set -e
F=outputs/m2f06/integration
P=$F/consumer/verified
D=$F/acceptance-replay
B=.browser-venv/bin/python
mkdir "$D"
.venv/bin/python evals/m2/audit_f06_consumer.py "$F/producer/verified" "$P" > "$D/compare-i03.jsonl"
.venv/bin/python evals/m2/audit_f06_consumer.py --from-v5 "$F/producer/v5" "$P" > "$D/compare-v5.jsonl"
for name in first baseline rate history repeat; do
  cp "$P/scenario-$name.json" "$D/"
  if [[ "$name" == first ]]; then continue; fi
  .venv/bin/python scripts/export_m3.py "$P/$name/kimi3_decode.json" --output-dir "$D/$name"
  if [[ "$name" == repeat ]]; then continue; fi
  .venv/bin/python evals/m3/audit_delivery.py "$D/$name" --output "$D/delivery-$name.json"
  for browser in chromium firefox; do
    "$B" evals/m3/browser_smoke.py "$D/$name" --browser "$browser" --result-json "$D/smoke-$name-$browser.json"
    if [[ "$name" == baseline ]]; then
      "$B" evals/m3/browser_interaction.py "$D/$name" --browser "$browser" \
        --result-json "$D/interaction-$name-$browser.json" --screenshots "$D/review-$browser"
    fi
  done
done
.venv/bin/python evals/m2/audit_f06_delivery.py "$D" --inputs "$P"
make preflight M0_REPORT_DIR="$D/preflight"
make verify-sources
```

### 11.4 人工审阅结论

2026-12-24 用户确认 F06-I05 基准报告审阅通过。签核仅适用于 `outputs/m2f06/integration/acceptance/baseline/report.html`，SHA-256 `4c8bf3cb5353489c4427969b8c4b6c5b45d729345a82efdc2fceead22b91dc70`。审阅副本与本地文件逐字节一致。自动核验收据保留生成时的待审状态，人工结论以本节为准。

F06 在显式 v6 的既定范围内关闭。rate、history 仅通过技术核验。整池容量、完整元数据流量及物理访存仍未知。后续按 M2 清单推进 F07 激活、工作区与访问计划。
