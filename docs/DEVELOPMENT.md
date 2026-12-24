# 本地开发环境与验证

### C22 原生边界独立审计

```bash
.venv/bin/python scripts/native_boundary_sources.py
.venv/bin/python scripts/audit_kimi3_native_boundary.py --output outputs/m2c22/final/native_boundary.audit.json --csv outputs/m2c22/final/native_boundary.audit.csv
```

不编译或执行 CUDA/上游框架，输出为有前提的静态证据。

### C21 归约与量化入口独立审计

```bash
.venv/bin/python scripts/reduction_sources.py
.venv/bin/python scripts/audit_kimi3_reduction.py --output outputs/m2c21/final/reduction.audit.json --csv outputs/m2c21/final/reduction.audit.csv
```

不导入上游实现，不回填逻辑流量或默认 MoE 精度。

### C20 本地 prepare/finalize 审计

```bash
.venv/bin/python scripts/prepare_finalize_sources.py
.venv/bin/python scripts/audit_kimi3_prepare_finalize.py --output outputs/m2c20/final/prepare_finalize.audit.json --csv outputs/m2c20/final/prepare_finalize.audit.csv
```

只报告条件分支、格式兼容与排除，不自动选择部署，不修改 Artifact。

### C19 Marlin/Humming 独立审计

```bash
.venv/bin/python scripts/remaining_expert_sources.py
.venv/bin/python scripts/audit_kimi3_remaining_experts.py --output outputs/m2c19/final/remaining_experts.audit.json --csv outputs/m2c19/final/remaining_experts.audit.csv
```

只读固定源码，未选择后端；正常 modular 返回的存储 dtype 条件不能扩展到 deferred 输出或实际可运行性。

### C18 专家条件独立审计

```bash
.venv/bin/python scripts/expert_gate_sources.py
.venv/bin/python scripts/audit_kimi3_expert_gate.py --output outputs/m2c18/final/expert_gate.audit.json --csv outputs/m2c18/final/expert_gate.audit.csv
```

缺失来源时显式使用 `scripts/expert_gate_sources.py --fetch`。仅核验无覆盖配置条件与部分 DeepGEMM 排除项，不自动选择后端或修改产品指标。

### C17 路由方法独立审计

```bash
.venv/bin/python scripts/router_sources.py
.venv/bin/python scripts/audit_kimi3_router.py --output outputs/m2c17/final/router.audit.json --csv outputs/m2c17/final/router.audit.csv
```

来源缺失时先显式使用 `scripts/router_sources.py --fetch` 恢复固定文件。报告只证明条件化路由分支，不证明专家可用或运行成功。

### C16 构造绑定独立审计

复用既有 M0/C10/C15 来源，先按复现文档恢复资料。此入口不执行上游代码，不探测 GPU，不更改产品报告：

```bash
.venv/bin/python scripts/audit_kimi3_routing.py --output outputs/m2c16/final/routing.audit.json --csv outputs/m2c16/final/routing.audit.csv
```

限制与后续核验见 M2 SPEC 的 C16 小节；JSON/CSV 只记录源码条件，不表示后端已可用。

当前状态：M1-D01～D06 已由用户采纳，M2 首条部分适配链路可运行，首轮共同开发继续采用 `0.1.0-draft.1`。先读 [M1 分析规格与执行基线](M1_ANALYSIS_SPEC.md)和 [M2 实施规格](M2_MODEL_ANALYSIS_SPEC.md)；模型事实及技术缺口见 [M0 报告](M0_KIMI3_BASELINE.md)。

M2 前环境检查已于 2026-11-30 通过。日常在仓库根目录运行 `make check`，进入 M2 或更新公开来源后运行 `make preflight`；所有命令使用本仓库 `.venv`，不依赖 shell 当前激活哪个 Conda 环境。

## 建立环境

跨服务器重放当前版本优先按[迁移与恢复说明](REPRODUCIBILITY.md)操作：`repro/` 提供用户已批准的完整包版本快照和带哈希公开来源备份。下述常规安装只固定直接依赖，不保证传递依赖与旧环境完全一致。

支持范围为 Python 3.12.x，包元数据明确限制 `>=3.12,<3.13`。使用仓库内虚拟环境，不安装 vLLM、PyTorch 或模型权重；已有可用 `.venv` 时不重复创建：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -e '.[dev]'
```

本次工作站实际使用 `/home/zhangds/miniconda3/envs/zeus-py312/bin/python`（3.12.14）创建 `.venv`，没有更改该 Conda 环境；其他开发者无需同一路径。若 `python3.12` 不在 PATH，使用已有 3.12 解释器的绝对路径。不要用另一个环境的裸 `pytest` 命令验证此项目。

当前 Conda 26.3.2 无需调整；base 的 Python 3.13.13 与本项目 `.venv` 可以共存。`.venv` 仍依赖创建它的基础 Python，不能删除或移动 `zeus-py312` 后指望现有 `.venv` 自行恢复；换机器或基础解释器时应重新创建环境，而不是复制 `.venv`。这是 Python [虚拟环境的标准行为](https://docs.python.org/3.12/library/venv.html)，不需要为静态分析安装完整推理环境。

`.vscode/settings.json` 提供工作区默认 `.venv` 和 pytest 配置，不修改 IDE 全局设置。若 VS Code 或兼容 IDE 先前已选择其他解释器，请执行一次 **Python: Select Interpreter**，选择本仓库 `.venv/bin/python`。已有选择不会被 `defaultInterpreterPath` 自动覆盖，见 [VS Code 官方设置说明](https://code.visualstudio.com/docs/python/settings-reference)。命令行验证不依赖 IDE 选择。

当前直接依赖固定为 Pydantic 2.12.5；开发检查为 pytest 8.4.2、ruff 0.14.10、mypy 1.19.1；构建使用 setuptools 80.9.0、wheel 0.45.1。构建工具也列入 dev 安装，保证标准安装后可离线构建。版本写入 `pyproject.toml`，不使用“最新版”的隐式语义。2026-12-04 经用户许可新增 `repro/requirements-dev-py312.txt`，记录全部直接/传递包及安装工具版本；它不是带 wheel 哈希的跨平台锁，未改 CI，换环境后须重新执行 preflight。M3 已采纳标准库受限本地服务，不引入 FastAPI；FastAPI 留待 M4 分析接口联调评审，matplotlib 待需要静态绘图时再引入。

安装需要访问包索引；安装后本节命令均离线运行。只校验合成夹具时不需要 `sources/`。如构建依赖已预装，可使用 `--no-build-isolation --no-deps -e .` 离线安装项目本身，但这不代替依赖安装。

## 运行第一条链路

```bash
.venv/bin/model2hardware validate tests/fixtures/synthetic_decode.json --output outputs/m1/synthetic_decode.json
.venv/bin/model2hardware validate outputs/m1/synthetic_decode.json
.venv/bin/model2hardware schema --output outputs/m1/contracts.schema.json
.venv/bin/model2hardware catalog
```

也可使用 `.venv/bin/python -m model2hardware`。第一条命令读取手写合成小图，严格校验场景、层级、Tensor 引用与 DAG，再输出规范化 JSON。它不分析 KIMI 3，不运行矩阵乘，也不计算需求曲线。样例中容量数值是明确标注的手算夹具；`analysis` 为 `null`。

成功摘要包含：

```json
{
  "contract_status": "draft",
  "purpose": "synthetic_contract_test",
  "scope": "structure_only",
  "semantic_coverage": "not_verified",
  "status": "valid",
  "unsupported_node_ids": []
}
```

`valid` 仅针对结构约束。发现无法解析的算子时可保留 `unsupported` 节点，成功摘要会列出其 ID；不能据此声称模型语义完整。JSON Schema 只描述字段约束，单靠其他工具的 Schema 校验不能检查引用、循环和跨字段语义，仍须调用本项目校验器。

默认不覆盖不同内容的既有输出；同路径、同字节重复导出可成功。输出为 UTF-8、排序键、固定缩进与尾换行；不增加当前时间或随机标识。`outputs/` 全部被 Git 忽略，不提交生成 Schema 或整批分析产物；仅用户批准的 [previews 精选 HTML](../previews/README.md)可作为审阅交付副本入库。M2 C 增加指标后，真实 JSON 约 160 MiB，CLI 单文件输入上限由 B 阶段的 128 MiB 提高为 256 MiB，仍拒绝超限输入；未改变 JSON schema 或截断图。

退出码 `0` 成功、`2` 参数/JSON/契约错误、`3` I/O 错误。错误以 JSON 写入 stderr，字段错误给出位置与类别，不回显完整输入；`--help` 为普通帮助文本。不同输出冲突时另选输出文件，保留原文件进行比较。

## 构造已确认的 KIMI 场景

需要已有的固定公开配置缓存（复现方法见 `evals/m0/README.md`）。以下 `20` 仅为命令示例，不是默认速度或用户已经设定的目标：

```bash
.venv/bin/model2hardware scenario --target-tokens-per-second 20 --output outputs/m1/kimi3_decode_scenario.json
```

可用 `--history-tokens` 修改默认历史长度 4096，用 `--sources-root` 指向另一公开缓存根目录。构造入口固定 B=1、单步 Decode、vLLM 潜在空间 MLA 和 `greedy_argmax` 边界；必须提供目标速度，不接受任意最大长度。它读取并核验固定配置的 SHA-256，从 `text_config.max_position_embeddings` 取得上限，缺失来源或摘要不符时失败。

输出是 `Scenario` 配置，不是包含 IR 的 `Artifact`，不能把该文件直接交给面向 Artifact 的 `validate` 子命令；M2 适配器将消费此场景。构造过程中已执行 Scenario 校验。计算/累加精度、cache/状态 dtype、物化与并行条件仍为带原因的未知值，选型确认不替代逐 Tensor 核验。

## 运行 M2 部分模型分析

在仓库根目录、已有固定公开来源缓存的情况下运行。`20` 仍为演示输入，不是默认目标：

```bash
.venv/bin/model2hardware build-kimi3 --target-tokens-per-second 20 --output outputs/m2c3/kimi3_decode.json --nodes-csv outputs/m2c3/kimi3_decode.nodes.csv
.venv/bin/model2hardware validate outputs/m2c3/kimi3_decode.json
.venv/bin/python scripts/audit_kimi3_storage.py outputs/m2c3/kimi3_decode.json --output outputs/m2c3/weight_storage_audit.json --csv outputs/m2c3/weight_storage_audit.csv
.venv/bin/python scripts/audit_kimi3_runtime.py outputs/m2c3/kimi3_decode.json --output outputs/m2c3/runtime_layout_audit.json --csv outputs/m2c3/runtime_layout_audit.csv
```

`build-kimi3` 的目标速率必填，可用 `--history-tokens` 修改默认历史长度 4096；`--sources-root` 与 `--manifest` 可指向同一固定资料的其他存放位置。它只支持已审阅的 M0 收据，不接受任意 revision 或格式覆盖。与 `scenario` 不同，它输出包含快照、IR、部分计数的 Artifact，可由 `validate` 重读。

M2 B 已展开 93 层中的 KDA、潜空间 MLA、AttnRes、LatentMoE、dense/共享 MLP、SiTU 与 Norm 的数学数据流。C 首批将计数从普通投影扩展到批注意力、动态专家、递推收缩、归约和逐元素操作，并单列特殊函数、比较、转换与整数操作。公式版本为 `m2-resource-1`；根节点总量仍为 null，`known_subtotal` 不是全模型工作量，也不是某精度硬件算力。

`resident_capacity` 仅汇总 weight/persistent_state 的已知 storage 容量并按 ID 去重，不含临时峰值。C 第二批已关联 checkpoint 元数据，核验 2596 个逻辑权重，另列第 0 层本步不使用的两个打分参数。C 第三批在 A_log、dt_bias、路由 correction bias 的基础上核验 KDA 卷积基本参数的 FP32 分配，已知参数容量小计为 44445568 B；这不是全模型存储量。138 个潜在卷积/norm 副本保留独立未知 storage 并归属对应模块；其他运行格式、cache/state、物化与副本仍待核验。

`weight_storage_audit.json` / `.csv` 是开发对账产物，不是新增的产品 schema。报告区分 checkpoint payload 字节与运行时容量，包含名称或可展开的专家编号模板、shape/dtype、转换关系、来源头部及缺失项。文本 checkpoint 为 1559965606912 B，仅是文件内文本权重 payload，不代表推理所需内存。Tensor 的 `stored_shape` / `storage_dtype` 仍表达运行时存储；checkpoint 原始格式放在 evidence 和审计报告中。头部文件的哈希不能当成完整权重文件哈希。

`logical_read` / `logical_write` 仅在显式访问计划下计数，不按图边收费、不代表 HBM 流量。C 第三批接入 255 个计划：207 个 KDA 必要参数消费节点和 48 个 MLA 加载期权重视图。前者按每步一份逻辑参数 payload 计数（不含 kernel 分块重复加载），其余访问/物化仍未知；后者不在每 token 执行转换，但消费 GEMM 仍需读权重。真实图必要读取已知小计为 44115840 B，完整读写总值仍为空。

`runtime_layout_audit.json` / `.csv` 包含布局条件、已接入的访问计划和 69 个未选择的 Triton recurrence 条件计划。字段 `conditional_payload_bytes` 仅表示所列条件成立时的 payload，不是已确认驻留；`selected=false` 的计划不能混入产品流量。无 dtype/后端设置时保留未知，不以 `auto` 或 checkpoint 精度填默认值。报告不是新的产品契约，也不提供临时峰值、完整状态池或实测带宽。

当前仍显式保留 KDA 输出 Norm 默认 eps、物理 cache/状态寻址、cache/query 转换、路由运行时细节、专家运行格式及 logits 后处理的核验缺口。参数未知不一定阻止参数无关的逻辑计数，例如 eps 加法次数可知，但节点仍为 unsupported。新结果放在 `outputs/m2c3/`，旧的 A/B/C 首批和第二批产物不会自动升级或覆盖；不能根据 unsupported 数量计算支持百分比。

JSON 包含完整已生成的层级、Tensor、状态、来源与缺口；CSV 从同一对象导出节点、计数、状态和来源，不把空值写成 0。两种导出均确定性序列化，不覆盖不同内容的旧文件；多文件导出不是事务，若第二个路径冲突，第一个文件可能已生成。选择新路径保留旧结果，不手动篡改来源收据绕过校验。

数学路径与首批资源核算不等于 B/C 全量验收；尚未完成全部工作量/容量/逻辑流量，没有可视化页面、物理 HBM 带宽或预测时延。`validate` 的 `valid` 仍只表示结构校验通过。

## F04-I04 显式输出链计费

先按[复现说明](REPRODUCIBILITY.md)恢复 v3 和 F04-A/B/C 的固定来源。下文使用显式 v4，后续 v5 继承这些条件。以下示例使用新目录，基准为 S=4096、目标 20 Token/s。

```bash
P=evals/m2/kimi3_runtime_semantics.json
D=outputs/m2f04/integration/output/replay
.venv/bin/model2hardware scenario --runtime-profile "$P" --target-tokens-per-second 20 --output "$D/scenario.json"
.venv/bin/model2hardware build-kimi3 --runtime-profile "$P" --target-tokens-per-second 20 --output "$D/baseline/kimi3_decode.json" --nodes-csv "$D/baseline/kimi3_decode.nodes.csv"
.venv/bin/model2hardware validate "$D/baseline/kimi3_decode.json" --output "$D/roundtrip.json"
cmp "$D/baseline/kimi3_decode.json" "$D/roundtrip.json"
```

当前公式为 `m2-resource-8-decode-output`。基准应为 98470 项指标、349 个未支持算子。可按[接入规格第 9 节](M2_F04_INTEGRATION_SPEC.md)核对 SHA-256。若保留了同场景的 v3 和 I03 文件，可进一步核验累计及本次增量。

```bash
V3=outputs/m2f03/integration/projection/verified/baseline
I03=outputs/m2f04/integration/routing/verified/baseline
.venv/bin/python evals/m2/audit_f04_output.py "$V3" "$I03" "$D/baseline"
```

当前 v4 直接生成 I04，不能替代历史 I03 输入。此前的配置、门控 Norm 和路由增量脚本分别用于历史 I01、I02、I03 文件。F04-A/B/C 的独立审计继续使用 v3 输入。

I05 四场景复建、三份离线导出、双浏览器检查和交付核对见[离线验收步骤](M2_F04_INTEGRATION_SPEC.md#10-i05-离线交付与人工审阅)。

## F05-A 专家权重独立审计

基于上节的 v4 基准 JSON，按 [F05-A 复现步骤](M2_F05_WEIGHT_LAYOUT_SPEC.md#4-复现) 生成独立权重清单和专家参数 CSV。选中载荷不计入当前产品逻辑读取。

## F05-B 其余文本权重独立审计

按 [F05-B 复现步骤](M2_F05_WEIGHT_LAYOUT_SPEC.md#5-f05-b-其余文本基础参数) 从 v4 基准 JSON 直接运行。脚本内部重建 A 批清单，无需手工拼接两批 CSV。定位单份权重时，可从 `sources` 找到文件条目，从 `tensors` 找到 IR 节点对应的权重，从 `v4_read_owners` 追踪已有读取。空的容量字段表示未知。

## F05-C 权重生命周期与读取

按 [F05-C 复现步骤](M2_F05_WEIGHT_LAYOUT_SPEC.md#6-f05-c-权重生命周期与每步必要读取) 运行。使用 F05-A/B、F03-A 和 F04 的固定来源，无需新下载。CSV 每份基础参数一行，JSON 另含逐层重排、条件副本与逐节点汇总。查某个模块时直接按节点 ID 读取 `nodes`，不要累加其子节点容量。

## F08-I04 Top-K 与整图覆盖

从仓库根目录执行。先按 [来源复现说明](REPRODUCIBILITY.md#f08-i01-显式计数配置) 准备 v7 和专家原生计算来源。以下选择 MLA 门控融合案。改用单独物化案时将 mode 设为 materialized，并使用新目录。

```bash
set -e
mode=fused
D=outputs/m2f08/quickstart/i04/$mode
args=(--runtime-profile "evals/m2/kimi3_runtime_counts_$mode.json"
      --history-tokens 4096 --target-tokens-per-second 20)
.venv/bin/python -m model2hardware scenario "${args[@]}" --output "$D/scenario.json"
.venv/bin/python -m model2hardware build-kimi3 "${args[@]}" \
  --output "$D/kimi3_decode.json" --nodes-csv "$D/kimi3_decode.nodes.csv"
```

检查场景的 analysis_plan 和 counts_manifest_sha256。I04 的 formula_version 为 `m2-resource-20-decode-counts`。S=4096 的根 FLOPs 已知小计为 278447371371，保留 25 个未支持叶。每个 MLA 的 query_format 和 cache_format 为 identity，cache_read 的读取小计为 4719752 B。每个 gate_format、up_format、down_format 应有 176160768 次组缩放及同量逻辑解码请求。每个 router.topk 的 special_operations 为 5584，MAC 与 FLOPs 均为 0。两案对账及台账导出见 [F08 规格第 10 节](M2_F08_INTEGRATION_SPEC.md#10-i04-top-k-与整图覆盖)。

### F08-I05 离线报告

沿用上面的 D，在同一终端执行以下命令。浏览时只需复制 report.html，核验时保留四份导出文件。双浏览器复现与人工审阅要点见 [第 11 节](M2_F08_INTEGRATION_SPEC.md#11-i05-离线验收)。

```bash
.venv/bin/python scripts/export_m3.py "$D/kimi3_decode.json" --output-dir "$D/offline"
.venv/bin/python evals/m3/audit_delivery.py "$D/offline" --output "$D/delivery.json"
```

## F05-I04 显式权重读取

按[来源复现说明](REPRODUCIBILITY.md#f05-b-其余文本权重)准备 F05-A/B 及 v4 来源。v5 现使用 `m2-resource-11-weight-reads`，包含普通基础参数和 92 层路由专家 packed 与 scale 的驻留容量。按单步必要片段计逻辑读取，896 个专家常驻，每层只读 16 个选中专家的权重及 scale。F05-A～C 审计入口仍要求原 v4 数据。以下命令从仓库根目录执行。

```bash
P=evals/m2/kimi3_runtime_weights.json
D=outputs/m2f05/integration/weight_reads/replay
.venv/bin/model2hardware scenario --runtime-profile "$P" --target-tokens-per-second 20 --output "$D/scenario.json"
.venv/bin/model2hardware build-kimi3 --runtime-profile "$P" --target-tokens-per-second 20 --output "$D/baseline/kimi3_decode.json" --nodes-csv "$D/baseline/kimi3_decode.nodes.csv"
.venv/bin/model2hardware validate "$D/baseline/kimi3_decode.json" --output "$D/roundtrip.json"
cmp "$D/baseline/kimi3_decode.json" "$D/roundtrip.json"
```

基准摘要见 [F05 接入规格第 10 节](M2_F05_INTEGRATION_SPEC.md#10-i04-每步必要权重读取核验)。根节点驻留、逻辑读和逻辑写均为 incomplete，已知小计分别为 1560528226432 B、137575447024 B/步和 464532232 B/步。保留 I03 的同场景文件时可运行独立核验。

```bash
I03=outputs/m2f05/integration/expert_banks/verified/baseline
.venv/bin/python evals/m2/audit_f05_weight_reads.py "$I03" "$D/baseline"
```

历史脚本 `audit_f05_configuration.py`、`audit_f05_base_weights.py` 分别使用 v4 与 I01、I01 与 I02。`audit_f05_expert_banks.py` 使用 I02 与 I03。当前 v5 生成 I04，复跑请使用新目录。离线报告导出、逐批复算、双浏览器验证和人工审阅入口见 [F05-I05 交付说明](M2_F05_INTEGRATION_SPEC.md#11-i05-离线交付与人工审阅)。

## F03-C3 显式 Triton MLA 配置

参考 [来源复现](REPRODUCIBILITY.md#f03-c1) 准备固定证据。从仓库根目录运行以下命令。首次运行后如需更换场景，请换用新的输出目录。

```bash
D=outputs/m2f03/integration/replay-c3
P=evals/m2/kimi3_runtime_mla.json
.venv/bin/model2hardware scenario --target-tokens-per-second 20 --runtime-profile "$P" --output "$D/scenario.json"
.venv/bin/model2hardware build-kimi3 --target-tokens-per-second 20 --runtime-profile "$P" --output "$D/kimi3_decode.json" --nodes-csv "$D/kimi3_decode.nodes.csv"
.venv/bin/model2hardware validate "$D/kimi3_decode.json" --output "$D/roundtrip.json"
cmp "$D/kimi3_decode.json" "$D/roundtrip.json"
.venv/bin/python evals/m2/audit_f03_cache.py "$D"
```

检查 `scenario.analysis_plan` 以 `kda_conv_mla_v3` 结尾，`mla_attention_backend` 为 `TRITON_MLA`。当前使用 `m2-resource-5-mla-projection`，在 C2 的活动 KV 与调用边界上增加吸收投影及共享权重。独立核验应报告 456 个叶。如已保留同场景 C2 目录，可追加 `--previous outputs/m2f03/integration/cache/verified/baseline` 对照基准场景全部指标。历史 C2 产物仍可用同一脚本核验，其对照目录应为同场景的 v2 或 C1。详见 [F03-C 接入规格](M2_F03C_INTEGRATION_SPEC.md)。[C04 三场景离线交付与复跑](M2_F03C_INTEGRATION_SPEC.md#9-c04-离线交付与人工审阅) 使用 v3。下节 A/B 审计仍以 v2 文件为输入。

## F03-A、B MLA 静态核验

输入为下节显式 v2 计划生成的 JSON。核验 24 个 MLA 层和 FlashInfer、Triton 的部分筛选条件，输出独立审计 JSON/CSV。来源校验、命令和限制见 [F03 规格](M2_F03_MLA_SPEC.md#5-复现与后续关口)。

F03-B 通过同一开发脚本的 `--memory-wheel` 参数核验条件访存和布局，见 [资料准备与复跑](REPRODUCIBILITY.md#f03-b)。不传该参数仍按 F03-A 导出。

## F02-B 显式卷积配置与区域计费

先按复现文档恢复 M0 和补充来源，保留仓库中的 `evals/m2/` 收据及条件清单。从仓库根目录执行：

```bash
.venv/bin/model2hardware scenario --target-tokens-per-second 20 --runtime-profile evals/m2/kimi3_runtime_conv.json --output outputs/m2f02/regions/scenario.json
.venv/bin/model2hardware build-kimi3 --target-tokens-per-second 20 --runtime-profile evals/m2/kimi3_runtime_conv.json --output outputs/m2f02/regions/kimi3_decode.json --nodes-csv outputs/m2f02/regions/kimi3_decode.nodes.csv
```

新配置在固定 eager Marlin 和 INT32 索引条件下启用 `m2-resource-3-kda-conv`。用 `scenario.analysis_plan` 区分计划，用 `analysis.formula_version` 区分计费版本。原 C5 继续使用下文的 `kimi3_runtime_baseline.json`。保留 F02-A 的历史目录 `outputs/m2f02/configuration/`，避免覆盖不同版本的结果。详见 [F02 规格](M2_F02_CONVOLUTION_SPEC.md)。

## 已采纳运行时基线的独立核验

R01～R13 已确认，profile 位于 `evals/m2/kimi3_runtime_baseline.json`。它固定两类 KDA 状态精度、后端、并行及缓存条件，并显式保留未核验项。它不是产品 Scenario 或可直接启动 vLLM 的配置；C4 独立审计继续使用它，产品入口现在也可显式选择它，见下节。

```bash
.venv/bin/python scripts/audit_kimi3_baseline.py outputs/m2c3/kimi3_decode.json --profile evals/m2/kimi3_runtime_baseline.json --output outputs/m2c4/runtime_baseline_audit.json --csv outputs/m2c4/runtime_baseline_audit.csv
```

先重验旧产品快照及场景，再核验 profile 和 3 个额外运行时来源文件。报告关联已有节点/状态 ID，分别计算活动请求的卷积/递推状态 payload，确认两类指定副本不分配，并记录 recurrence 的已知 state/参数边界。激活/index 格式、完整池和临时峰值继续未知；读写是逻辑 payload，不是 HBM 流量。

JSON 记录配置身份、配置哈希、来源、公式和未知项；CSV 含三类明细及配置身份，可逐行核对。脚本不修改输入 Artifact，也不向旧 IR 注册新访问计划；不能把报告小计加到 C3 小计中，A_log/dt_bias 会重复计数。产品接口接入设计与评审边界见 [配置与核验规格](M2_RUNTIME_BASELINE_SPEC.md)。

## 显式运行时 profile：配置与兼容层

[RI-D01～D06](M2_RUNTIME_INTEGRATION_SPEC.md) 已采纳，至 2026-12-07 三个实施步骤及自动化技术核验完成：`scenario` 和 `build-kimi3` 支持可选 `--runtime-profile PATH`，不传时完全沿用旧 C3 路径。首批只接受当前固定 profile，不能任意调整后端、精度或并行组合。

```bash
.venv/bin/model2hardware scenario --target-tokens-per-second 20 --runtime-profile evals/m2/kimi3_runtime_baseline.json --output outputs/m2c5/fused_access/kimi3_decode_scenario.json
.venv/bin/model2hardware build-kimi3 --target-tokens-per-second 20 --runtime-profile evals/m2/kimi3_runtime_baseline.json --output outputs/m2c5/fused_access/kimi3_decode.json --nodes-csv outputs/m2c5/fused_access/kimi3_decode.nodes.csv
.venv/bin/python scripts/export_m3.py outputs/m2c5/fused_access/kimi3_decode.json --output-dir outputs/m2c5/fused_access/report
```

新计划为 `kimi3.decode.vllm_0_34_0.latent_mla.kda_baseline_v1`，记录 profile 原字节哈希及 11 份固定运行时来源。配置上限 16 KiB，缺失文件、错误类型、额外/缺失字段、重复键或其他设置不回退到默认；未知与关闭状态分开表达。Python 场景构造器及 `build_kimi3_decode` 也接受 keyword-only `runtime_profile_path`；直接构建时必须提供与 Scenario 对应的同一 profile 内容。

**当前完成已约定的 KDA 首批接入，不是 KDA 全部资源分析。** 新报告使用 `m2-resource-2-kda-baseline`，接入 BF16 卷积状态 / FP32 递推状态的活动 slot 布局、incomplete 容量小计、指定条件零副本及 packed recurrence 融合边界访问。访问唯一归属到既有叶节点，替换旧参数计划而不重复收费；内部条件零保留数学计算与范围说明。完整池、激活/index 宽度、区域外物化及完整模型读写仍未知。只读回验 Artifact 使用 `validate`，仍是结构检查；不能把新计划 Artifact 传给只接受旧 C3 的 C4 独立审计。

第三步使用上述 `fused_access/`；第一步 `configuration/`、第二步 `state_copies/final/` 及所有历史产物不要覆盖。`previews/kimi3-decode.html` 仍是原 M3 报告，不自动更新。599 项测试、来源/元数据、确定性、旧路径兼容与双浏览器离线回归通过；用户于 2026-12-07 确认新报告 RI-A12 人工审阅通过，首批 KDA 接入验收完成，见[人工审阅结论与报告哈希](M2_RUNTIME_INTEGRATION_SPEC.md#ri-a12-人工审阅结论)。这不表示 M2 全模型分析或 M4 需求反推完成。

## C6：KDA 卷积边界独立核验

在显式 KDA profile 的 C5 状态/访问接入产物上执行（不接受旧默认 C3 Artifact）：

```bash
.venv/bin/python scripts/audit_kimi3_convolution.py outputs/m2c5/fused_access/kimi3_decode.json --output outputs/m2c6/final/kimi3_convolution.audit.json --csv outputs/m2c6/final/kimi3_convolution.audit.csv
```

这是独立开发审计，不更改产品 CLI 或输入 Artifact；同名同内容可重跑，拒绝覆盖不同内容。仍使用已确认 profile，支持开发参数 `--profile`、`--sources-root`、`--manifest`，输入上限沿用 256 MiB。复现时先恢复公开来源并构建上节 C5 Artifact；无需安装 vLLM、PyTorch 或下载完整权重。

报告复核固定来源、权重头部和既有 IR 的 shape/依赖/状态 alias，输出卷积 kernel 边界的逻辑读写、物化条件、来源和未知原因。BF16 转换后的输入不等于 BF16 输出；packed 输出保留原投影 dtype。索引宽度、输入转换是否物化、输出字节数及临时峰值仍未知。CSV 首行为共享审计上下文，后续为逐层边界，解析 `details_json` 可完整还原 JSON，不丢公式、来源或限制。

权重读取已包含在 C5 产品参数计划中，审计不能直接加到产品小计，也不改变 C5 已验收的 HTML 或精选预览。真实 69 层的 kernel 边界读/写已知小计为 61046784 / 15261696 B，均为每个单请求 Decode token 的逻辑 payload，不是总流量或 HBM 带宽。详细口径见 [M2 C6 规格](M2_MODEL_ANALYSIS_SPEC.md#c6kda-卷积边界与物化核验)。

## C7：投影与索引生产端证据

先恢复原来源包（含固定 Git tree、索引与头部），补充 18 份公开源码随 Git 逐文件同步。从仓库根目录执行：

```bash
.venv/bin/python scripts/kda_producer_sources.py
.venv/bin/python scripts/audit_kimi3_producers.py outputs/m2c5/fused_access/kimi3_decode.json --output outputs/m2c7/final/kimi3_producers.audit.json --csv outputs/m2c7/final/kimi3_producers.audit.csv
```

默认离线核验；补充文件缺失时显式运行 `.venv/bin/python scripts/kda_producer_sources.py --fetch`，仅从固定 commit 下载白名单文件，核对 Git blob 和收据，拒绝覆盖不同内容。不修改原 M0 来源包，不执行上游代码。审计入口仍使用 C5 显式 KDA Artifact，输入上限 256 MiB；不改变产品 CLI，CSV 可完整回读，输出拒绝覆盖不同内容。

见 [C7 结论与边界](M2_MODEL_ANALYSIS_SPEC.md#c7-本批结论与适用边界)。已核验 V1 GPU runner 分支下索引 INT32，卷积 kernel 唯一边界读为 61047060 B/单请求 Decode token；投影量化排除和 shape 已核验，输出 dtype/转换物化仍未知。不改产品指标、旧报告或预览。补充来源单独运行上述第一条命令核验；`make preflight` 保持原 M0 来源检查范围。

## C8：跨层精度与线性后端条件

在恢复原来源包及 C7 来源后，从仓库根目录运行：

```bash
.venv/bin/python scripts/activation_sources.py
.venv/bin/python scripts/audit_kimi3_activations.py outputs/m2c5/fused_access/kimi3_decode.json --output outputs/m2c8/final/kimi3_activations.audit.json --csv outputs/m2c8/final/kimi3_activations.audit.csv
```

第一条默认只离线校验 11 项固定来源（10 份新增文件及原 LICENSE）。缺文件时显式使用 `--fetch`；逐项核对原 Git tree、blob、SHA-256、大小和许可标注，不执行源码、不修改原 M0/C7 收据。第二条仅开发审计，输入上限仍 256 MiB、拒绝覆盖不同内容；CSV 含共享上下文与 93 行层明细，可完整还原 JSON。

输出解释见 [C8 条件化结论](M2_MODEL_ANALYSIS_SPEC.md#c8-条件化精度结论)：在报告列明的普通 BF16、无额外覆盖条件下，69 个 KDA 边界存储类型可证；所有线性后端仍未选定，其他未知激活不补值。原生 AttnRes 全参数有效性与产品接入另行推进，不改 C5～C7 或预览。`make preflight` 仍核验原 M0 来源；C7/C8 补充资料分别用各自入口校验。

## C9：AttnRes 参数契约

恢复原来源包及 C7/C8 来源后执行：

```bash
.venv/bin/python scripts/attnres_sources.py
.venv/bin/python scripts/audit_kimi3_attnres.py outputs/m2c5/fused_access/kimi3_decode.json --output outputs/m2c9/final/kimi3_attnres.audit.json --csv outputs/m2c9/final/kimi3_attnres.audit.csv
```

第一条离线核验 4 项来源（3 份新增实现和原 LICENSE）；缺失时显式加 `--fetch` 从固定 commit 恢复，拒绝不同内容覆盖。第二条只读审计、256 MiB 输入上限，输出不同内容拒绝覆盖。CSV 的上下文与 187 条调用记录可还原完整 JSON。

条件见 [C9 参数与调用结论](M2_MODEL_ANALYSIS_SPEC.md#c9-参数与调用结论)：94 次条件化 dtype 闭合不是运行验证成功数；其余 93 次保留 MLP/MoE delta 未知。不改产品 dtype/资源、不选 GPU/kernel、不更新图形。`make preflight` 仍检查原来源，C7/C8/C9 补充来源用各自入口验证。

## C10：dense / MoE 最终输出边界

恢复原来源包及 C7～C9 来源后执行：

```bash
.venv/bin/python scripts/mlp_sources.py
.venv/bin/python scripts/audit_kimi3_mlp.py outputs/m2c5/fused_access/kimi3_decode.json --output outputs/m2c10/final/kimi3_mlp.audit.json --csv outputs/m2c10/final/kimi3_mlp.audit.csv
```

第一条离线核验 7 项来源（6 份新增实现及原 LICENSE），缺失时显式 `--fetch`，不覆盖不同内容。审计输入限 256 MiB，JSON/CSV 拒绝不同内容覆盖；CSV 包含上下文及逐层记录，可还原 JSON。复跑请换 `outputs/m2c10/repeat/`。

报告区分 dense/共享专家的条件化输出和 routed 分支的未知类型；`configuration_header_gap` 表示所读配置分派与 checkpoint 头部未衔接，不是实测加载失败。不得据此自动扩充 ignore、修改上游或回填产品 dtype。详情见 [C10](M2_MODEL_ANALYSIS_SPEC.md#c10dense-mlp--moe-最终输出边界)。

## C11：配置规范化与 latent 投影加载

恢复原包及 C7～C10 资料后执行：

```bash
.venv/bin/python scripts/loading_sources.py
.venv/bin/python scripts/audit_kimi3_loading.py outputs/m2c5/fused_access/kimi3_decode.json --output outputs/m2c11/final/kimi3_loading.audit.json --csv outputs/m2c11/final/kimi3_loading.audit.csv
```

来源共 6 项（5 份新增源码及原 LICENSE），缺失时显式 `--fetch` 恢复固定 blob。审计输入上限 256 MiB，拒绝覆盖不同内容；重复导出换 `outputs/m2c11/repeat/`。CSV 可还原完整 JSON。C11 解释 C10 的原配置分派缺口：stock K3 配置前置处理选择 mxfp4 接口，普通 Linear 使用未量化方法；不代表专家输出精度或模型运行已验证，不回填产品资源。详见 [C11](M2_MODEL_ANALYSIS_SPEC.md#c11配置规范化与-latent-投影加载链)。

## C12：专家输出接口与 latent 尾部

```bash
.venv/bin/python scripts/expert_sources.py
.venv/bin/python scripts/audit_kimi3_experts.py outputs/m2c5/fused_access/kimi3_decode.json --output outputs/m2c12/verified/kimi3_experts.audit.json --csv outputs/m2c12/verified/kimi3_experts.audit.csv
```

依赖原来源包与 C7～C11 来源。第一条离线核验 4 项来源，缺失时显式 `--fetch` 恢复固定 blob；第二条输入上限 256 MiB，拒绝覆盖不同内容，重复导出换新目录。CSV 可还原全部 JSON。BF16 专家输入仅为接口案例前提，`selected=false`；未选后端及 latent norm/up/final 输出仍未知，不是完整模型精度闭合。正式结果用 `verified/`，保留早期 `final/` 调试产物不覆盖。

## C13：latent 尾部 IR 分派与条件精度链

```bash
.venv/bin/python scripts/tail_sources.py
.venv/bin/python scripts/audit_kimi3_tail.py outputs/m2c5/fused_access/kimi3_decode.json --output outputs/m2c13/final/kimi3_tail.audit.json --csv outputs/m2c13/final/kimi3_tail.audit.csv
```

依赖原来源包及 C7～C12 来源。新增收据 3 项；缺失时显式 `--fetch` 恢复，原文件不执行。输入上限 256 MiB，拒绝覆盖不同内容；重复导出用新目录。CSV 全字段对应 JSON。native RMSNorm 与 batch-invariant GEMM 只构成未选择的条件案例，92 个默认 MoE 输出仍未知，不改产品指标或 UI。

## C14：RMSNorm 初始化与专家准入框架

```bash
.venv/bin/python scripts/dispatch_sources.py
.venv/bin/python scripts/audit_kimi3_dispatch.py --output outputs/m2c14/final/dispatch.audit.json --csv outputs/m2c14/final/dispatch.audit.csv
```

本批仅审计固定源码策略，不输入 Artifact，也不选择本机设备或模型后端。需要原来源及 C8/C12/C13 补充收据，新增收据 12 项；仅缺失时显式 `--fetch` 恢复。不覆盖异内容，重复导出换新目录，CSV 可回读全部 JSON。8 个默认顺序案例均未选择；OINK 外部结果、具体专家类准入及默认模型输出仍保留未知。

## C15：TRTLLM 候选类准入与输出契约

```bash
.venv/bin/python scripts/trtllm_sources.py
.venv/bin/python scripts/audit_kimi3_trtllm.py --output outputs/m2c15/final/trtllm.audit.json --csv outputs/m2c15/final/trtllm.audit.csv
```

复用 C12 收据，新收据含 2 项，缺失时显式 `--fetch` 恢复固定源码；不执行上游、不输入 Artifact、不选择设备。拒绝覆盖异内容，重复导出改新目录，CSV 对应完整 JSON。三类均不支持 batch-invariance；未触发排除仍为未知，不等于可用。默认产品输出精度不回填。

## 检查命令

推荐统一入口：

```bash
make check-env
make check
make preflight
```

`check-env` 检查 Python 3.12、仓库虚拟环境隔离、直接/构建依赖版本、项目安装来源、包元数据、pip 一致性和输出目录可写性，输出非敏感版本清单。高磁盘使用率只报警，不自动删除文件。`check` 再执行 pytest、ruff、mypy 及差异检查；`preflight` 额外运行 M0 全部来源摘要和 695 项静态核验，默认报告到 `outputs/preflight/m0-latest/`，不覆盖原 M0 报告。

`m0-latest` 是可重建的预检产物目录，重跑会更新其中的同名生成文件；需保留不同预检结果时指定新目录，例如 `make preflight M0_REPORT_DIR=outputs/preflight/my-run`。各命令均不联网，不执行上游模型代码。也可以直接运行：

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests scripts
.venv/bin/python -m ruff format --check src tests scripts
.venv/bin/python -m mypy
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir check
git diff --check
```

pytest 同时收集 `tests/` 的产品/环境用例和 `evals/m0/` 的既有 26 个测试；测试不会联网采集或加载完整权重。ruff 覆盖 `src/`、`tests/`、`scripts/`；mypy 严格检查产品包及预检脚本。M0 工具没有被此次工程接入改写或补做类型迁移。单独运行 pytest 不等于重跑来源摘要与 695 项审计；需执行 `make preflight` 或 `evals/m0/README.md` 中的完整核验命令。

## M2 启动前检查结论

2026-11-30 本机检查：Python 3.12.14 的项目环境、依赖一致性、单元测试、ruff/mypy、离线 wheel 构建及 wheel 内 CLI 均通过；311 个来源摘要和 695 项静态审计通过，五个 M0 文件与原报告逐字节一致。未发现阻止当前 M2 静态开发的环境问题。

环境准备时曾触发磁盘高占用告警；M2 本轮复检可用约 63 GiB，未触发告警。空间动态以 `make preflight` 为准，仍不下载约 1.56 TB 的完整权重。没有清理其他项目文件，也没有改动全局 Conda/Python 或 shell 配置。未自动安装新增 IDE 扩展，IDE 既有解释器选择需按上文核对。

M0-03 的外部依赖内部算子语义、M0-04 的具体精度/布局和 M0-05 的独立公式基准，属于 M2 逐模块实现及验收前处理的技术工作，不是安装 PyTorch/FLA/Transformers 就能解决的环境问题。保留未知，相关子模块核验完成后再输出完整数值；M0-06 的 kernel/collective 条件仍在 M4 完成。M2 已启动，首批产物不关闭这些技术项。

## 分工入口与后续关口

| 位置 | 用途 |
| --- | --- |
| `src/model2hardware/contracts.py` | 版本化契约原型；修改前同步 SPEC，不当作已冻结的公共 API |
| `src/model2hardware/validation.py` | 层级和数据/控制 DAG 校验，不承担算子展开或资源计算 |
| `src/model2hardware/cli.py` | 本地校验、Schema/场景导出、部分模型构造和空目录查询 |
| `src/model2hardware/scenarios.py` | 已采纳的 KIMI 基线场景构造、固定配置摘要及长度上限读取，不是模型适配器 |
| `src/model2hardware/snapshots.py` | 固定 M0 收据及本批使用资料的哈希、路径校验，不执行上游代码 |
| `src/model2hardware/checkpoint.py`、`weight_binding.py` | 只读头部/索引校验、权重与 IR 映射、有限运行时参数容量，独立于逻辑访问计划 |
| `scripts/audit_kimi3_storage.py` | 开发用权重存储对账 JSON/CSV；保留来源、缺口与格式边界，不改产品契约 |
| `kda_convolution.py`、`scripts/audit_kimi3_convolution.py` | C6 卷积边界只读核验与 JSON/CSV，不向产品指标自动收费 |
| `src/model2hardware/kimi3.py` | 增量 Decode 适配器；逐层结构、跨层/跨步状态和未展开区域 |
| `src/model2hardware/kimi3_ops.py` | 模块内部逻辑算子与 Tensor 展开；动态专家批次和条件化格式边界 |
| `src/model2hardware/resource_rules.py` | C 首批逻辑收缩、归约、特殊操作和存储公式；内部算子参数不扩展 schema |
| `src/model2hardware/resource_analysis.py` | 计算量直接子级汇总、驻留 storage 并集与显式访问计划；未知传播 |
| `src/model2hardware/analysis.py` | 首批矩阵乘计数及未知向上汇总，不是完整资源引擎 |
| `src/model2hardware/exports.py` | 同一 Artifact 的节点与计数 CSV 导出 |
| `src/model2hardware/devices.py` | 空目录与建议不可用状态，未实现型号匹配 |
| `tests/fixtures/` | 与真实模型分离的有效图、无效场景及测试变体 |
| `catalog/` | 器件资料规则；目前无真实产品记录 |

M1-D01～D06 已确认为执行基线，不再等待用户重新选择。数据格式继续采用草案版本协作，不擅自升为稳定 API；后续变更需同步 SPEC、版本及测试并评审。`AnalysisResult.complete_for_reported_metrics` 只表示已报告的指标都有数值，不证明全部节点或指标已覆盖，顶层语义覆盖仍为 `not_verified`。

M2 后续补齐 B 的依赖/格式证据、接入权重存储元数据并完成 C 的资源核算。M3 再提供本地 Web 与离线交互 HTML。不得为了让测试通过，将未知精度、算子、运行时行为或器件参数填成默认事实。

[M3 交互与导出规格](M3_INTERACTION_EXPORT_SPEC.md)中的建议已采纳。[M3 B](M3B_INTERACTION_SPEC.md)沿用 M3 A 独立开发导出入口；不改变已有产品 CLI/Artifact，不要求安装 Node、FastAPI 或 GPU 运行时。2026-12-04 用户选择本次只完成离线 HTML，本地服务顺延，当前没有产品 Web 启动命令。

## 导出 M3 B 离线交互报告

在仓库根目录运行，INPUT 必须是完整 Artifact JSON，而不是 Scenario 文件：

```bash
.venv/bin/python scripts/export_m3.py tests/fixtures/synthetic_decode.json --output-dir outputs/m3b/synthetic_m3b
.venv/bin/python scripts/export_m3.py outputs/m2c3/kimi3_decode.json --output-dir outputs/m3b/kimi3_decode_m3b
```

目录包含 `report.html`、`analysis.json`、`nodes.csv` 和 `export_manifest.json`。浏览器直接打开 HTML；远程 SSH 场景可只下载该 HTML 到本机，无需复制来源缓存或启动服务器。它包含完整数据，支持层级树、零基层号跳转、ID/名称/operator 检索、状态筛选、面包屑/历史返回、缩放/平移/适应图、分类详情与窄屏抽屉。点击连线查看真实依赖及 Tensor；选择 storage 清单可检索全部记录，包括无 Tensor 引用的项。

当前报告为 `outputs/m3b/kimi3_decode_m3b/report.html`；实线表示数据流、虚线表示控制依赖，箭头指向消费者/后继。单页最多 200 个节点、600 条合并边，完整依赖列表保留未绘制项。保存完整 HTML 不保存当前选择/视口，而是下载原报告字节；JSON/CSV 也不经浏览器重算或重序列化。来源和数值摘要可离线查看，包含 HTML 哈希的完整清单仍为随附 `export_manifest.json`。

通过 GitHub 在另一台机器审阅时，直接使用 [previews/kimi3-decode.html](../previews/kimi3-decode.html)。在仓库根目录执行 `sha256sum -c previews/SHA256SUMS` 后用浏览器打开；不需要先恢复环境、来源缓存或全部输出。该副本只在显式交付时更新，流程与当前基线见 [预览说明](../previews/README.md)。

退出 0 只表示导出成功，2 为输入/参数错误，3 为文件错误。输入上限 256 MiB。输出目录需新建；已有目录只有四文件全部相同时接受复跑，不覆盖不同内容、不接受符号链接。升级导出器后请用新输出目录；不要为重跑而删除旧分析。当前 C3 JSON/CSV 约 232 MiB，加 HTML 后约 248 MiB，请预留额外空间及约 2 GiB 进程内存。

开发浏览器检查使用隔离安装的 Playwright 1.56.0，不是项目依赖。使用该隔离环境的 Python 运行 `evals/m3/browser_smoke.py REPORT_DIR --browser chromium`（或 `firefox`），只复制 HTML 到临时目录、禁用网络、核验层级/记录/箭头方向、HTML/JSON/CSV 下载字节及错误提示。`browser_interaction.py` 另验搜索、历史、筛选、详情与抽屉，要求 `--result-json`。可用 `--screenshots outputs/m3b/review-final` 产出人工审阅截图，`--result-json outputs/m3b/validation/新的文件名.json` 保存结果；结果文件不可覆盖，勿放入四文件报告目录。失败不会标为通过；截图不用于自动像素验收。最终版本双浏览器大包下载已复验通过，不能据此追溯改写 M3 A 的历史失败记录。

边界夹具由 `.venv/bin/python evals/m3/build_ui_fixture.py outputs/m3b/新的夹具目录` 生成，只用于 UI 测试，不是模型证据。导出脚本的兼容性回执 `scope=m3a_developer_preview` 保持不变；以清单中的 `m3-export-2-experimental` / `m3-view-2-experimental` 判断本批渲染格式，不将回执的旧名称当成软件验收状态。

测试机磁盘紧张时，先确认私有临时位置有空间，再给测试命令设置 `TMPDIR`、`XDG_CONFIG_HOME`、`XDG_CACHE_HOME` 和 `PLAYWRIGHT_BROWSERS_PATH`，不要修改全局环境或系统权限。报告生成不需要这些测试工具。导出清单不回写浏览器通过状态，验证记录以 HTML 哈希关联，避免破坏确定性。

## M3 C 交付核验与人工审阅

[M3 C 验收记录](M3C_ACCEPTANCE.md)汇总 A01～A12、双浏览器记录与剩余关口。[人工审阅指南](M3C_REVIEW_GUIDE.md)提供精确节点 ID、JSON 数值对照和截图索引。当前 `outputs/m3c/kimi3_decode_m3c/` 四文件与 M3 B 最终包一致；共享预览无需更新。

新增开发审计命令不需要模型来源、浏览器或新依赖：

```bash
.venv/bin/python evals/m3/audit_delivery.py outputs/m3c/kimi3_decode_m3c --output outputs/m3c/validation/新的审计文件.json
.venv/bin/ruff check evals/m3/*.py
.venv/bin/ruff format --check evals/m3/*.py
```

审计检查全量原始字段、展示记录、块/文件摘要及内嵌下载；结果必须是报告目录外的新文件。退出 0 仅表示交付数据一致，1 表示审计失败；不是模型公式或人工图形验收。`review_items` 含审阅摘录和原始 JSON 指针，输出是内部开发记录，不是稳定产品接口。

Ruff 命令需显式展开脚本文件；只传 `evals/m3` 目录会被项目 include 范围跳过，不能将“未找到 Python 文件”视为脚本检查通过。

M3 C 的边界夹具新增非整数速率及危险链接用例。请用当前 `evals/m3/build_ui_fixture.py` 生成新的夹具目录，再用隔离浏览器运行交互检查；不要对旧 M3 B 夹具套用新增断言。真实图的交互脚本现含原生指针平移、视口恢复、适应图检查，并分别保存节点详情与边详情截图。截图仍由 Reviewer 查看，HTTP 模式不计为本次通过项。
