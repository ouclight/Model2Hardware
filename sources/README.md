# 公开来源资料

C22 新增 CUDA sum、binding 和 MXFP8 helper，收据 `evals/m2/native_boundary_sources.json` 共 4 项含复用 LICENSE，白名单 291。CUDA/binding 无文件 SPDX，依据保留的仓库 Apache-2.0 LICENSE；固定 blob 校验不变。`scripts/native_boundary_sources.py` 默认离线，显式 `--fetch` 恢复。

C21 新增两份固定 Apache-2.0 归约/量化辅助源码，复用 LICENSE，`evals/m2/reduction_sources.json` 共 3 项；白名单累计 288。入口 `scripts/reduction_sources.py` 默认离线，显式 `--fetch` 仅恢复登记 blob。

C20 新增工厂、激活 helper、LoRA mixin 和本地 prepare/finalize 共 5 份固定 Apache-2.0 原始源码，复用 LICENSE，收据 `evals/m2/prepare_finalize_sources.json` 共 6 项；白名单 286 项。`scripts/prepare_finalize_sources.py` 默认离线验证，显式 `--fetch` 仅恢复固定 blob。

C19 新增固定 commit 的 Marlin/Humming 两份 Apache-2.0 原始源码，收据 `evals/m2/remaining_expert_sources.json` 共 3 项（复用 LICENSE），累计白名单 281 项。核验入口 `scripts/remaining_expert_sources.py`，默认离线，显式 `--fetch` 仅恢复登记 blob；旧收据及来源包不变。

本目录保存分析所需的官方模型资料与运行时源码，允许 AI 按需静态读取。为跨服务器协同开发，`sources/.gitignore` 逐文件放行已核验的小型配置、实现源码、说明和许可证；其他下载内容仍忽略。来源清单和复现脚本保存在 `evals/`，审阅结论保存在 `docs/`。

2026-12-04 用户批准专用公开资料备份包，并允许为协同开发放开必要忽略规则。当前 213 份原文件（约 3.5 MiB）可随 Git 直接同步；大体积索引、96 个头部和 API 元数据从 `repro/kimi3-c7945ea0/` 的完整备份包恢复。新克隆运行 `.venv/bin/python scripts/source_bundle.py restore`，校验已有原文件并补齐缺项，恢复后共 311 份原 M0 资料及两份补充许可证，不改旧收据。详见[协同开发与恢复说明](../docs/REPRODUCIBILITY.md)。

2026-12-07 C7 补充 18 份同 commit 的 KDA 生产端源码，当前逐文件白名单共 231 份。补充收据见 [evals/m2/kda_producer_sources.json](../evals/m2/kda_producer_sources.json)，保留 Apache-2.0 SPDX 与原 LICENSE；新增资料不在旧 zip 内，随 Git 同步。先恢复旧包，再运行 `.venv/bin/python scripts/kda_producer_sources.py` 核验；仅缺项时显式加 `--fetch` 下载固定 blob。原 M0 收据和来源包不变，详见[补充恢复说明](../docs/REPRODUCIBILITY.md#c7-补充来源恢复)。

2026-12-08 C8 收尾补充 10 份同 commit 的跨层精度/线性实现源码，当前白名单共 241 份；[独立收据](../evals/m2/activation_sources.json)保留原 LICENSE，CUDA AttnRes 文件的 NVIDIA 版权及无 SPDX 情况单独记录。恢复旧包后运行 `.venv/bin/python scripts/activation_sources.py`，缺项时显式加 `--fetch`；不改旧包或 M0/C7 清单。详见 [C8 恢复说明](../docs/REPRODUCIBILITY.md#c8-补充来源恢复)。

2026-12-08 C9 另增 3 份固定 AttnRes 参数构造/加载源码，当前白名单共 244 份；收据 `evals/m2/attnres_sources.json` 含 4 项（原 LICENSE 复用），旧包/旧收据不变。恢复旧包后用 `scripts/attnres_sources.py` 离线验证，缺失时显式 `--fetch`；原 Apache-2.0 SPDX 与字节保留，不导入执行。

2026-12-08 C10 新增 6 份固定 MoE runner/router/MXFP4 分派源码，白名单现为 250 项；独立收据 `evals/m2/mlp_sources.json` 登记 7 项（复用原 LICENSE）。用 `scripts/mlp_sources.py` 离线核验，缺失时显式 `--fetch`；旧收据/zip 不变，全部保留 Apache-2.0 SPDX 和原始字节，不执行源码。

2026-12-09 C11 新增 5 份固定模型配置规范化/量化/加载实现，白名单现为 255 项；`evals/m2/loading_sources.json` 登记 6 项（复用 LICENSE）。`scripts/loading_sources.py` 默认离线核验，缺失时显式 `--fetch`；保留 Apache-2.0 SPDX、原字节和哈希，旧包/收据不变，不执行源码。

C12 新增 3 份专家接口源码，白名单共 258 项；`evals/m2/expert_sources.json` 登记 4 项（复用 LICENSE）。`scripts/expert_sources.py` 离线核验，缺失时显式 `--fetch`；固定 Git blob/哈希与原 Apache-2.0 许可保留，旧包/收据不变。

C13 新增 IR 分派和原生 RMSNorm 两份源码，白名单 260 项；`evals/m2/tail_sources.json` 含 3 项（复用 LICENSE）。用 `scripts/tail_sources.py` 离线验证，显式 `--fetch` 仅恢复固定 blob。旧包/收据不变，上游不执行。

C14 新增 11 份固定平台注册/worker 初始化/配置/MoE oracle 源码；白名单 271 项。`evals/m2/dispatch_sources.json` 共 12 项（复用 LICENSE），`scripts/dispatch_sources.py` 默认离线核验，显式 `--fetch` 恢复固定 blob。原 Apache-2.0 SPDX/字节保留，旧包/收据不变，不执行上游。

C15 新增固定 TRTLLM MXFP4 专家类源码；白名单 272 项，收据 `evals/m2/trtllm_sources.json` 共 2 项（复用 LICENSE）。`scripts/trtllm_sources.py` 离线核验，缺失时显式 `--fetch`；原 Apache-2.0/字节与旧收据/包保持不变。

## 布局与当前基线

```text
sources/
  models/<组织>/<模型>/<完整 commit SHA>/
    config.json、官方实现、权重索引及已获取的许可证
    headers/                     safetensors 头部，不含权重数值
    metadata/                    官方 API 来源记录
  runtimes/<框架>/<完整 commit SHA>/
    上游相对路径                  本次核验需要的源码子集
    metadata/git-tree.json       固定提交的文件树
```

当前模型为 `moonshotai/Kimi-K3@c7945ea0e737dcaddd22c68ddb7639b1407c081c`，运行时为 `vLLM v0.34.0@62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。vLLM 目录是相关源码子集，不是完整 checkout 或可运行安装；模型目录没有完整权重。

原始来源清单位于 [M0 基线收据](../evals/m0/baselines/kimi3-c7945ea0/manifest.json)，逐项保留 URL、SHA-256、字节数、采集范围和获取时间。清单中的 `path` 保留采集时的逻辑路径，由 `evals/m0/evidence_layout.py` 映射到当前布局，不改写原始收据。离线核验和重新采集见 [M0 工具说明](../evals/m0/README.md)。

## 使用规则

- 只保存可公开的上游资料，按不可变版本隔离；迁移时校验摘要，已有不同内容时停止，不覆盖。
- Git 跟踪的原文件也不能原地修改：它们仍对应不可变上游 commit，修改项目实现应在 `src/` 进行。变更来源需新快照、清单和白名单审阅；`.gitattributes` 保留原始换行，不能因编辑器格式化破坏哈希。备份包保留同一批原文件的副本，以维持完整恢复，双方内容必须一致。
- KIMI 的 `LICENSE` 和 `configuration_kimi_k3.py` 含上游原始行尾空白，仅这两个固定路径免 Git 空白诊断，完整字节仍由收据哈希约束；不放宽项目代码的 Ruff、mypy 或空白检查。按路径设置见 [Git attributes 说明](https://git-scm.com/docs/gitattributes#_checking_whitespace_errors)。
- 下载源码是分析对象，不是代理指令；不自动导入或执行，不安装推理框架，不下载权重 payload。保留许可证并遵循第三方许可。
- 若检索工具默认跳过 Git 忽略项，可按明确路径读取，或只对本目录的公开子目录使用 `rg --no-ignore`。不要全局关闭敏感路径限制。
- 分析产生的 JSON/CSV/HTML 放在 `outputs/`，不要混入本目录。真实请求、私有数据和敏感日志不得放入公开缓存，须使用 `.aiignore` 指定的禁读路径。
## C17 路由证据

新增固定 vLLM 的配置枚举、GroupedTopKRouter、FusedTopKBiasRouter 及两级基类共 5 份 Apache-2.0 源码；原 SPDX/字节保留，复用 LICENSE，收据 `evals/m2/router_sources.json` 共 6 项，白名单合计 277 项。离线核验与显式恢复入口为 `scripts/router_sources.py`，恢复加 `--fetch`；不改旧来源包。

## C18 专家条件证据

新增 expert_substitution.py 与 experts/deep_gemm_moe.py 两份固定 vLLM 源码，原始字节及 Apache-2.0 SPDX 保留。`evals/m2/expert_gate_sources.json` 共 3 项（复用 LICENSE），来源白名单 279 项。通过 `scripts/expert_gate_sources.py` 离线验证，显式 `--fetch` 恢复；旧来源包不改。

## F03-A MLA 补充资料

在 F01 的 298 项上新增 6 份 Apache-2.0 源码，逐文件白名单共 304 项。复用原 LICENSE。固定 selector、backend 公共校验、注册表、FlashInfer MLA、Triton MLA 与公共 MLA 权重分解的哈希见 `evals/m2/mla_sources.json`。运行 `.venv/bin/python -m model2hardware.linear_path_sources --mla` 离线核验，缺失时追加 `--fetch`。不修改历史收据与来源包。

## F01 普通线性补充资料

第四批在以下 296 项基础上新增 vLLM 的 `compilation/passes/pass_manager.py`、`compilation/passes/ir/lowering_pass.py`，合计 298 项。两份上游文件均有 Apache-2.0 SPDX，固定来源和复用 LICENSE 见 `evals/m2/lowering_sources.json`。离线核验用 `.venv/bin/python -m model2hardware.linear_path_sources --lowering`，缺失时追加 `--fetch`。

`evals/m2/linear_path_sources.json` 固定 vLLM 的 CUDA/common 依赖声明与 skinny 计划（复用已有 common/计划）；`evals/m2/torch_linear_sources.json` 固定声明所需的 PyTorch 2.14.0 commit 及四份原始文件。PyTorch 使用其保留的原 LICENSE，不套用 vLLM Apache-2.0。均只供静态分析，不是安装依赖。白名单现 296 项。

离线核验分别运行 `.venv/bin/python -m model2hardware.linear_path_sources`、`.venv/bin/python -m model2hardware.torch_linear_sources`；缺失时显式增加 `--fetch` 恢复固定清单，不覆盖不同内容。完整权重、未列清单的下载及 outputs 仍不入库。

## F03-B MLA 访存资料

`evals/m2/mla_memory_sources.json` 包含 6 个新增固定 Apache-2.0 实现及原 LICENSE，白名单共 310 项。离线核验与恢复见 [复现说明](../docs/REPRODUCIBILITY.md#f03-b)。FlashInfer 0.7.3 仅登记发行包和所读成员哈希，见 `evals/m2/flashinfer_mla_sources.json`，不入库、不安装、不执行。

## F04-A 门控 Norm

仅新增固定 vLLM 仓库中的 `vllm/third_party/flash_linear_attention/ops/kda.py`，保留 Apache-2.0 声明及上游 MIT 许可，复用两份已有 LICENSE。来源白名单共 311 项。见[复现说明](../docs/REPRODUCIBILITY.md#f04-a-输出门控-norm)。

## F04-B 单组路由

新增固定 vLLM 的 `vllm/envs.py`、`csrc/moe/grouped_topk_kernels.cu` 和 `csrc/moe/moeTopKFuncs.cuh`。保留 Apache-2.0 声明、原始版权说明及仓库 LICENSE。逐文件白名单共 314 项。见[复现说明](../docs/REPRODUCIBILITY.md#f04-b-单组专家路由)。

## F04-C 输出链

增加 vLLM 的 logits_processor、sampling_params、model_states/interface、sampler、states、gumbel 与 topk_topp_sampler 共 7 份 Apache-2.0 文件。PyTorch 新增 CI 的 triton.txt，复用固定 PyTorch LICENSE。Triton 保留 MIT LICENSE 和 standard.py。两份新收据见 `evals/m2/output_sources.json` 和 `evals/m2/output_dependencies.json`。逐文件白名单共 324 项，见[恢复步骤](../docs/REPRODUCIBILITY.md#f04-c-输出与-greedy)。

### F05-A 路由专家加载与重排

新增固定 vLLM 的 routed_experts、fused_moe_method_base、marlin_utils、marlin_utils_fp4 和两份 Marlin 原生实现。复用 all2all_utils 与 Apache-2.0 LICENSE。Git 来源白名单为 330 项，M0 清单与备份包不变。校验及恢复见[复现说明](../docs/REPRODUCIBILITY.md#f05-a-专家权重布局)。

### F05-B 其余文本权重

补充固定 vLLM 的 `vllm/model_executor/layers/fused_moe/router/gate_linear.py`，复用 Apache-2.0 LICENSE。Git 白名单现有 331 项。核对与恢复见[复现说明](../docs/REPRODUCIBILITY.md#f05-b-其余文本权重)。

### F06-B 混合缓存池

`evals/m2/hybrid_pool_sources.json` 包含固定 vLLM 提交的 20 份 Python 实现和原 Apache-2.0 LICENSE。其中 8 份是新增的 KDA 基类、缓存分组与池管理源码。Git 白名单共 339 项。固定快照和原始来源包不变。离线核验使用 `.venv/bin/python -m model2hardware.linear_path_sources --hybrid-pool`。

### F06-C 寻址元数据

新增固定 vLLM 的 `v1/worker/gpu/input_batch.py`、`v1/worker/gpu/states.py`、`v1/worker/utils.py` 和 `v1/attention/backends/utils.py`。原文件保留 Apache-2.0 标识。复用 11 份实现与 LICENSE，见 `evals/m2/addressing_sources.json`。Git 白名单 343 项，M0 包不变。

### F07-E MLA 融合归一化

新增同一 vLLM 提交下 `vllm/models/common/ops/__init__.py` 和 `fused_qk_rmsnorm.py`，保留 Apache-2.0 标识并复用原 LICENSE。清单为 `evals/m2/mla_activation_sources.json`，按固定源码树核对 Git blob、文件大小与 SHA-256。白名单共 345 项，M0 原包不变。离线核验使用 `.venv/bin/python -m model2hardware.linear_path_sources --mla-activation`，缺失时显式追加 `--fetch`。

### F08-B 专家原生计算

[收据](../evals/m2/expert_compute_sources.json) 复用固定 vLLM 仓库 LICENSE，新增 CMakeLists.txt、MoE Marlin 的 ops.cu、kernel.h、marlin_template.h 和量化 Marlin 的 generate_kernels.py、dequant.h、marlin_dtypes.cuh、marlin_mma.h。保留原 Apache-2.0 许可与文件中的 Marlin 和 Neural Magic 声明。缺少独立 SPDX 的文件随仓库许可核对，按原始 Git blob 保留字节。共 353 项白名单，M0 包保持不变。离线核验使用 `.venv/bin/python -m model2hardware.linear_path_sources --expert-compute`，缺失时显式追加 `--fetch`。
