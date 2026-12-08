# Model2Hardware

首版目标：KIMI 3 文本 Decode 的层次化语义运算图与体系结构级资源需求分析。

M1-D01～D06 已确认执行，M2 C 已实现逻辑计算量核算，并接入固定权重索引与 96 个分片头部，关联到运算图权重。C 第三批进一步记录运行时布局/物化条件，核算部分显式 FP32 参数容量和必要逻辑读取；可选副本、未选择的后端/精度以及完整读写与临时峰值仍未闭合。契约仍为 `0.1.0-draft.1`，JSON/CSV 保留不完整总量与已知小计；M2 完整验收、M4 需求整合和本地服务尚未完成。M3 离线交互与技术核验已完成，人工图审待确认。

[M1 分析规格与已确认决策](docs/M1_ANALYSIS_SPEC.md)说明场景、公式、契约边界；[本地开发说明](docs/DEVELOPMENT.md)提供安装和测试命令。已有开发环境可先运行：

```bash
.venv/bin/python -m model2hardware validate tests/fixtures/synthetic_decode.json --output outputs/m1/synthetic_decode.json
```

开发检查统一使用 `make check`；M2 前完整离线预检使用 `make preflight`（Python/依赖、测试、静态检查、M0 来源与元数据）。命令固定使用仓库 `.venv`，不受当前 Conda 激活状态影响。

跨服务器协作请使用[协同开发与环境恢复说明](docs/REPRODUCIBILITY.md)：Git 共享代码、规格、场景基线、工作日志及白名单中的 213 份小型公开来源原文件；`repro/` 保存依赖版本快照和约 8 MiB 的完整来源包。首次建立 `.venv` 并运行 `scripts/source_bundle.py restore` 补齐资料；日常按变更更新环境/来源并检查，不重复全量恢复。不上传虚拟环境、完整权重、私有数据或 `outputs/`。

有固定公开来源缓存时，可运行 M2 部分分析；`20` 只是显式演示目标：

```bash
.venv/bin/model2hardware build-kimi3 --target-tokens-per-second 20 --output outputs/m2c3/kimi3_decode.json --nodes-csv outputs/m2c3/kimi3_decode.nodes.csv
```

返回 `status=partial` 是预期结果，不是完整模型已验收。新路径避免覆盖已有 M2 A/B/C 产物；权重和运行时布局审计 JSON/CSV 的生成方法见开发说明。[M2 实施规格](docs/M2_MODEL_ANALYSIS_SPEC.md)列出算子表达范围、资源公式、独立数值检查与剩余核验关口。

现可用 `--runtime-profile evals/m2/kimi3_runtime_baseline.json` 显式选择已采纳的 KDA 基线；未传时旧默认不变。当前已接入状态活动 slot 布局、有效容量小计、指定条件零副本及 packed recurrence 融合边界读写。完整状态池、激活/index 宽度和区域外物化仍未知，不代表完整 KDA 分析；自动化技术核验完成，用户于 2026-12-07 确认 RI-A12 人工审阅通过，首批接入验收完成。新入口和独立输出目录见[开发说明](docs/DEVELOPMENT.md#显式运行时-profile配置与兼容层)。

[首版开发方案与开发条件评估](docs/MVP_DEVELOPMENT_PLAN.md)包含范围、模块设计、实施里程碑、验收标准和待核验事项。

[M3 B 离线交互](docs/M3B_INTERACTION_SPEC.md)已实现：层级树、层号跳转、全局检索、带方向的依赖图、缩放/平移、浏览历史与分类详情。沿用 M3 A 独立导出脚本，不改变现有产品 CLI 或契约。按用户决定，本次不实现本地 HTTP 服务。

```bash
.venv/bin/python scripts/export_m3.py outputs/m2c3/kimi3_decode.json --output-dir outputs/m3b/kimi3_decode_m3b
```

随后用浏览器打开输出目录中的 `report.html`，远程 SSH 用户可只下载这一文件到本机。无需服务器或网络；可保存完整 HTML、下载原始 JSON/CSV。界面保留 `partial / not_verified`，不代表全模型语义或人工图形验收完成；详见[交互与导出规格](docs/M3_INTERACTION_EXPORT_SPEC.md)。

跨服务器直接审阅使用 [previews/kimi3-decode.html](previews/kimi3-decode.html)。提交并推送后，服务器 A 执行 `git pull --ff-only` 即可取得这一独立报告，无需安装 Python 或重新计算；下载到有浏览器的机器打开，不是在 GitHub 文件页运行。版本、场景及校验方法见 [预览交付说明](previews/README.md)。

该预览与 `outputs/m3c/kimi3_decode_m3c/report.html` 及原 M3 B 最终报告完全相同。[M3 C 验收对照](docs/M3C_ACCEPTANCE.md)记录了自动化技术结果；请按[人工审阅指南](docs/M3C_REVIEW_GUIDE.md)完成图形签核。旧报告及中间调试包保留在本机 `outputs/`；原 `temp/` 重复副本已移除。修改代码不会自动更新共享预览，须重新导出并显式更新精选报告及摘要。

[M0 核验与复现](evals/m0/README.md)说明 KIMI 3 固定快照的采集、离线检查与结果路径。[公开来源资料](sources/README.md)存放目录与 `outputs/` 分离：小型配置/源码/许可按白名单直接入 Git，大体积元数据通过 `repro/` 专用公开包同步；除 `previews/` 精选报告外，分析产物不入库。
